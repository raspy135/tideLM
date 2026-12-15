//! engine/glm/tp.py's forward on one rank of the pair.
//!
//! Per layer: pre-norm MLA (q_a / kv_a replicated, q_b / kv_b / o_proj split by heads, absorbed
//! into the 512-wide latent), the DSA indexer on "full" layers (its picks reused by the
//! "shared" ones), then a dense MLP (layers 0-2) or the MoE: sigmoid routing over the resident
//! experts, the shared expert, both halves' intermediates in one gather and the summed hidden
//! columns in another. The decoder layers' KV is split across the pair by position parity
//! (kv_split.py): decode scores and attends this rank's positions for every head and merges the
//! other rank's partials; prefill gathers both ranks' rows into position order and runs the
//! unsplit path on them. The MTP layer keeps its whole cache on both ranks.
//!
//! Rows <= 16 take the decode kernels (EXL3 GEMVs, FP8 absorb, flash-decoding splits), more the
//! prefill ones (unpacked EXL3 through cuBLAS, bf16 absorb, one attention pass) in chunks.
//! Rank 0 sends every engine call to rank 1 before it runs it (`mirror`); rank 1 decides nothing.
//!
//! Lanes (GLM_LANES): sequences that share the engine, each with its own rows of every cache
//! (lane L's part from L * a lane's rows, paged in from one pool as it grows: tidelm_engine::kv)
//! and its own position, tokens and kept hidden. A pass names its rows' lanes in a device table
//! (glm.cu positions_kernel: first row, rows, first position, cache-row offset each), so a decode
//! pass may carry several lanes' rows, each attending its own cache; prefill runs one lane. Every
//! call names its lane; the single-sequence calls (forward, mtp, set_pos, keep_hidden) act on the
//! selected one (`select`, rank 0's choice, sent with each call).

use std::os::raw::c_void;
use std::path::Path;

use tidelm_cuda::{DeviceBuffer, Stream};
use tidelm_engine::kv::{KvBuf, PagedKv, Spec};
use tidelm_kernels::blas::{Blas, Mat, R_16BF};
use tidelm_kernels::ds41::{ds_linear_bf16, ds_linear_f16w, ds_linear_f32w, ds_route_blocks, ds_route_large, ds_splits_reduce};
use tidelm_kernels::exl3::*;
use tidelm_kernels::glm::*;

use crate::arena::{Arena, Pack};
use crate::config::{AttnKind, GlmConfig};
use crate::lin::Lin;
use crate::weights::{Exl3Mat, Exl3Scratch, Members, Mlp, Weights, DECODE_PF_ROUTED, MAX_ROWS};
use crate::{ck, Result};

#[path = "flash_fwd.rs"]
mod flash_fwd;
#[path = "inkling_fwd.rs"]
mod inkling_fwd;

/// Decode rows a graph or a verify step carries at most (MTP depth 7 + the anchor).
pub const VERIFY_ROWS: usize = 8;
/// A forward of up to this many rows returns every row's argmax (and, sampled, candidates): a
/// copy round's verify, the anchor and up to 32 copied tokens. Past MAX_ROWS such a pass runs as
/// one prefill chunk below wide_decode_from() positions and on the decode path from there: the
/// prefill chunk gathers a split cache's every position in every layer (gigabytes a pass at 100K
/// context) where the decode path's split attention sends only the rows' queries, but on a short
/// context its rows are cheaper (2026-10-27).
pub const HEAD_ROWS: usize = 33;

/// The position from which a pass of MAX_ROWS + 1 ..= HEAD_ROWS rows runs the decode path
/// (TIDELM_GLM_WIDE_DECODE_FROM overrides; it is in the boot guard).
pub fn wide_decode_from() -> usize {
    std::env::var("TIDELM_GLM_WIDE_DECODE_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(32768)
}
/// Up to this many rows an EXL3 matrix runs the decode GEMV in 16-row blocks (gate/up then come
/// back interleaved [rows][2N]); more unpack the trellis for cuBLAS ([2][rows][N]).
const GEMV_ROWS: usize = 64;
/// The indexer keeps this many picks a row.
const TOPK: usize = 2048;
/// Prefill row blocks of the indexer's [rows, S] fp32 scores stay within this many values
/// (tp._indexer: (32 << 20) // S rows at a time).
const SCORE_VALUES: usize = 32 << 20;
/// The RoCE slot: the largest decode gather (a verify step's queries and top-k scores).
pub const ROCE_BYTES: usize = 512 * 1024;

const OP_FORWARD: u32 = 1;
const OP_MTP: u32 = 2;
const OP_SET_POS: u32 = 3;
const OP_KEEP_HIDDEN: u32 = 4;
const OP_SAMPLING: u32 = 5;
const OP_ZERO_DEMAND: u32 = 7;
const OP_FULL_ROW: u32 = 6;
const OP_FORWARD_LANES: u32 = 8;
const OP_KV_SHRINK: u32 = 10;
const OP_FORWARD_PART: u32 = 11;
const OP_BENCH_KNOB: u32 = 12;
const OP_SNAP_WANT: u32 = 13;
const OP_SNAP_COMMIT: u32 = 14;
const OP_NAN_SCAN: u32 = 15;
const OP_DRAFT_PASS: u32 = 16;

/// Schedule knobs a benchmark can switch on both ranks inside one boot (Engine::bench_knob): each
/// moves no value, only when and where kernels run.
pub const BENCH_KNOBS: [&str; 22] = ["l2pf", "pdl", "evict_first", "evict_kvb", "evict_skinny", "mla_half", "index_side", "fat",
                                      "split", "osplit", "qsplit", "rot1", "round", "hot_plan", "rescue", "hc_fused", "flash_pf", "flash_both", "draft_vocab",
                                      "ink_fuse", "pfload", "must"];

/// Lanes a pass may carry (glm.cu kMaxLanes).
pub const MAX_LANES: usize = 4;
const OP_EXIT: u32 = 99;
/// Candidates a rank sends a sampled row: its top logits, with its (max, sum of exp) the
/// host's nucleus over the pair's vocabulary (falls back to the whole row when they do not
/// cover it).
pub const CAND: usize = 1024;
/// a row's floats: max, sum, CAND logits, CAND ids
const CROW: usize = 2 + 2 * CAND;

#[derive(Clone, Debug)]
pub struct Options {
    pub max_seq: usize,
    /// prefill chunk rows (GLM_CHUNK)
    pub chunk: usize,
    /// routed expert slots a rank (GLM_SLOTS)
    pub slots: usize,
    /// decoder KV split by position across the pair (GLM_KV_SPLIT)
    pub kv_split: bool,
    /// prefill o_proj partials summed in BF16 (GLM_PREFILL_REDUCE=bf16)
    pub prefill_reduce_bf16: bool,
    /// MoE prefill in sub-chunks of this many rows (bounds the per-pair scratch)
    pub moe_rows: usize,
    /// GLM_PF_LOAD's scratch slots (pfload.rs): the transient class's slots below the hot reads' one,
    /// out of the GLM_SLOTS budget (0: prefill loads off)
    pub pf_slots: usize,
    pub pack: std::path::PathBuf,
    /// sequences served at once (GLM_LANES), sharing the KV pool max_seq positions fill
    pub lanes: usize,
    /// the KV pool in positions over all lanes (GLM_KV_TOKENS): 0 is one lane's max_seq (the lanes
    /// share what one lane at max_seq fills); 2 x max_seq lets two lanes reach max_seq at once
    pub kv_tokens: usize,
    /// the serving flags both ranks act on (hot reads split the pass on both, graphs, the disk
    /// store's mirrored calls): compared at boot with the rest
    pub guard_extra: String,
}

impl Options {
    /// Everything that decides numerics or control flow, for the pair's boot comparison.
    pub fn boot_config(&self, model_dir: &Path, pack: &Pack) -> Result<Vec<u8>> {
        use sha2::Digest;
        let cfg = std::fs::read(model_dir.join("config.json"))?;
        let exe = std::fs::read(std::env::current_exe()?)?;
        let s = format!(
            "glm-boot v1\nconfig {:x}\nexe {:x}\nmax_seq {}\nchunk {}\nslots {}\nkv_split {}\nreduce_bf16 {}\nmoe_rows {}\npf_slots {}\n\
             lanes {}\nkv_tokens {}\npack_source {}\nablit {}\nenv {}\nflags {}\n",
            sha2::Sha256::digest(&cfg), sha2::Sha256::digest(&exe), self.max_seq, self.chunk, self.slots, self.kv_split,
            self.prefill_reduce_bf16, self.moe_rows, self.pf_slots, self.lanes, self.kv_tokens, pack.source_sha256, crate::ablit::digest()?,
            ["TIDELM_GLM_HOT", "TIDELM_GLM_WIDE_DECODE_FROM", "NCCL_PROTO", "TIDELM_GLM_MLA_HALF", "TIDELM_GLM_FAT", "GLM_FLASH_DENSE", "TIDELM_FLASH_HC_FUSED", "GLM_INK_DENSE", "TIDELM_INK_PF_FLASH", "TIDELM_INK_FLASH_DECODE", "TIDELM_INK_FUSE", "GLM_INK_KV"].iter().map(|k| format!("{k}={}", std::env::var(k).unwrap_or_default()))
                .collect::<Vec<_>>().join(" "), self.guard_extra);
        Ok(s.into_bytes())
    }
}

/// This engine's half of the pair: NCCL for prefill-sized collectives, the RoCE one-shot gather
/// for decode's, the control channel rank 0 drives rank 1 by.
pub struct Pair {
    pub comm: tidelm_comm::Comm,
    pub ctl: tidelm_comm::Control,
    pub roce: tidelm_comm::roce::Roce,
}

/// A layer's caches, each `[lanes][lane_rows][row]` (paged: Engine::paged). GLM-5.3-Flash's KDA
/// layers have none (Engine::kv holds None for them); its sparse-attention layers no RoPE key and
/// their indexer keys a row a pool of 4 positions (the same lane offset: the pool rows of a lane's
/// part are its first quarter, backed as far as they reach).
pub(crate) struct LayerKv {
    /// latent FP8 [rows][512] + fp32 [rows][4]
    pub(crate) cq: KvBuf,
    pub(crate) cs: KvBuf,
    /// RoPE key BF16 [rows][64] (GLM-5.3)
    pub(crate) cr: Option<KvBuf>,
    /// indexer key FP8 [rows][128] + fp32 [rows] (full layers; GLM-5.3-Flash: a row a pool)
    pub(crate) iq: Option<KvBuf>,
    pub(crate) is: Option<KvBuf>,
    /// split by position across the pair (decoder layers under kv_split)
    pub(crate) split: bool,
    /// a lane's rows: the stride between lanes' parts
    pub(crate) lane_rows: usize,
    /// (row bytes, positions a row) of each cache, in lane_bases order
    pub(crate) rows: Vec<(usize, usize)>,
}

/// A GLM-5.3 layer cache's row bytes in LayerKv order (cq, cs, cr, iq, is).
pub(crate) const KV_ROW_BYTES: [usize; 5] = [512, 16, 128, 128, 4];
/// GLM-5.3-Flash's sparse-attention layer: (row bytes, positions a row) of cq, cs, the pooled iq, is.
pub(crate) const KV_ROWS_FLASH: [(usize, usize); 4] = [(512, 1), (16, 1), (128, 4), (4, 4)];

impl LayerKv {
    /// The caches' bases for `lane` (bytes into each: lane * lane_rows rows), in `rows` order.
    pub(crate) fn lane_bases(&self, lane: usize) -> Vec<*mut c_void> {
        let mut v = vec![self.cq.raw(), self.cs.raw()];
        v.extend(self.cr.as_ref().map(|c| c.raw()));
        if let (Some(iq), Some(is)) = (&self.iq, &self.is) {
            v.push(iq.raw());
            v.push(is.raw());
        }
        v.iter().zip(&self.rows).map(|(&b, &(rb, _))| unsafe { (b as *mut u8).add(lane * self.lane_rows * rb) } as *mut c_void).collect()
    }

    pub(crate) fn cr(&self) -> *mut c_void {
        self.cr.as_ref().map(|c| c.raw()).unwrap_or(std::ptr::null_mut())
    }
}

/// A lane's sequence while another is selected.
#[derive(Default)]
struct Seq {
    pos: usize,
    tokens: Vec<u32>,
}

/// Activations and scratch, sized for a prefill chunk.
struct Act {
    tok: DeviceBuffer<i32>,
    /// the pass's lane tables: [0][MAX_LANES][4] the decoder's, [1][MAX_LANES][4] the MTP layer's
    lanes: DeviceBuffer<i32>,
    pos: DeviceBuffer<i32>,
    rows: DeviceBuffer<i32>,
    bound: DeviceBuffer<i32>,
    /// each row's cache-row offset (its lane's part)
    koff: DeviceBuffer<i32>,
    mpos: DeviceBuffer<i32>,
    mrows: DeviceBuffer<i32>,
    mbound: DeviceBuffer<i32>,
    mkoff: DeviceBuffer<i32>,
    /// each decoder row's lane (the router's per-lane counts)
    rlane: DeviceBuffer<i32>,
    h: DeviceBuffer<u16>,
    xn: DeviceBuffer<u16>,
    a: DeviceBuffer<u16>,
    f32buf: DeviceBuffer<f32>,
    gs: DeviceBuffer<u8>,
    qa: DeviceBuffer<u16>,
    qr: DeviceBuffer<u16>,
    ckv: DeviceBuffer<u16>,
    c: DeviceBuffer<u16>,
    kr: DeviceBuffer<u16>,
    qb: DeviceBuffer<u16>,
    /// absorbed queries [rows][hl][576] (prefill), decode's go to qsend
    qf: DeviceBuffer<u16>,
    /// decode: [rows][hl * 576 bf16 | top-k scores fp32] for the split gather
    qsend: DeviceBuffer<u8>,
    qi: DeviceBuffer<u16>,
    ki: DeviceBuffer<u16>,
    iw: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    olat: DeviceBuffer<u16>,
    o: DeviceBuffer<u16>,
    pm: DeviceBuffer<f32>,
    pl: DeviceBuffer<f32>,
    pacc: DeviceBuffer<f32>,
    own_o: DeviceBuffer<f32>,
    own_l: DeviceBuffer<f32>,
    send2: DeviceBuffer<u8>,
    gcq: DeviceBuffer<u8>,
    gcs: DeviceBuffer<f32>,
    gcr: DeviceBuffer<u16>,
    giq: DeviceBuffer<u8>,
    gis: DeviceBuffer<f32>,
    kvb_bf: DeviceBuffer<u16>,
    split_part: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    eids: DeviceBuffer<i32>,
    ew: DeviceBuffer<f32>,
    pick: DeviceBuffer<i32>,
    wts: DeviceBuffer<f32>,
    hot: DeviceBuffer<f32>,
    gu: DeviceBuffer<u16>,
    /// [routed xd fp16 [P][inter/W] | shared act bf16 [rows][inter/W]], one gather
    pair: DeviceBuffer<u8>,
    xdf: DeviceBuffer<u16>,
    hf: DeviceBuffer<u16>,
    xh0: DeviceBuffer<u16>,
    xh1: DeviceBuffer<u16>,
    zup: DeviceBuffer<f32>,
    zd: DeviceBuffer<f32>,
    local: DeviceBuffer<f32>,
    shout: DeviceBuffer<f32>,
    mout: DeviceBuffer<u16>,
    dact: DeviceBuffer<u16>,
    dfull: DeviceBuffer<u16>,
    uids: DeviceBuffer<i32>,
    ucount: DeviceBuffer<i32>,
    members: DeviceBuffer<i32>,
    route_work: DeviceBuffer<i32>,
    block_slot: DeviceBuffer<i32>,
    block_pair: DeviceBuffer<i32>,
    block_route: DeviceBuffer<i32>,
    head: DeviceBuffer<f32>,
    pairs: DeviceBuffer<i32>,
    out_tok: DeviceBuffer<i32>,
    hn: DeviceBuffer<u16>,
    mhn: DeviceBuffer<u16>,
    /// a lane's kept target hidden each: [lanes][H]
    hlast: DeviceBuffer<u16>,
    /// an MTP pass's previous hidden, gathered when its rows' come from more than one place
    hprev: DeviceBuffer<u16>,
    ehin: DeviceBuffer<u16>,
    ehout: DeviceBuffer<u16>,
    x3s: Exl3Scratch,
    /// the side stream's EXL3 scratch and split-K partials (decode rows)
    x3s2: Exl3Scratch,
    split_part2: DeviceBuffer<f32>,
}

/// Where the MTP layer's previous hidden comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hidden {
    /// the lane's kept target hidden (keep_hidden)
    Last,
    /// rows [from, from + n) of the MTP layer's own last output (a draft chain)
    Mtp(usize),
    /// rows [from, from + n) of the last decoder forward's post-norm hidden
    Target(usize),
}

/// One lane's rows of a batched MTP pass: its ids, their previous hidden and first position.
pub struct MtpRows<'a> {
    pub lane: usize,
    pub ids: &'a [u32],
    pub hidden: Hidden,
    pub pos0: usize,
}

pub struct Engine {
    pub cfg: GlmConfig,
    pub opt: Options,
    pub rank: usize,
    pub world: usize,
    hl: usize,
    vl: usize,
    /// cache rows a split layer holds (ceil(max_seq / world)); its spare row follows
    s_loc: usize,
    pub(crate) st: Stream,
    /// the side stream of a decode pass's independent pieces, and its fork / join events
    st2: Stream,
    ev_fork: tidelm_cuda::Event,
    ev_join: tidelm_cuda::Event,
    /// L2 prefetch of the next weights from a parallel graph branch (l2_runs; decode passes,
    /// TIDELM_L2_PREFETCH=0 off): its stream, fork / join events and whether a branch is open. It
    /// moves no value.
    l2pf: bool,
    /// the routed experts' decode GEMVs at split-K (routed_splits); None: by the pack's codebook - an
    /// exlr8 pack's are split, an EXL3 pack's keep split 1 and the sums' order they shipped with. The
    /// bench knob `split` sets it on both ranks.
    routed_split: Option<bool>,
    /// an exlr8 pack's routed experts through one input rotation and one output rotation a row
    /// (exl3m_rot_in_shared, exl3m_down_combine_shared: the reference's order of operations, exact to
    /// fp32 rounding; held-out NLL 2.3197 -> 2.3183 on 3,477 tokens, -0.0014 +- 0.0040). Off: it is no
    /// faster. In-boot `--bench-ab rot1`, three rounds: 1 row 59.62 -> 59.90 ms (+0.5%), 4 rows 108.93 ->
    /// 108.87 (-0.1%). The per-pick kernels are 768 short blocks side by side (9.4 us a layer at one
    /// row); one warp a block looping over the row's picks does less work and takes as long. The bench
    /// knob `rot1` switches it.
    rot1: bool,
    /// the exlr8 codebooks' rounding now (set_exlr8_round) and as the boot set it
    exlr8_exact: bool,
    exlr8_boot_exact: bool,
    pf_side: Stream,
    pf_fork: tidelm_cuda::Event,
    pf_join: tidelm_cuda::Event,
    pf_open: std::cell::Cell<bool>,
    /// a decode MoE layer's shared gate/up still running on the side stream (moe_exact forks it,
    /// moe_rows joins it after the routed gate/up)
    sh_open: std::cell::Cell<bool>,
    /// decode rows: a full layer's indexer query chain, scores and top-k on the side stream beside
    /// q_b / absorb_q (its inputs - qr, the key cache - are ready before q_b; TIDELM_GLM_INDEX_SIDE=0
    /// runs them after, on the main stream, as before). Same values either way. In-boot A/B
    /// (2026-10-30), 2.5K / 8K / 16K of context: 1 row -1.3 / -0.8 / -0.5%, 4 rows -0.4 / -0.2 /
    /// -0.4%, 8 rows -0.6 / 0.0 / +0.1%, the MTP pass (whole cache, unsplit) -0.8 / -7.6 / -1.9%.
    index_side: bool,
    ev_fork2: tidelm_cuda::Event,
    /// prefill's routed expert GEMMs through the fat tile (exl3m_prefill_fat: a decoded trellis tile
    /// feeds 64 rows from registers, gate / up with the epilogue fused) instead of the smem tile and
    /// exl3m_gateup; the same bits. glm_bench_moe --prefill (2,048 rows x top-8, 3-bit): gate+up
    /// 11.5 -> 6.5 ms, with the epilogue 12.8 -> 6.6, down 5.6 -> 3.1; the pair's 8K prefill
    /// (--bench-prefill-ab, 2026-10-30) 18.29 -> 15.82 s. TIDELM_GLM_FAT=0 off.
    fat: bool,
    /// GLM-5.3-Flash decode rows: an mHC site's seven launches (the last site's hc_post, the stream's
    /// rsqrt, the mix GEMV and its split reduce, Sinkhorn, hc_pre, the RMSNorm) as two
    /// (flash_hc_mix, flash_hc_close), bit for bit. TIDELM_FLASH_HC_FUSED=0 keeps the seven (in the
    /// boot guard: a pair's ranks take the same path). flash_gpu hc_site_bench, 90 sites back to
    /// back: 33.8 -> 17.6 us a site at one row, 34.6 -> 20.1 at four. In the pass (one Spark, in-boot
    /// A/B 2026-11-13, 2.5K context) it is less, the sites' time being partly the prefetch branch's:
    /// alone -1.8 / -0.3 / -0.5 / 0.0% at 1 / 2 / 4 / 8 rows (3 rounds); with flash_pf on 0.0 / -1.0 /
    /// -0.8% at 1 / 2 / 4 (5 rounds); the two together -1.2 / -1.3 / -1.1 / -1.1% at 1 / 2 / 3 / 4.
    pub(crate) hc_fused: bool,
    /// GLM-5.3-Flash decode rows: L2 prefetches in the two windows of a KDA layer where the memory
    /// idles - o_proj's first bytes while f_b / g_b / the conv run (PF_KDA_O), the shared expert's
    /// gate | up while the MLP's mHC site does (PF_SH_UP). TIDELM_FLASH_PF=0 off. No value moves.
    /// In-boot A/B (hc_fused on, 5 rounds): -1.6 / -0.8 / -0.6% at 1 / 2 / 4 rows. Other budgets
    /// (o_proj / shared MB, 4 rounds each, one boot a pair) are the same within the bench's +-0.4%:
    /// 3 / 2 -1.8 / -1.0 / 0.0, 6 / 6 -1.7 / -1.0 / -0.7, 12 / 3 -0.9 / -0.8 / -0.7, 12 / 6 -1.5 / -1.1 /
    /// -0.4. The windows are ~25 us and ~10 us: the first megabytes are what fits them.
    pub(crate) flash_pf: bool,
    /// its budgets in bytes (PF_KDA_O, PF_SH_UP; TIDELM_FLASH_PF_O / TIDELM_FLASH_PF_SH in MB, for a sweep)
    pub(crate) pf_kda_o: usize,
    pub(crate) pf_sh_up: usize,
    blas: Blas,
    pub w: Weights,
    members: Members,
    pub arena: Arena,
    pub mtp_arena: Option<Arena>,
    /// [layer][expert] -> arena slot, -1 not resident (device and host)
    pub(crate) lut: DeviceBuffer<i32>,
    pub lut_h: Vec<i32>,
    pub(crate) allowed: DeviceBuffer<u8>,
    pub allowed_h: Vec<u8>,
    /// the MTP layer: every expert in its own slot
    mtp_lut: DeviceBuffer<i32>,
    all_ones: DeviceBuffer<u8>,
    /// routed weight per [layer][expert] (adaptive residency's demand), and [picks, missed,
    /// mass, missed mass]
    pub demand: DeviceBuffer<f32>,
    pub miss: DeviceBuffer<f64>,
    pub(crate) kv: Vec<Option<LayerKv>>,
    /// a lane's rows in the decoder's caches and the MTP layer's (the lane tables' offsets)
    dec_lane_rows: usize,
    mtp_lane_rows: usize,
    /// every layer cache's chunks (KV_ROW_BYTES order a layer, layers in order)
    pub(crate) paged: PagedKv,
    /// the selected lane (pos, tokens are its) and the others' sequences
    pub lane: usize,
    seqs: Vec<Seq>,
    /// each lane's sampling temperature (the candidates' sums), staged per row
    lane_temp: Vec<f32>,
    /// lanes in the decoder / MTP tables the last stage wrote
    pass_nl: usize,
    mtp_nl: usize,
    act: Act,
    pub pair: Option<Pair>,
    pub pack: Pack,
    /// the sequence's length and tokens (the KV holds rows for these)
    pub pos: usize,
    pub tokens: Vec<u32>,
    /// the MTP layer's first position in the pass running
    mtp_pos: usize,
    /// rows of the last forward's pass in its post-norm hidden (hn): the last is rows - 1
    pub last_rows: usize,
    /// a decode row's bytes in the split gathers (qrow_bytes, row2_bytes)
    qrow: usize,
    row2: usize,
    /// the decoder's MoE layers (hot-read points of a segmented decode pass)
    moe_layers: Vec<usize>,
    /// decode passes replay CUDA graphs (captured per row count on first use)
    pub graphs: bool,
    /// bench knob "hot_plan" (debug): off, a decode pass plans no async hot reads
    pub(crate) hot_plan_on: bool,
    graphs_map: std::collections::HashMap<GraphKey, tidelm_cuda::GraphExec>,
    /// synchronous hot reads between a decode pass's segments (None: off)
    pub hot: Option<crate::adapt::Hot>,
    /// GLM_PF_LOAD: missing experts read in a prefill chunk's MoE layers (None: off)
    pub pf: Option<crate::pfload::PfLoad>,
    /// wide_decode_from(), read once at load
    wide_from: usize,
    pub res: crate::adapt::Res,
    /// GLM_ABLIT's directions (ablit.rs), when set: projected out of the edited layers' outputs
    ablit: Option<crate::ablit::Ablit>,
    /// a background adaptation in flight (adapt_background) and the decoder passes so far, which
    /// both ranks count alike: its newcomers become routable at a pass both reach
    pub(crate) adapt_bg: Option<crate::adapt::AdaptAsync>,
    pub(crate) passes: u64,
    h_ids: tidelm_cuda::PinnedBuffer<i32>,
    /// Recorded behind a stage()'s host -> device copies. Those copies read the pinned staging
    /// (h_ids, h_lanes, h_temp, h_rlane, Flash's h_meta) when the stream reaches them, not when they
    /// are queued, and the decoder's and the MTP layer's passes share the buffers: the next stage()
    /// waits for this before it writes them. A prompt's chunks are queued with no wait between them,
    /// so without it a chunk's MTP fill read the ids of the chunk after it whenever the GPU was still
    /// behind (stage_late counts those; TIDELM_GLM_STAGE_LOG=1 prints it a forward).
    ev_stage: tidelm_cuda::Event,
    pub stage_late: usize,
    /// the lane tables' staging ([2][MAX_LANES][4], Act::lanes) and the decoder rows' lanes
    h_lanes: tidelm_cuda::PinnedBuffer<i32>,
    h_rlane: tidelm_cuda::PinnedBuffer<i32>,
    /// per lane, its decoder rows' routing (DS's prune_miss_request counts, the MTP layer left
    /// out): [lane][picks, missed picks, routed weight, missed weight] since boot, and its routed
    /// weight per (layer, expert) since take_lane_demand (rank 0 reads its own; rank 1's run on)
    lane_miss: DeviceBuffer<f64>,
    lane_demand: DeviceBuffer<f32>,
    h_tok: tidelm_cuda::PinnedBuffer<i32>,
    /// the disk prefix store's directory for this rank (None: off) and its pinned staging
    pub prefix_dir: Option<std::path::PathBuf>,
    pub(crate) stage: Option<tidelm_cuda::PinnedBuffer<u8>>,
    /// passes also return each row's sampling candidates (set_sampling)
    pub sampled: bool,
    /// the rows' temperatures for the candidates' sums: [0][HEAD_ROWS] a decoder pass's,
    /// [1][HEAD_ROWS] an MTP pass's (staged from lane_temp)
    temp: DeviceBuffer<f32>,
    h_temp: tidelm_cuda::PinnedBuffer<f32>,
    cand: DeviceBuffer<f32>,
    /// both ranks' candidates of the last sampled pass [world][rows][CROW]
    h_cand: tidelm_cuda::PinnedBuffer<f32>,
    cand_rows: usize,
    /// the last pass read back (read_tokens) was an MTP draft pass over the listed vocabulary: its
    /// candidates' and its full row's columns are the draft head's, mapped to ids on the host
    cand_listed: bool,
    /// the draft head in use (when the weights hold one): the bench knob `draft_vocab`
    pub(crate) draft_on: bool,
    /// the MTP passes that follow draft over the listed vocabulary (set_draft_pass: serve's choice a
    /// round, by how much of its lanes' recent text the list holds); off, they score every id
    draft_pass: bool,
    /// GLM-5.3-Flash: KDA's state, the indexer's rings, the pass's lane slots (flash_fwd)
    fl: Option<flash_fwd::FlashState>,
    /// Inkling 2: the convolutions' and window layers' rings, the snapshots, the pass's lanes
    /// (inkling_fwd)
    ink: Option<inkling_fwd::InkState>,
    /// GLM-5.3-Flash's image input (flash_image; None: off)
    pub vis: Option<crate::flash_image::VisionState>,
}

fn np<T: Copy>(b: &DeviceBuffer<T>) -> *mut c_void {
    b.raw()
}
fn at<T: Copy>(b: &DeviceBuffer<T>, elem: usize) -> *mut c_void {
    b.ptr_at(elem)
}

impl Engine {
    pub fn load(model_dir: &Path, opt: Options, rank: usize, world: usize, pair: Option<Pair>,
                residents: &[(usize, usize)], log: &dyn Fn(&str)) -> Result<Self> {
        let cfg = GlmConfig::load(model_dir)?;
        // the boot lines name the family ("[inkling] KV cache ..."), as flash.rs and inkling.rs do their weight loads
        let tag = cfg.arch.tag();
        if cfg.is_flash() && opt.kv_split && world > 1 {
            // the split cache is GLM-5.3's MLA path (its decode gathers merge the ranks' positions);
            // GLM-5.3-Flash's sparse attention reads a whole cache on each rank
            return Err("GLM-5.3-Flash on the pair: the KV split is GLM-5.3's only (GLM_KV_SPLIT=0)".into());
        }
        if cfg.is_inkling() && opt.kv_split {
            // Inkling 2's ranks each hold their own key / value heads' rows for every position
            return Err("Inkling 2: the KV split by position is GLM-5.3's only (GLM_KV_SPLIT=0)".into());
        }
        // programmatic dependent launch for every kernel of glm.cu, the EXL3 file and the ds41.cu ones
        // GLM calls (each starts with griddepcontrol.wait): the next kernel launches while this one
        // drains. Bit-identical; TIDELM_PDL=0 turns it off
        let pdl = (std::env::var("TIDELM_PDL").as_deref() != Ok("0")) as i32;
        // weights read once a pass loaded evict-first, so they no longer push out what the prefetch
        // branch put in L2: decode's staged EXL3 copies (in-boot A/B, 1 / 4 / 8 rows -2.9 / -3.1 /
        // -3.7%), then on top kv_b's rows in the absorbs (120K: -0.8 / -0.6 / -0.1%) and the router's
        // and indexer's skinny GEMVs (-0.8 / -0.6 / -0.4%). The same values; TIDELM_GLM_EVICT_FIRST=0
        // turns all three off
        let ef = (std::env::var("TIDELM_GLM_EVICT_FIRST").as_deref() != Ok("0")) as i32;
        // decode attention's split partials in fp16 (glm.cu c_mla_half; bench_mla: mla + combine at
        // 1 / 4 / 8 rows 47.5 / 136.9 / 211.7 -> 44.3 / 116.0 / 188.2 us); TIDELM_GLM_MLA_HALF=0 keeps fp32
        let mla_half = (std::env::var("TIDELM_GLM_MLA_HALF").as_deref() != Ok("0")) as i32;
        unsafe {
            glm_set_mla_half(mla_half);
            glm_set_pdl(pdl);
            exl3m_set_pdl(pdl);
            tidelm_kernels::ds41::ds_set_pdl(pdl);
            tidelm_kernels::flash::flash_set_pdl(pdl);
            tidelm_kernels::inkling::ink_set_pdl(pdl);
            tidelm_comm::roce::set_pdl(pdl != 0);
            tidelm_kernels::exl3::exl3m_set_evict_first(ef);
            tidelm_kernels::glm::glm_set_stream_loads(ef);
            tidelm_kernels::ds41::ds_set_stream_weights(ef);
        }
        let st = Stream::new()?;
        let blas = Blas::new(st.raw())?;
        let hl = cfg.heads / world;
        let vl = cfg.vocab / world;
        let pack = Pack::open(&opt.pack, cfg.hidden, cfg.moe_inter)?;
        if (pack.rank, pack.world) != (rank, world) {
            return Err(format!("{}: pack of rank {} / {}, engine rank {rank} / {world}", pack.path.display(), pack.rank,
                               pack.world).into());
        }
        let t0 = std::time::Instant::now();
        let w = Weights::load(model_dir, &cfg, rank, world, opt.max_seq, &st, log)?;
        log(&format!("{tag} dense weights {:.2} GB a rank in {:.0} s", w.bytes as f64 / 1e9, t0.elapsed().as_secs_f64()));
        let nl = cfg.n_layers();
        let e = cfg.experts;
        // the decoder arena: a class of slots for each width triple among the residents and a
        // transient class as wide as any (sync hot reads' slot, last, and GLM_PF_LOAD's scratch
        // slots below it); the MTP layer's, every expert resident
        let moe_all: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
        let (mut arena, slot_of) = class_arena(&pack, residents, Some((&moe_all, 1 + opt.pf_slots)), world, cfg.hidden, cfg.moe_inter)?;
        arena.prefill_tiled = true;
        let mut lut_h = vec![-1i32; nl * e];
        for (&(l, ex), &slot) in residents.iter().zip(&slot_of) {
            lut_h[l * e + ex] = slot as i32;
        }
        let t1 = std::time::Instant::now();
        let placed: Vec<(usize, usize, usize)> = residents.iter().zip(&slot_of).map(|(&(l, ex), &s)| (s, l, ex)).collect();
        load_slots(&pack, &arena, &placed)?;
        // the transient class (the last) is not residents
        let widths: Vec<String> = arena.classes[..arena.classes.len() - 1].iter()
            .map(|c| format!("{}/{}/{} x{}", c.bits[0], c.bits[1], c.bits[2], c.n)).collect();
        log(&format!("{tag} {} routed experts resident ({:.1} GB; {}) in {:.0} s", residents.len(), arena.bytes() as f64 / 1e9,
                     widths.join(", "), t1.elapsed().as_secs_f64()));
        let mtp_arena = if cfg.mtp {
            let l = cfg.mtp_layer();
            let items: Vec<(usize, usize)> = (0..e).map(|x| (l, x)).collect();
            let (a, so) = class_arena(&pack, &items, None, world, cfg.hidden, cfg.moe_inter)?;
            load_slots(&pack, &a, &items.iter().zip(&so).map(|(&(l, x), &s)| (s, l, x)).collect::<Vec<_>>())?;
            let mut lut = vec![0i32; e];
            for (x, &s) in so.iter().enumerate() {
                lut[x] = s as i32;
            }
            Some((a, lut))
        } else {
            None
        };
        let (mtp_arena, mtp_lut) = match mtp_arena {
            Some((a, lut)) => (Some(a), lut),
            None => (None, (0..e as i32).collect()),
        };
        let n_slots = arena.slots;
        let allowed_h: Vec<u8> = lut_h.iter().map(|&s| (s >= 0) as u8).collect();
        let s_loc = if opt.kv_split && world > 1 { opt.max_seq.div_ceil(world) } else { opt.max_seq };
        // every cache paged from one pool (tidelm_engine::kv): a lane's part is a reserved range
        // of lane_rows rows (s_loc + the spare row, padded so each part is whole chunks in every
        // width, one stride for every decoder layer: a row's koff serves all of them), backed by
        // chunks as far as its positions reach. The pool is what one lane at max_seq fills (the
        // memory the unpaged caches took, to within a chunk a cache): lanes share it.
        let lanes = opt.lanes.clamp(1, MAX_LANES);
        let gran = PagedKv::gran()?;
        // Inkling 2: a full-attention layer's row is this rank's key / value heads' K | V (GLM_INK_KV:
        // fp8 codes and their scales, or bf16)
        let ink_row = match cfg.ink {
            Some(k) => crate::inkling::kv_row_bytes(k.kv_heads / world, k.head_dim, crate::inkling::kv_fp8()?),
            None => 0,
        };
        let widths: Vec<usize> = if cfg.is_inkling() { vec![ink_row] } else { KV_ROW_BYTES.to_vec() };
        let dec_rows = PagedKv::padded_rows(gran, s_loc + 1, &widths);
        let mtp_rows = PagedKv::padded_rows(gran, opt.max_seq, &widths);
        let dec_lane_rows = if opt.kv_split && world > 1 { dec_rows } else { mtp_rows };
        let mut specs = vec![];
        let mut pool = 0usize;
        let layer_rows = |l: usize| -> Vec<(usize, usize)> {
            match cfg.attn[l] {
                AttnKind::Kda | AttnKind::Swa => vec![],
                AttnKind::Full => vec![(ink_row, 1)],
                AttnKind::Dsa => KV_ROWS_FLASH.to_vec(),
                AttnKind::Mla => KV_ROW_BYTES[..if cfg.index_full[l] { 5 } else { 3 }].iter().map(|&rb| (rb, 1)).collect(),
            }
        };
        for l in 0..nl {
            let split = opt.kv_split && world > 1 && l < cfg.layers;
            let rows = if split { dec_rows } else { mtp_rows };
            for (rb, per) in layer_rows(l) {
                let spec = Spec { ratio: if split { world } else { per }, row_bytes: rb };
                pool += if opt.kv_tokens > opt.max_seq {
                    // GLM_KV_TOKENS over all lanes: their rows, plus a partial chunk and a row each lane
                    ((opt.kv_tokens / spec.ratio + lanes) * rb).div_ceil(gran) + lanes
                } else {
                    PagedKv::chunks_for(gran, spec, rows, opt.max_seq - 1)
                };
                specs.push((spec, rows));
            }
        }
        let paged = PagedKv::new(lanes, &specs, pool)?;
        // GLM_ABLIT: the abliteration's directions (ablit.rs), applied to the edited layers' outputs
        let ablit = crate::ablit::load(cfg.layers, cfg.hidden)?;
        if let (Some(ab), Some(p)) = (ablit.as_ref(), crate::ablit::path()) {
            let (lo, hi) = (ab.layers.iter().min().unwrap(), ab.layers.iter().max().unwrap());
            log(&format!("{tag} ablit: {} layers ({lo}-{hi}), alpha {:.3}-{:.3}, from {} (sha256 {})", ab.layers.len(),
                         ab.alpha.iter().cloned().fold(f32::INFINITY, f32::min), ab.alpha.iter().cloned().fold(0.0, f32::max),
                         p.display(), crate::ablit::digest()?));
        }
        let mut kv = Vec::with_capacity(nl);
        let mut i = 0;
        for l in 0..nl {
            let split = opt.kv_split && world > 1 && l < cfg.layers;
            let rows = layer_rows(l);
            let lane_rows = if split { dec_rows } else { mtp_rows };
            let lk = match cfg.attn[l] {
                AttnKind::Kda | AttnKind::Swa => None,
                // one cache (cq; cs names it again: this layer's kernels read cq alone)
                AttnKind::Full => Some(LayerKv { cq: paged.buf(i), cs: paged.buf(i), cr: None, iq: None, is: None, split, lane_rows,
                                                 rows: rows.clone() }),
                AttnKind::Dsa => Some(LayerKv { cq: paged.buf(i), cs: paged.buf(i + 1), cr: None, iq: Some(paged.buf(i + 2)),
                                                is: Some(paged.buf(i + 3)), split, lane_rows, rows: rows.clone() }),
                AttnKind::Mla => {
                    let full = cfg.index_full[l];
                    Some(LayerKv { cq: paged.buf(i), cs: paged.buf(i + 1), cr: Some(paged.buf(i + 2)), iq: full.then(|| paged.buf(i + 3)),
                                   is: full.then(|| paged.buf(i + 4)), split, lane_rows, rows: rows.clone() })
                }
            };
            i += rows.len();
            kv.push(lk);
        }
        log(&format!("{tag} KV cache {:.2} GB a rank ({} positions a lane{}, {} over {lanes} lane{})",
                     (pool * gran) as f64 / 1e9, opt.max_seq, if opt.kv_split { ", split" } else { "" },
                     opt.kv_tokens.max(opt.max_seq), if lanes > 1 { "s" } else { "" }));
        let act = Act::new(&cfg, &opt, hl, vl, s_loc, n_slots, lanes)?;
        let fl = if cfg.is_flash() {
            let f = flash_fwd::FlashState::new(&cfg, &opt, world, lanes)?;
            log(&format!("[flash] KDA state and rings {:.2} GB ({lanes} lane{})", f.bytes() as f64 / 1e9, if lanes > 1 { "s" } else { "" }));
            Some(f)
        } else {
            None
        };
        let ink = if cfg.is_inkling() {
            let s = inkling_fwd::InkState::new(&cfg, &opt, world, lanes, model_dir, &st)?;
            log(&format!("[inkling] rings, snapshots and scratch {:.2} GB ({lanes} lane{})", s.bytes() as f64 / 1e9,
                         if lanes > 1 { "s" } else { "" }));
            Some(s)
        } else {
            None
        };
        let moe_layers: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
        let opt_chunk = opt.chunk;

        let moe_layers_res = moe_layers.clone();
        let engine = Engine {
            lut: DeviceBuffer::from_slice(&lut_h)?,
            allowed: DeviceBuffer::from_slice(&allowed_h)?,
            mtp_lut: DeviceBuffer::from_slice(&mtp_lut)?,
            all_ones: DeviceBuffer::from_slice(&vec![1u8; e])?,
            demand: DeviceBuffer::zeroed(nl * e)?,
            miss: DeviceBuffer::zeroed(4)?,
            members: Members::new()?,
            lut_h,
            allowed_h,
            cfg,
            opt,
            rank,
            world,
            hl,
            vl,
            s_loc,
            st,
            st2: Stream::new()?,
            ev_fork: tidelm_cuda::Event::new()?,
            ev_join: tidelm_cuda::Event::new()?,
            l2pf: std::env::var("TIDELM_L2_PREFETCH").as_deref() != Ok("0"),
            routed_split: None,
            rot1: false,
            exlr8_exact: true,
            exlr8_boot_exact: true,
            pf_side: Stream::new()?,
            pf_fork: tidelm_cuda::Event::new()?,
            pf_join: tidelm_cuda::Event::new()?,
            pf_open: std::cell::Cell::new(false),
            sh_open: std::cell::Cell::new(false),
            index_side: std::env::var("TIDELM_GLM_INDEX_SIDE").as_deref() != Ok("0"),
            fat: std::env::var("TIDELM_GLM_FAT").as_deref() != Ok("0"),
            hc_fused: std::env::var("TIDELM_FLASH_HC_FUSED").as_deref() != Ok("0"),
            flash_pf: std::env::var("TIDELM_FLASH_PF").as_deref() != Ok("0"),
            pf_kda_o: std::env::var("TIDELM_FLASH_PF_O").ok().and_then(|v| v.parse::<usize>().ok()).map_or(PF_KDA_O, |m| m << 20),
            pf_sh_up: std::env::var("TIDELM_FLASH_PF_SH").ok().and_then(|v| v.parse::<usize>().ok()).map_or(PF_SH_UP, |m| m << 20),
            ev_fork2: tidelm_cuda::Event::new()?,
            blas,
            w,
            arena,
            mtp_arena,
            kv,
            // the decoder layers' lane stride is their caches': dec_rows split across the pair (its
            // spare row), else the MTP layer's whole-cache rows. dec_rows (padded from s_loc + 1) was used
            // either way: the same where max_seq is not a multiple of the padding (262,144, 327,680), a
            // lane past its own at 1,048,576 (one padding unit more) - lane 1 read and wrote the wrong
            // rows and served garbage, lane 0 (glm_run, one lane) was right
            dec_lane_rows,
            mtp_lane_rows: mtp_rows,
            paged,
            lane: 0,
            seqs: (0..lanes).map(|_| Seq::default()).collect(),
            lane_temp: vec![1.0; lanes],
            pass_nl: 1,
            mtp_nl: 1,
            act,
            pair,
            pack,
            pos: 0,
            tokens: Vec::new(),
            mtp_pos: 0,
            last_rows: 0,
            qrow: qrow_bytes(hl),
            row2: row2_bytes(hl),
            moe_layers,
            graphs: false,
            hot_plan_on: true,
            graphs_map: std::collections::HashMap::new(),
            hot: None,
            pf: None,
            wide_from: wide_decode_from(),
            res: crate::adapt::Res::new(nl, e, n_slots, moe_layers_res, &placed),
            adapt_bg: None,
            passes: 0,
            ablit,
            h_ids: tidelm_cuda::PinnedBuffer::zeroed(opt_chunk.max(HEAD_ROWS))?,
            ev_stage: tidelm_cuda::Event::new()?,
            stage_late: 0,
            h_lanes: tidelm_cuda::PinnedBuffer::zeroed(2 * MAX_LANES * 4)?,
            h_rlane: tidelm_cuda::PinnedBuffer::zeroed(opt_chunk.max(HEAD_ROWS))?,
            lane_miss: DeviceBuffer::zeroed(MAX_LANES * 4)?,
            lane_demand: DeviceBuffer::zeroed(lanes * nl * e)?,
            h_tok: tidelm_cuda::PinnedBuffer::zeroed(HEAD_ROWS)?,
            prefix_dir: None,
            stage: None,
            sampled: false,
            temp: DeviceBuffer::from_slice(&[1.0f32; 2 * HEAD_ROWS])?,
            h_temp: tidelm_cuda::PinnedBuffer::zeroed(2 * HEAD_ROWS)?,
            cand: DeviceBuffer::new(HEAD_ROWS * CROW)?,
            h_cand: tidelm_cuda::PinnedBuffer::zeroed(world * HEAD_ROWS * CROW)?,
            cand_rows: 0,
            cand_listed: false,
            draft_on: true,
            draft_pass: true,
            fl,
            ink,
            vis: None,
        };
        engine.st.synchronize()?;
        Ok(engine)
    }

    pub fn stream(&self) -> &Stream {
        &self.st
    }

    /// The host lut / allowed mirrors to the device (stream-ordered).
    pub(crate) fn lut_upload(&mut self) -> Result<()> {
        self.lut.upload_async(0, &self.lut_h, &self.st)?;
        self.allowed.upload_async(0, &self.allowed_h, &self.st)?;
        Ok(())
    }

    /// One [layer][expert] entry of lut / allowed to the device.
    pub(crate) fn lut_entry(&mut self, i: usize) -> Result<()> {
        self.lut.upload_async(i, &self.lut_h[i..i + 1], &self.st)?;
        self.allowed.upload_async(i, &self.allowed_h[i..i + 1], &self.st)?;
        Ok(())
    }

    // ------------------------------------------------------------------ collectives
    /// out [world][nbytes] <- every rank's `nbytes` at `local`. `big`: an eager prefill-sized
    /// one through NCCL (the RoCE gather is built for decode's latency).
    pub(crate) fn gather(&self, local: *const c_void, nbytes: usize, out: *mut c_void, big: bool) -> Result<()> {
        match &self.pair {
            None => unsafe {
                tidelm_cuda::memcpy_async(out, local, nbytes, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, &self.st)?;
                Ok(())
            },
            Some(p) => {
                if big || nbytes > ROCE_BYTES {
                    p.comm.allgather(local, out, nbytes, &self.st)
                } else {
                    p.roce.gather(local, out, nbytes, &self.st)
                }
            }
        }
    }

    /// A rank-sharded [m][n] tensor of `esz`-byte elements gathered and laid out as full rows
    /// [m][world * n] at `full`.
    fn gather_cols(&self, local: *const c_void, m: usize, n: usize, esz: usize, full: *mut c_void, big: bool) -> Result<()> {
        if self.world == 1 {
            unsafe { tidelm_cuda::memcpy_async(full, local, m * n * esz, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, &self.st)? };
            return Ok(());
        }
        let nbytes = m * n * esz;
        if let Some(p) = &self.pair {
            if !big && nbytes <= ROCE_BYTES {
                return p.roce.gather_unshard(local, full, m, n * esz, &self.st);
            }
        }
        self.gather(local, nbytes, np(&self.act.gs), big)?;
        ck(unsafe { glm_unshard(self.st.raw(), np(&self.act.gs), 0, full, m as i32, n as i32, self.world as i32, esz as i32) },
           "unshard")
    }

    /// The pair's sum of fp32 [n] partials at `buf` -> bf16 at `out` (decode: a gather and an
    /// order-fixed add, the same bits on both ranks; prefill: NCCL, in fp32 or in bf16).
    fn allreduce(&self, buf: *mut c_void, n: usize, out: *mut c_void, prefill: bool) -> Result<()> {
        let st = self.st.raw();
        if self.world == 1 {
            return ck(unsafe { glm_f32_bf16(st, buf, out, n as i64) }, "f32 -> bf16");
        }
        let p = self.pair.as_ref().unwrap();
        if prefill {
            if self.opt.prefill_reduce_bf16 {
                ck(unsafe { glm_f32_bf16(st, buf, out, n as i64) }, "f32 -> bf16")?;
                return p.comm.allreduce_bf16(out, n, &self.st);
            }
            p.comm.allreduce_f32(buf, n, &self.st)?;
            return ck(unsafe { glm_f32_bf16(st, buf, out, n as i64) }, "f32 -> bf16");
        }
        if n * 4 <= ROCE_BYTES && self.world == 2 {
            return p.roce.gather_sum2(buf, out, n, true, &self.st);
        }
        self.gather(buf, n * 4, np(&self.act.gs), false)?;
        ck(unsafe { glm_sum2(st, np(&self.act.gs), n as i64, out, std::ptr::null_mut()) }, "sum2")
    }

    // ------------------------------------------------------------------ matrices
    /// x [rows][ldx] bf16 -> out [rows][N] through an EXL3 matrix's decode or prefill path.
    fn exl3(&self, m: &Exl3Mat, x: *const c_void, ldx: usize, rows: usize, out: *mut c_void, out_bf16: bool) -> Result<()> {
        self.exl3_on(&self.st, &self.act.x3s, m, x, ldx, rows, out, out_bf16)
    }

    /// exl3 on a given stream with its own scratch (decode rows only off the main stream).
    #[allow(clippy::too_many_arguments)]
    fn exl3_on(&self, st: &Stream, x3: &Exl3Scratch, m: &Exl3Mat, x: *const c_void, ldx: usize, rows: usize, out: *mut c_void,
               out_bf16: bool) -> Result<()> {
        if rows <= MAX_ROWS {
            m.decode(st, &self.members, x3, x, ldx, rows, out, out_bf16)
        } else if rows <= GEMV_ROWS {
            // a short prompt: the decode GEMV over 16-row blocks reads each trellis rows / 16
            // times, where unpacking it writes and rereads 2 bytes a weight (16 bits against 3-5)
            let esz = if out_bf16 { 2 } else { 4 };
            for r0 in (0..rows).step_by(MAX_ROWS) {
                let n = MAX_ROWS.min(rows - r0);
                let xi = unsafe { (x as *const u16).add(r0 * ldx) } as *const c_void;
                let oi = unsafe { (out as *mut u8).add(r0 * m.g * m.n * esz) } as *mut c_void;
                m.decode(st, &self.members, x3, xi, ldx, n, oi, out_bf16)?;
            }
            Ok(())
        } else {
            for g in 0..m.g {
                let o = unsafe { (out as *mut u8).add(g * rows * m.n * if out_bf16 { 2 } else { 4 }) } as *mut c_void;
                m.prefill(&self.st, &self.blas, &self.act.x3s, g, x, ldx, rows, o, out_bf16)?;
            }
            Ok(())
        }
    }

    /// x [rows][ldx] bf16 -> out [rows][n] through a Lin: an EXL3 matrix's decode or prefill path
    /// (exl3_on), or ds41.cu's FP8 / BF16 GEMV and GEMM (lin::gemm, `part` its split-K partials).
    #[allow(clippy::too_many_arguments)]
    fn lin_on(&self, st: &Stream, x3: &Exl3Scratch, part: &DeviceBuffer<f32>, m: &Lin, x: *const c_void, ldx: usize, rows: usize,
              out: *mut c_void, out_bf16: bool) -> Result<()> {
        match m {
            Lin::Exl3(e) => self.exl3_on(st, x3, e, x, ldx, rows, out, out_bf16),
            _ => crate::lin::gemm(st, part, x, ldx, m, rows, out, !out_bf16, m.n_total()),
        }
    }

    /// lin_on on the main stream.
    fn lin(&self, m: &Lin, x: *const c_void, ldx: usize, rows: usize, out: *mut c_void, out_bf16: bool) -> Result<()> {
        self.lin_on(&self.st, &self.act.x3s, &self.act.split_part, m, x, ldx, rows, out, out_bf16)
    }

    /// A Lin's first `budget` bytes into L2 (l2_mat for an EXL3 matrix; a dense one from its start).
    fn l2_lin(&self, m: &Lin, rows: usize, budget: usize) -> Result<()> {
        match m {
            Lin::Exl3(e) => self.l2_mat(e, rows, budget),
            _ => {
                let (base, bytes, _) = m.runs(rows);
                self.l2_runs(base, bytes.min(budget as u64), 0, 1)
            }
        }
    }

    /// The SwiGLU of gate / up halves (`ld` apart a row) -> bf16 [t][n]: GLM-5.3's glm_swiglu, or
    /// with a limit GLM-5.3-Flash's (gate clamped above, up both sides, silu rounded to bf16).
    #[allow(clippy::too_many_arguments)]
    fn swiglu(&self, st: &Stream, g: *const c_void, u: *const c_void, ld: usize, y: *mut c_void, n: usize, t: usize) -> Result<()> {
        if self.cfg.swiglu_limit.is_finite() {
            ck(unsafe { tidelm_kernels::flash::flash_swiglu(st.raw(), g, u, ld as i64, y, n as i64, t as i32, n as i32,
                                                             self.cfg.swiglu_limit) }, "swiglu (limit)")
        } else {
            ck(unsafe { glm_swiglu(st.raw(), g, ld as i64, u, ld as i64, y, n as i64, t as i32, n as i32) }, "swiglu")
        }
    }

    /// y fp32 [rows][n] = x bf16 [rows][k] . W^T, W fp32 [n][k] (F.linear(x.float(), w)), on `st`.
    #[allow(clippy::too_many_arguments)]
    fn linear_f32w_on(&self, st: &Stream, part: *mut c_void, x: *const c_void, ldx: usize, w: &DeviceBuffer<f32>, rows: usize,
                      n: usize, k: usize, y: *mut c_void, splits: usize) -> Result<()> {
        ck(unsafe { ds_linear_f32w(st.raw(), x, ldx as i64, np(w), rows as i32, n as i32, k as i32, splits as i32,
                                   if splits > 1 { part } else { y }, n as i64, part) }, "linear f32w")?;
        if splits > 1 {
            ck(unsafe { ds_splits_reduce(st.raw(), part, splits as i32, rows as i32, n as i32, std::ptr::null_mut(), y,
                                         n as i64) }, "splits reduce")?;
        }
        Ok(())
    }

    /// The side stream starts after the main one's work so far.
    fn fork(&self) -> Result<()> {
        self.ev_fork.record(&self.st)?;
        self.st2.wait_event(&self.ev_fork)?;
        Ok(())
    }

    /// The main stream continues after the side one's work.
    fn join(&self) -> Result<()> {
        self.ev_join.record(&self.st2)?;
        self.st.wait_event(&self.ev_join)?;
        Ok(())
    }

    /// `count` runs of `run` bytes, `stride` apart from `base`, into L2 from the prefetch branch:
    /// it starts where the main stream is and nothing waits for it until the pass's end
    /// (prefetch_join). Decode passes only; a prefill's GEMMs stream at the memory's rate.
    fn l2_runs(&self, base: u64, run: u64, stride: u64, count: usize) -> Result<()> {
        if !self.l2pf || run == 0 || count == 0 {
            return Ok(());
        }
        self.pf_fork.record(&self.st)?;
        self.pf_side.wait_event(&self.pf_fork)?;
        ck(unsafe { glm_l2_runs(self.pf_side.raw(), base, run, stride, count as i32, 8) }, "l2 runs")?;
        self.pf_join.record(&self.pf_side)?;
        self.pf_open.set(true);
        Ok(())
    }

    /// An EXL3 matrix's first `budget` bytes into L2, spread over its decode warps' k ranges
    /// (Exl3Mat::warp_runs): each warp of the coming GEMV starts in L2.
    fn l2_mat(&self, m: &Exl3Mat, rows: usize, budget: usize) -> Result<()> {
        let (base, stride, count) = m.warp_runs(rows);
        self.l2_runs(base, (budget / count).min(stride as usize) as u64, stride, count)
    }

    /// The routed experts' down GEMV (picks `pick`, `p` of them, in `arena`) into L2 from the prefetch
    /// branch: `budget` bytes over the picks' warp ranges (the grouped kernel at split 1: 4 a matrix).
    fn l2_experts(&self, pick: *mut c_void, p: usize, arena: &Arena, k: usize, n: usize, budget: usize, split: usize) -> Result<()> {
        if !self.l2pf || p == 0 {
            return Ok(());
        }
        self.pf_fork.record(&self.st)?;
        self.pf_side.wait_event(&self.pf_fork)?;
        let ranges = 4 * split;
        ck(unsafe { glm_l2_experts(self.pf_side.raw(), pick, p as i32, np(&arena.t2p), np(&arena.k2d), k as i32, n as i32, ranges as i32,
                                   (budget / (ranges * p)) as u64, 8) }, "l2 experts")?;
        self.pf_join.record(&self.pf_side)?;
        self.pf_open.set(true);
        Ok(())
    }

    /// Join an open prefetch branch into the main stream (a captured graph must end joined).
    fn prefetch_join(&self) -> Result<()> {
        if self.pf_open.replace(false) {
            self.st.wait_event(&self.pf_join)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ attention
    #[allow(clippy::too_many_lines)]
    fn attention(&self, l: usize, t: usize, prefill: bool) -> Result<()> {
        let (cfg, a) = (&self.cfg, &self.act);
        let Some(lw) = self.w.layers[l].mla() else {
            // GLM-5.3-Flash's layers; GLM_ABLIT edits their attention's write as it does GLM-5.3's below
            // (until 2026-11-13 it edited only their MLP's)
            self.attention_flash(l, t, prefill)?;
            return self.ablit_rows(l, np(&a.a), t);
        };
        let st = self.st.raw();
        let h = cfg.hidden;
        let hl = self.hl;
        let mtp = cfg.mtp && l == cfg.mtp_layer();
        let kv = self.kv[l].as_ref().ok_or("attention on a layer without a cache")?;
        let split = kv.split;
        // positions, the cache rows they take (a split layer's own, or the spare row, in the row's
        // lane's part), the last row each may attend (the local bound on a split layer, else the
        // position itself), each row's lane offset, and the pass's lane table (positions)
        let (posb, rowsb, bound, koff) = if mtp { (np(&a.mpos), np(&a.mrows), np(&a.mbound), np(&a.mkoff)) }
                                         else { (np(&a.pos), np(&a.rows), np(&a.bound), np(&a.koff)) };
        let (lanes, nl) = if mtp { (at(&a.lanes, MAX_LANES * 4), self.mtp_nl as i32) } else { (np(&a.lanes), self.pass_nl as i32) };
        let p0 = if mtp { self.mtp_pos } else { self.pos };
        let full = cfg.index_full[l];
        let decode = !prefill;
        // decode: the latent / RoPE key / indexer key chain runs on the side stream while this
        // one does the queries (independent until the indexer scores: small GEMVs alone are
        // latency-bound, 55-90 GB/s for q_a / kv_a); prefill keeps one stream (cuBLAS is on it)
        let (sst, x3, part2) = if decode { (&self.st2, &a.x3s2, np(&a.split_part2)) } else { (&self.st, &a.x3s, np(&a.split_part)) };
        let s2 = sst.raw();
        if decode {
            self.fork()?;
        }
        self.exl3_on(sst, x3, &lw.kv_a, np(&a.xn), h, t, np(&a.ckv), true)?;
        let ldk = lw.kv_a.n;
        ck(unsafe { glm_rmsnorm(s2, np(&a.ckv), ldk as i64, std::ptr::null(), 0, np(&lw.kv_norm), np(&a.c), 512, t as i32, 512,
                                1e-6) }, "kv norm")?;
        ck(unsafe { glm_kv_fp8(s2, np(&a.c), 512, rowsb, kv.cq.raw(), kv.cs.raw(), t as i32, 512) }, "latent cache")?;
        ck(unsafe { glm_rope(s2, at(&a.ckv, 512), ldk as i64, 64, np(&a.kr), 64, 64, t as i32, 1, np(&self.w.cos), np(&self.w.sin),
                             posb) }, "rope key")?;
        ck(unsafe { glm_rows_copy(s2, np(&a.kr), 64, rowsb, kv.cr(), t as i32, 64) }, "rope cache")?;
        if full {
            let ix = lw.index.as_ref().unwrap();
            if prefill {
                self.blas.gemm_rm(t, 128, h, Mat { ptr: np(&a.xn), ty: R_16BF, ld: h as i64 }, Mat { ptr: np(&ix.wk), ty: R_16BF, ld: h as i64 },
                                  true, np(&a.ki), R_16BF, 128)?;
            } else {
                // 128 outputs: split K 12 ways (4 blocks of output rows alone left the GPU idle)
                ck(unsafe { ds_linear_bf16(s2, np(&a.xn), h as i64, np(&ix.wk), t as i32, 128, h as i32, 12, part2,
                                           std::ptr::null_mut(), 128, part2) }, "index wk")?;
                ck(unsafe { ds_splits_reduce(s2, part2, 12, t as i32, 128, np(&a.ki), std::ptr::null_mut(), 128) }, "wk reduce")?;
            }
            ck(unsafe { glm_index_key(s2, np(&a.ki), 128, np(&ix.kn_w), np(&ix.kn_b), np(&self.w.cos), np(&self.w.sin), posb,
                                      rowsb, kv.iq.unwrap().raw(), kv.is.unwrap().raw(), t as i32) }, "index key")?;
            self.linear_f32w_on(sst, part2, np(&a.xn), h, &ix.wp, t, 32, h, np(&a.iw), if prefill { 1 } else { 24 })?;
        }
        let inv_d = (cfg.index_dim as f32).powf(-0.5);
        let wscale = (cfg.index_heads as f32).powf(-0.5);
        // decode: the indexer's query chain, scores and top-k, on `ist`; split: each rank scores its
        // own positions and sends its top-k scores with the queries
        let index_decode = |ist: &Stream, x3: &Exl3Scratch| -> Result<()> {
            let ix = lw.index.as_ref().unwrap();
            let s = ist.raw();
            self.exl3_on(ist, x3, &ix.wq_b, np(&a.qr), cfg.q_lora, t, np(&a.qi), true)?;
            ck(unsafe { glm_rope(s, np(&a.qi), 4096, 128, np(&a.qi), 4096, 128, t as i32, 32, np(&self.w.cos), np(&self.w.sin),
                                 posb) }, "rope index q")?;
            let (ix_q, ix_s) = (kv.iq.unwrap().raw(), kv.is.unwrap().raw());
            if split {
                let lim = self.s_loc.min(self.opt.max_seq.div_ceil(self.world));
                ck(unsafe { glm_index_scores(s, np(&a.qi), np(&a.iw), wscale, ix_q, ix_s, posb, t as i32, lim as i32,
                                             self.world as i32, self.rank as i32, 0, inv_d, np(&a.scores), lim as i64, lanes, nl) },
                   "index scores")?;
                let vals = at(&a.qsend, hl * 576 * 2);
                ck(unsafe { glm_topk(s, np(&a.scores), lim as i64, posb, self.world as i32, self.rank as i32, lim as i32,
                                     TOPK as i32, t as i32, np(&a.idx), TOPK as i64, vals, (self.qrow / 4) as i64) }, "topk")
            } else {
                let lim = self.opt.max_seq;
                ck(unsafe { glm_index_scores(s, np(&a.qi), np(&a.iw), wscale, ix_q, ix_s, posb, t as i32, lim as i32, 1, 0, 0,
                                             inv_d, np(&a.scores), lim as i64, lanes, nl) }, "index scores")?;
                ck(unsafe { glm_topk(s, np(&a.scores), lim as i64, posb, 1, 0, lim as i32, TOPK as i32, t as i32, np(&a.idx),
                                     TOPK as i64, std::ptr::null_mut(), 0) }, "topk")
            }
        };
        // q_a, its norm, q_b (this rank's heads), RoPE on its last 64 dims, the absorbed query
        self.exl3(&lw.q_a, np(&a.xn), h, t, np(&a.qa), true)?;
        ck(unsafe { glm_rmsnorm(st, np(&a.qa), cfg.q_lora as i64, std::ptr::null(), 0, np(&lw.q_norm), np(&a.qr),
                                cfg.q_lora as i64, t as i32, cfg.q_lora as i32, 1e-6) }, "q norm")?;
        if full && decode && self.index_side {
            // the side stream, past the key chain it runs: wq_b, the scores and the top-k beside
            // q_b, RoPE and absorb_q (their inputs, qr and the key cache, are ready here)
            self.ev_fork2.record(&self.st)?;
            sst.wait_event(&self.ev_fork2)?;
            index_decode(sst, x3)?;
        }
        self.exl3(&lw.q_b, np(&a.qr), cfg.q_lora, t, np(&a.qb), true)?;
        let qrow = if decode { self.qrow / 2 } else { hl * 576 };
        let qbase = if decode { np(&a.qsend) } else { np(&a.qf) };
        let qrope = unsafe { (qbase as *mut u16).add(512) } as *mut c_void;
        ck(unsafe { glm_rope(st, at(&a.qb, 192), (hl * 256) as i64, 256, qrope, qrow as i64, 576, t as i32, hl as i32,
                             np(&self.w.cos), np(&self.w.sin), posb) }, "rope q")?;
        if decode {
            ck(unsafe { glm_absorb_q(st, np(&a.qb), (hl * 256) as i64, 256, np(&lw.kvb_q), np(&lw.kvb_s), qbase, qrow as i64,
                                     576, t as i32, hl as i32) }, "absorb q")?;
        } else {
            ck(unsafe { glm_kvb_dequant(st, np(&lw.kvb_q), np(&lw.kvb_s), np(&a.kvb_bf), (hl * 448) as i64) }, "kv_b dequant")?;
            // per head: q_lat [t][512] = q_nope [t][192] . Wuk [192][512]
            self.blas.gemm_rm_batched(t, 512, 192, Mat { ptr: np(&a.qb), ty: R_16BF, ld: (hl * 256) as i64 }, 256,
                                      Mat { ptr: np(&a.kvb_bf), ty: R_16BF, ld: 512 }, 448 * 512, false, qbase, R_16BF,
                                      qrow as i64, 576, hl)?;
        }
        let s_all = p0 + t; // positions [0, S) once this step's rows are written
        let dense_causal = prefill && s_all <= TOPK;
        if full && prefill {
            let ix = lw.index.as_ref().unwrap();
            self.exl3(&ix.wq_b, np(&a.qr), cfg.q_lora, t, np(&a.qi), true)?;
            ck(unsafe { glm_rope(st, np(&a.qi), 4096, 128, np(&a.qi), 4096, 128, t as i32, 32, np(&self.w.cos), np(&self.w.sin),
                                 posb) }, "rope index q")?;
        }
        if full && decode && !self.index_side {
            // after q_b on this stream (wq_b alone on a third stream measured the same: in-boot A/B,
            // 1 / 4 / 8 rows -0.2 / -0.2 / +0.1%; the pair reads at ~177 GB/s either way)
            index_decode(&self.st, &a.x3s)?;
        }
        if decode {
            self.join()?;
            // kv_b's value rows (each head's rows 192..448 of 448, FP8 [512]: 32 runs of 128 KB) for
            // absorb_o, during the gathers and the core
            self.l2_runs(lw.kvb_q.raw() as u64 + (192 * 512) as u64, (256 * 512) as u64, (448 * 512) as u64, hl)?;
        }
        let scale = (cfg.qk_dim() as f32).powf(-0.5);
        if decode && split {
            // each rank scores and attends its own positions for every head
            let nbytes = t * self.qrow;
            self.gather(np(&a.qsend), nbytes, np(&a.gs), false)?;
            if full {
                ck(unsafe { glm_split_share(st, np(&a.gs), nbytes as i64, self.qrow as i64, (hl * 576 * 2) as i64, np(&a.idx),
                                            TOPK as i64, self.rank as i32, TOPK as i32, t as i32) }, "split share")?;
            }
            let hh = cfg.heads;
            let (ns, chunk) = decode_split(TOPK, hh, t);
            ck(unsafe { glm_mla(st, MLA_DECODE_MT, np(&a.gs), (nbytes / 2) as i64, (self.qrow / 2) as i64, 576, hl as i32, kv.cq.raw(), kv.cs.raw(),
                                kv.cr(), 0, np(&a.idx), TOPK as i64, TOPK as i32, 0, bound, t as i32, hh as i32, scale,
                                ns as i32, chunk as i32, np(&a.pm), np(&a.pl), np(&a.pacc), std::ptr::null_mut(), 0, 0,
                                koff) },
               "mla (split)")?;
            // o_proj's weights while the partials combine, the gather waits and absorb_o runs (memory
            // nearly idle); issued before the core attends, they were evicted by its partials past 2 rows
            self.l2_mat(&lw.o, t, PF_O)?;
            ck(unsafe { glm_mla_combine(st, np(&a.pm), np(&a.pl), np(&a.pacc), t as i32, hh as i32, ns as i32,
                                        std::ptr::null_mut(), 0, 0, np(&a.own_o), np(&a.own_l), np(&a.send2), self.row2 as i64,
                                        hl as i32, (self.rank * hl) as i32) }, "mla combine (split)")?;
            let n2 = t * self.row2;
            self.gather(np(&a.send2), n2, np(&a.gs), false)?;
            let recv = at(&a.gs, (1 - self.rank) * n2);
            ck(unsafe { glm_mla_merge(st, np(&a.own_o), np(&a.own_l), recv, self.row2 as i64, t as i32, hl as i32, np(&a.olat)) },
               "mla merge")?;
        } else if decode {
            // the MTP layer (or an unsplit cache): this rank's heads over the whole cache
            let (ns, chunk) = decode_split(TOPK, hl, t);
            ck(unsafe { glm_mla(st, MLA_DECODE_MT, qbase, 0, qrow as i64, 576, hl as i32, kv.cq.raw(), kv.cs.raw(), kv.cr(), 0,
                                np(&a.idx), TOPK as i64, TOPK as i32, 1, bound, t as i32, hl as i32, scale, ns as i32, chunk as i32,
                                np(&a.pm), np(&a.pl), np(&a.pacc), std::ptr::null_mut(), 0, 0, koff) }, "mla")?;
            self.l2_mat(&lw.o, t, PF_O)?;
            ck(unsafe { glm_mla_combine(st, np(&a.pm), np(&a.pl), np(&a.pacc), t as i32, hl as i32, ns as i32, np(&a.olat),
                                        (hl * 512) as i64, 512, std::ptr::null_mut(), std::ptr::null_mut(),
                                        std::ptr::null_mut(), 0, 0, 0) }, "mla combine")?;
        } else {
            // prefill (one lane, the selected one): a split layer's caches for [0, S) gathered into
            // position order first
            let b = kv.lane_bases(self.lane);
            let (cq, cs, cr, iq, is, split_n) = if split {
                let n = s_all.div_ceil(self.world);
                let big = true;
                self.gather(b[0], n * 512, np(&a.gcq), big)?;
                self.gather(b[1], n * 16, np(&a.gcs), big)?;
                self.gather(b[2], n * 128, np(&a.gcr), big)?;
                if full {
                    self.gather(b[3], n * 128, np(&a.giq), big)?;
                    self.gather(b[4], n * 4, np(&a.gis), big)?;
                }
                (np(&a.gcq), np(&a.gcs), np(&a.gcr), np(&a.giq), np(&a.gis), n)
            } else {
                let (iq, is) = if full { (b[3], b[4]) } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                (b[0], b[1], b[2], iq, is, 0)
            };
            if full && !dense_causal {
                // rows in blocks that bound the [rows, S] scores
                let step = (SCORE_VALUES / s_all.max(1)).max(1);
                let mut r0 = 0;
                while r0 < t {
                    let n = step.min(t - r0);
                    let pr = unsafe { (posb as *mut i32).add(r0) } as *mut c_void;
                    ck(unsafe { glm_index_scores(st, at(&a.qi, r0 * 4096), at(&a.iw, r0 * 32), wscale, iq, is, pr,
                                                 n as i32, s_all as i32, 1, 0, split_n as i32, inv_d, np(&a.scores),
                                                 s_all as i64, std::ptr::null(), 0) }, "index scores (prefill)")?;
                    ck(unsafe { glm_topk(st, np(&a.scores), s_all as i64, pr, 1, 0, s_all as i32, TOPK as i32,
                                         n as i32, at(&a.idx, r0 * TOPK), TOPK as i64, std::ptr::null_mut(), 0) }, "topk (prefill)")?;
                    r0 += n;
                }
            }
            let (idx, k) = if dense_causal { (std::ptr::null_mut(), s_all) } else { (np(&a.idx), TOPK) };
            let posp = posb;
            let chunk = k.div_ceil(32) * 32;
            ck(unsafe { glm_mla(st, 2, qbase, 0, qrow as i64, 576, hl as i32, cq, cs, cr, split_n as i32, idx, TOPK as i64,
                                k as i32, 1, posp, t as i32, hl as i32, scale, 1, chunk as i32, std::ptr::null_mut(),
                                std::ptr::null_mut(), std::ptr::null_mut(), np(&a.olat), (hl * 512) as i64, 512,
                                std::ptr::null()) }, "mla (prefill)")?;
        }
        // the latent output through kv_b's value half, o_proj (this rank's head columns), summed
        if decode {
            ck(unsafe { glm_absorb_o(st, np(&a.olat), (hl * 512) as i64, 512, np(&lw.kvb_q), np(&lw.kvb_s), np(&a.o),
                                     (hl * 256) as i64, t as i32, hl as i32) }, "absorb o")?;
        } else {
            // per head: o [t][256] = o_lat [t][512] . Wuv^T (Wuv [256][512], rows 192.. of the head's kv_b)
            self.blas.gemm_rm_batched(t, 256, 512, Mat { ptr: np(&a.olat), ty: R_16BF, ld: (hl * 512) as i64 }, 512,
                                      Mat { ptr: at(&a.kvb_bf, 192 * 512), ty: R_16BF, ld: 512 }, 448 * 512, true, np(&a.o),
                                      R_16BF, (hl * 256) as i64, 256, hl)?;
        }
        self.exl3(&lw.o, np(&a.o), hl * 256, t, np(&a.f32buf), false)?;
        if let (true, Mlp::Moe { router, .. }) = (decode, &self.w.layers[l].mlp) {
            // the router's weights during the sum's gather and the norm
            self.l2_runs(router.raw() as u64, (router.len() * 2) as u64, 0, 1)?;
        }
        self.allreduce(np(&a.f32buf), t * h, np(&a.a), prefill)?;
        self.ablit_rows(l, np(&a.a), t)
    }

    /// GLM_ABLIT: layer l's direction projected out of `t` rows of a residual write at `x` (bf16
    /// [t][hidden]), when l is edited. Both ranks hold the same full rows here (after the sum or
    /// the gather), so both compute the same bits.
    fn ablit_rows(&self, l: usize, x: *mut c_void, t: usize) -> Result<()> {
        let Some((r, alpha)) = self.ablit.as_ref().and_then(|ab| ab.of(l)) else { return Ok(()) };
        let h = self.cfg.hidden;
        ck(unsafe { glm_rank1(self.st.raw(), x, h as i64, r, alpha, t as i32, h as i32) }, "ablit")
    }

    // ------------------------------------------------------------------ MLP
    /// A layer's MLP over `t` rows of xn -> a: dense, or the MoE's routing and experts.
    fn mlp(&self, l: usize, t: usize, prefill: bool) -> Result<()> {
        let (cfg, lw, a) = (&self.cfg, &self.w.layers[l], &self.act);
        let st = self.st.raw();
        let h = cfg.hidden;
        let w = self.world;
        match &lw.mlp {
            Mlp::Dense { gate_up, down } => {
                self.lin(gate_up, np(&a.xn), h, t, np(&a.gu), true)?;
                let (n, uo, ld) = gate_up.gu_layout(t, GEMV_ROWS);
                self.swiglu(&self.st, np(&a.gu), at(&a.gu, uo), ld, np(&a.dact), n, t)?;
                self.gather_cols(np(&a.dact), t, n, 2, np(&a.dfull), prefill)?;
                self.lin(down, np(&a.dfull), n * w, t, np(&a.shout), false)?;
                let dn = down.n_total();
                ck(unsafe { glm_moe_out(st, std::ptr::null(), np(&a.shout), np(&a.mout), (t * dn) as i64) }, "dense out")?;
                self.gather_cols(np(&a.mout), t, dn, 2, np(&a.a), prefill)?;
                self.ablit_rows(l, np(&a.a), t)
            }
            Mlp::Moe { .. } | Mlp::Routed { .. } => {
                // rows in sub-chunks: the routed scratch is sized for moe_rows
                let sub = if prefill { self.opt.moe_rows } else { t };
                let mut r0 = 0;
                while r0 < t {
                    let n = sub.min(t - r0);
                    self.moe_exact(l, r0, n)?;
                    self.moe_rest(l, r0, n, prefill)?;
                    r0 += n;
                }
                Ok(())
            }
        }
    }

    /// MoE layer l's hot-read candidates for decode rows: [MAX_ROWS * topk][2] of act.hot, one
    /// region a decoder MoE layer (the async table is all of them) and one for the MTP layer.
    fn hot_region(&self, l: usize) -> *mut c_void {
        let i = self.moe_layers.binary_search(&l).unwrap_or(self.moe_layers.len());
        at(&self.act.hot, i * MAX_ROWS * self.cfg.topk * 2)
    }

    /// The MoE layer's router over rows [r0, r0 + n) of xn and its exact (unmasked) top-k: the
    /// demand, miss counters and hot-read candidates (decode rows only: a prefill's are never
    /// read, and its rows would overrun the candidates' buffer) come from these.
    ///
    /// Decode rows: the shared expert's gate/up and activation (shared_up) start on the side stream
    /// here, beside the router chain, whose kernels leave the memory mostly idle, and run on beside
    /// the routed gate/up; moe_rows joins them before the gather (sh_open).
    fn moe_exact(&self, l: usize, r0: usize, n: usize) -> Result<()> {
        let (cfg, a) = (&self.cfg, &self.act);
        let Some(moe) = self.w.layers[l].mlp.moe() else { return Err("moe_exact on a dense layer".into()) };
        let (router, router_bf16, bias) = (moe.router, moe.router_bf16, moe.bias);
        let (e, h) = (cfg.experts, cfg.hidden);
        let decode = n * cfg.topk <= 64;
        if let (true, Some((sh_gate_up, _))) = (decode, moe.shared) {
            self.fork()?;
            self.shared_up(&self.st2, &a.x3s2, sh_gate_up, self.arena_of(l).inter_l, at(&a.xn, r0 * h), n)?;
            self.sh_open.set(true);
        }
        let allowed = self.allowed_ptr(l);
        let hot = if n <= MAX_ROWS { self.hot_region(l) } else { std::ptr::null_mut() };
        // the fp16 router read as the fp32 one it widens to: F.linear(x.float(), w.float())'s bits at half
        // the bytes (6.3 -> 3.1 MB a layer)
        let splits = if n <= MAX_ROWS { 6 } else { 1 };
        let part = np(&a.split_part);
        if router_bf16 {
            // GLM-5.3-Flash's (and Inkling 2's) bf16 router: F.linear(x, w) with fp32 sums, fp32 out
            ck(unsafe { ds_linear_bf16(self.st.raw(), at(&a.xn, r0 * h), h as i64, np(router), n as i32, e as i32, h as i32,
                                       splits as i32, std::ptr::null_mut(), if splits > 1 { part } else { np(&a.logits) }, e as i64,
                                       part) }, "router bf16")?;
        } else {
            ck(unsafe { ds_linear_f16w(self.st.raw(), at(&a.xn, r0 * h), h as i64, np(router), n as i32, e as i32, h as i32,
                                       splits as i32, if splits > 1 { part } else { np(&a.logits) }, e as i64, part) },
               "router f16w")?;
        }
        if splits > 1 {
            ck(unsafe { ds_splits_reduce(self.st.raw(), part, splits as i32, n as i32, e as i32, std::ptr::null_mut(),
                                         np(&a.logits), e as i64) }, "router reduce")?;
        }
        ck(unsafe { glm_router_e(self.st.raw(), np(&a.logits), np(bias), std::ptr::null(), std::ptr::null(), n as i32,
                                 cfg.topk as i32, cfg.routed_scaling, np(&a.eids), np(&a.ew), allowed, hot, std::ptr::null(),
                                 std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut(),
                                 std::ptr::null_mut(), 0, std::ptr::null(), e as i32) }, "router (exact)")
    }

    /// Join the shared gate/up moe_exact left running, if it did.
    fn shared_join(&self) -> Result<()> {
        if self.sh_open.replace(false) {
            self.join()?;
        }
        Ok(())
    }

    /// Layer l's arena: the MTP layer's own, else the decoder's.
    fn arena_of(&self, l: usize) -> &Arena {
        if self.cfg.mtp && l == self.cfg.mtp_layer() { self.mtp_arena.as_ref().unwrap() } else { &self.arena }
    }

    /// The shared expert's gate/up over `n` rows of x -> its activation, into the pair buffer after
    /// the routed rows (n x topk of them).
    fn shared_up(&self, sst: &Stream, x3: &Exl3Scratch, sh_gate_up: &Lin, il: usize, x: *mut c_void, n: usize) -> Result<()> {
        let a = &self.act;
        let part = if std::ptr::eq(sst, &self.st2) { &a.split_part2 } else { &a.split_part };
        self.lin_on(sst, x3, part, sh_gate_up, x, self.cfg.hidden, n, np(&a.gu), true)?;
        let hsh = at(&a.pair, n * self.cfg.topk * il * 2);
        let (hn, uo, ld) = sh_gate_up.gu_layout(n, GEMV_ROWS);
        debug_assert_eq!(hn, il);
        self.swiglu(sst, np(&a.gu), at(&a.gu, uo), ld, hsh, il, n)
    }

    fn allowed_ptr(&self, l: usize) -> *mut c_void {
        if self.cfg.mtp && l == self.cfg.mtp_layer() { np(&self.all_ones) } else { at(&self.allowed, l * self.cfg.experts) }
    }

    /// The MoE layer's routing over the residents (after any hot read was installed) and its
    /// experts over rows [r0, r0 + n) of xn -> the same rows of a.
    fn moe_rest(&self, l: usize, r0: usize, n: usize, prefill: bool) -> Result<()> {
        let (cfg, a) = (&self.cfg, &self.act);
        let Some(moe) = self.w.layers[l].mlp.moe() else { return Err("moe on a dense layer".into()) };
        let bias = moe.bias;
        let (e, h) = (cfg.experts, cfg.hidden);
        let mtp = cfg.mtp && l == cfg.mtp_layer();
        let (lut, arena) = if mtp { (np(&self.mtp_lut), self.mtp_arena.as_ref().unwrap()) } else { (at(&self.lut, l * e), &self.arena) };
        ck(unsafe { glm_router_e(self.st.raw(), np(&a.logits), np(bias), self.allowed_ptr(l), lut, n as i32, cfg.topk as i32,
                                 cfg.routed_scaling, np(&a.pick), np(&a.wts), std::ptr::null(), std::ptr::null_mut(), np(&a.eids),
                                 np(&a.ew), at(&self.demand, l * e), np(&self.miss), std::ptr::null(),
                                 if mtp { std::ptr::null_mut() } else { np(&self.lane_miss) },
                                 if mtp { std::ptr::null_mut() } else { at(&self.lane_demand, l * e) },
                                 (self.cfg.n_layers() * e) as i64, at(&a.rlane, r0), e as i32) }, "router")?;
        // the decoder's next layer, whose first weights load while this one's output is gathered
        let next = if mtp || l + 1 >= cfg.layers { None } else { Some(&self.w.layers[l + 1]) };
        self.moe_rows(moe.shared, arena, at(&a.xn, r0 * h), n, prefill, at(&a.a, r0 * h), next)?;
        self.ablit_rows(l, at(&a.a, r0 * h), n)
    }

    /// Split-K of the routed experts' decode GEMVs (gate + up, down) for a block of `n` rows. A decode
    /// call gives each (expert, 128 columns) one block of four warps over the whole K range: 128 blocks
    /// for a row's gate + up, 192 for its down - too few warps for the codebook's arithmetic to keep up
    /// with the bytes, and exlr8's codebook (mcg plus the E4M3 rounding) is the heavier one. Split-K
    /// multiplies the blocks. glm_bench_moe, cold exlr8 experts, split 1 -> the split here: gate + up
    /// 2-bit 1 row 147 -> 133 us (4), 2 rows 230 -> 191 (2), 4 rows 362 -> 340, 8 rows 620 -> 606;
    /// 3-bit 184 -> 182, 323 -> 272, 514 -> 473, 912 -> 863; down 3-bit 1 row 116 -> 97 (2), flat or
    /// worse from 2 rows up (142 -> 147), so 1 there. (EXL3's mcg gains too - 3-bit gate + up 2 rows
    /// 296 -> 263 - but its packs keep split 1: the sums' order they have always had.)
    fn routed_splits(&self, arena: &Arena, decode: bool, n: usize) -> (i32, i32) {
        if !decode || !self.routed_split.unwrap_or(is_exlr8(arena.cb)) {
            return (1, 1);
        }
        if n == 1 { (4, 2) } else { (2, 1) }
    }

    /// One block of MoE rows (routing done: pick / wts): the shared expert (`shared`: its gate | up
    /// and down; Inkling 2 has none) and the routed picks, their intermediates in one gather, the
    /// summed hidden columns in another -> out bf16 [n][H].
    #[allow(clippy::too_many_arguments)]
    fn moe_rows(&self, shared_x: Option<(&Lin, &Lin)>, arena: &Arena, x: *mut c_void, n: usize, prefill: bool,
                out: *mut c_void, next: Option<&crate::weights::Layer>) -> Result<()> {
        let (cfg, a) = (&self.cfg, &self.act);
        let st = self.st.raw();
        let h = cfg.hidden;
        let k = cfg.topk;
        let p = n * k;
        let il = arena.inter_l;
        let dn = arena.down_n;
        let w = self.world;
        // the shared expert's gate/up -> its activation, into the pair buffer after the routed rows
        // (decode rows: already, beside the router chain: moe_exact)
        let decode = p <= 64;
        let (sst, x3) = if decode { (&self.st2, &a.x3s2) } else { (&self.st, &a.x3s) };
        if let (false, Some((sh_gate_up, _))) = (decode, shared_x) {
            self.shared_up(sst, x3, sh_gate_up, il, x, n)?;
        }
        // Inkling 2's softcapped SwiGLU is exl3m_gateup's act_mode 2: its prefill takes the fat tile
        // without the fused epilogue (which is the plain SwiGLU's)
        let soft = cfg.is_inkling();
        let hsh = at(&a.pair, p * il * 2);
        // routed: grouping, rotation, gate/up, the down projection's input rotation
        let slots = arena.slots as i32;
        let (maxm, nexp) = if decode {
            unsafe { exl3m_group(np(&a.pick), np(&a.uids), np(&a.ucount), np(&a.members), n as i32, k as i32, slots, MAX_MEMBERS, st) };
            (MAX_MEMBERS, p as i32)
        } else {
            let nb = unsafe { ds_route_blocks(p as i32, arena.slots as i32, 64) };
            ck(unsafe { ds_route_large(st, np(&a.pick), p as i32, k as i32, arena.slots as i32, np(&a.route_work),
                                       np(&a.block_slot), np(&a.block_pair), np(&a.block_route), 64) }, "route blocks")?;
            ck(unsafe { glm_member_codes(st, np(&a.block_pair), nb * 64, k as i32, np(&a.members)) }, "member codes")?;
            ck(unsafe { glm_count_live(st, np(&a.block_slot), nb, np(&a.ucount)) }, "live blocks")?;
            (64, nb)
        };
        let uids = if decode { np(&a.uids) } else { np(&a.block_slot) };
        // prefill: the smem tile for the decoder's arena (the shipped mul1 2-3-bit kernel, or the
        // mixed-width one), the grouped GEMV for the MTP layer's
        let up_tiled = !decode && arena.prefill_tiled;
        let mixed = arena.cb != CB_MUL1 || arena.max_k2 > 6;
        let (sk_up, sk_dn) = self.routed_splits(arena, decode, n);
        // an exlr8 pack's sides are the layer's signs times one scale a 128-block: one rotation a row
        let shared = self.rot1 && is_exlr8(arena.cb);
        unsafe {
            if shared {
                exl3m_rot_in_shared(x, h as i32, np(&a.pick), arena.pool(3), arena.pool(4), np(&a.xh0), np(&a.xh1), n as i32,
                                    h as i32, k as i32, slots, 1, st);
            } else {
                exl3m_rot_in(x, h as i32, np(&a.pick), arena.pool(3), arena.pool(4), np(&a.xh0), np(&a.xh1), n as i32, h as i32,
                             k as i32, slots, 1, st);
            }
            if up_tiled && self.fat && soft {
                exl3m_prefill_fat(np(&a.xh0), np(&a.xh1), np(&arena.t1p), np(&arena.t3p), np(&arena.k2g), np(&arena.k2u), uids,
                                  np(&a.ucount), np(&a.members), np(&a.zup), h as i32, il as i32, p as i32, k as i32, nexp, 2,
                                  arena.cb, arena.max_k2.max(6), st);
            } else if up_tiled && self.fat {
                // the fat tile with the epilogue fused: xd straight into the pair buffer
                let suh2 = (arena.pool(5) as *mut u16).add(self.rank * il) as *const c_void;
                exl3m_prefill_fat_gateup(np(&a.xh0), np(&a.xh1), np(&arena.t1p), np(&arena.t3p), np(&arena.k2g), np(&arena.k2u),
                                         uids, np(&a.ucount), np(&a.members), h as i32, il as i32, p as i32, k as i32, nexp,
                                         arena.cb, arena.max_k2.max(6), arena.pool(6), arena.pool(7), suh2, cfg.moe_inter as i32,
                                         cfg.swiglu_limit, np(&a.pair), st);
            } else if up_tiled && mixed {
                exl3m_prefill_smem_cb(np(&a.xh0), np(&a.xh1), np(&arena.t1p), np(&arena.t3p), np(&arena.k2g), np(&arena.k2u),
                                      uids, np(&a.ucount), np(&a.members), np(&a.zup), h as i32, il as i32, p as i32,
                                      k as i32, nexp, 2, arena.cb, arena.max_k2, st);
            } else if up_tiled {
                exl3m_prefill_smem_mode(np(&a.xh0), np(&a.xh1), np(&arena.t1p), np(&arena.t3p), np(&arena.k2g), np(&arena.k2u),
                                        uids, np(&a.ucount), np(&a.members), np(&a.zup), h as i32, il as i32, p as i32,
                                        k as i32, nexp, 2, 4, 1, 8, -4, st);
            } else {
                exl3m_grouped_cap(np(&a.xh0), np(&a.xh1), np(&arena.t1p), np(&arena.t3p), np(&arena.k2g), np(&arena.k2u), uids,
                                  np(&a.ucount), np(&a.members), np(&a.zup), h as i32, il as i32, p as i32, sk_up, maxm, k as i32,
                                  nexp, 2, 8, 4, if decode { DECODE_PF_ROUTED } else { 2 }, 2, arena.max_k2.max(8), arena.cb,
                                  n as i32, st);
            }
            if !(up_tiled && self.fat && !soft) {
                let suh2 = (arena.pool(5) as *mut u16).add(self.rank * il) as *const c_void;
                exl3m_gateup(np(&a.zup), np(&a.pick), arena.pool(6), arena.pool(7), suh2, np(&a.pair), n as i32, p as i32, il as i32,
                             if up_tiled { 1 } else { sk_up }, k as i32, slots, cfg.moe_inter as i32, cfg.swiglu_limit,
                             if soft { 2 } else { 1 }, st);
            }
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "routed up")?;
        self.shared_join()?;
        if decode {
            // during the gather: the routed experts' down rows (the critical path), then the shared
            // down's, which then reads L2 beside them
            self.l2_experts(np(&a.pick), p, arena, il * w, dn, PF_DOWN, sk_dn as usize)?;
            if let Some((_, sh_down)) = shared_x {
                self.l2_lin(sh_down, n, PF_SH_DOWN)?;
            }
        }
        // one gather: both ranks' [routed xd | shared act]
        let per = p * il * 2 + if shared_x.is_some() { n * il * 2 } else { 0 };
        if w > 1 {
            self.gather(np(&a.pair), per, np(&a.gs), prefill)?;
            ck(unsafe { glm_unshard(st, np(&a.gs), (per / 2) as i64, np(&a.xdf), p as i32, il as i32, w as i32, 2) }, "unshard xd")?;
            if shared_x.is_some() {
                ck(unsafe { glm_unshard(st, at(&a.gs, p * il * 2), (per / 2) as i64, np(&a.hf), n as i32, il as i32, w as i32, 2) },
                   "unshard shared")?;
            }
        } else {
            // One box: the pair's collectives are copies (these two, the output's below, o_proj's f32 ->
            // bf16 in the attention). Reading each source where it is instead - 3 launches a MoE layer and
            // 1 an attention layer fewer, 177 a pass, no value moved - measured nothing: GLM-5.3-Flash,
            // one Spark, in-boot A/B 2026-11-13 (3 ABBA rounds, 2.5K context), 1 / 2 / 4 / 8 rows
            // +0.1 / +0.2 / +0.4 / -0.2%, the MTP pass -1.2%. The copies are 2-3 us each and run under
            // the prefetch branch, which uses the memory meanwhile. Not taken.
            unsafe {
                tidelm_cuda::memcpy_async(np(&a.xdf), np(&a.pair), p * il * 2, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, &self.st)?;
                if shared_x.is_some() {
                    tidelm_cuda::memcpy_async(np(&a.hf), hsh, n * il * 2, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, &self.st)?;
                }
            }
        }
        // routed down + the weighted combine over picks; the shared down (side stream); summed, gathered
        let kd = il * w;
        let side = decode && shared_x.is_some();
        if side {
            self.fork()?;
        }
        let part = if decode { &a.split_part2 } else { &a.split_part };
        if let Some((_, sh_down)) = shared_x {
            self.lin_on(sst, x3, part, sh_down, np(&a.hf), kd, n, np(&a.shout), false)?;
        }
        unsafe {
            if up_tiled && self.fat {
                exl3m_prefill_fat(np(&a.xdf), np(&a.xdf), np(&arena.t2p), np(&arena.t2p), np(&arena.k2d), np(&arena.k2d),
                                  uids, np(&a.ucount), np(&a.members), np(&a.zd), kd as i32, dn as i32, p as i32, k as i32,
                                  nexp, 1, arena.cb, arena.max_k2.max(6), st);
            } else if up_tiled && mixed {
                exl3m_prefill_smem_cb(np(&a.xdf), np(&a.xdf), np(&arena.t2p), np(&arena.t2p), np(&arena.k2d), np(&arena.k2d),
                                      uids, np(&a.ucount), np(&a.members), np(&a.zd), kd as i32, dn as i32, p as i32,
                                      k as i32, nexp, 1, arena.cb, arena.max_k2, st);
            } else if up_tiled {
                exl3m_prefill_smem_mode(np(&a.xdf), np(&a.xdf), np(&arena.t2p), np(&arena.t2p), np(&arena.k2d), np(&arena.k2d),
                                        uids, np(&a.ucount), np(&a.members), np(&a.zd), kd as i32, dn as i32, p as i32,
                                        k as i32, nexp, 1, 4, 1, 8, -4, st);
            } else {
                exl3m_grouped_cap(np(&a.xdf), np(&a.xdf), np(&arena.t2p), np(&arena.t2p), np(&arena.k2d), np(&arena.k2d), uids,
                                  np(&a.ucount), np(&a.members), np(&a.zd), kd as i32, dn as i32, p as i32, sk_dn, maxm, k as i32,
                                  nexp, 1, 8, 4, if decode { DECODE_PF_ROUTED } else { 2 }, 2, arena.max_k2.max(8), arena.cb,
                                  n as i32, st);
            }
            if shared {
                exl3m_down_combine_shared(np(&a.zd), np(&a.pick), arena.pool(8), np(&a.wts), np(&a.local), n as i32, p as i32,
                                          dn as i32, if up_tiled { 1 } else { sk_dn }, k as i32, slots, st);
            } else {
                exl3m_down_combine(np(&a.zd), np(&a.pick), arena.pool(8), np(&a.wts), np(&a.local), n as i32, p as i32, dn as i32,
                                   if up_tiled { 1 } else { sk_dn }, k as i32, slots, st);
            }
        }
        ck(unsafe { tidelm_cuda::ffi::cudaGetLastError() }, "routed down")?;
        if side {
            self.join()?;
        }
        if decode {
            // the next layer's q_a and kv_a during the output's gather and the norms
            match next.map(|nw| &nw.attn) {
                Some(crate::weights::Attn::Mla(m)) => {
                    self.l2_mat(&m.q_a, n, PF_QA)?;
                    self.l2_mat(&m.kv_a, n, PF_KVA)?;
                }
                Some(crate::weights::Attn::Kda(k)) => self.l2_lin(&k.proj, n, PF_QA + PF_KVA)?,
                Some(crate::weights::Attn::Dsa(d)) => self.l2_lin(&d.proj_a, n, PF_QA + PF_KVA)?,
                Some(crate::weights::Attn::Ink(k)) => self.l2_lin(&k.proj, n, PF_QA + PF_KVA)?,
                None => {}
            }
        }
        if shared_x.is_some() {
            ck(unsafe { glm_moe_out(st, np(&a.local), np(&a.shout), np(&a.mout), (n * dn) as i64) }, "moe out")?;
        } else {
            // no shared expert: bf16 of the routed sum alone (the kernel's first operand is optional)
            ck(unsafe { glm_moe_out(st, std::ptr::null(), np(&a.local), np(&a.mout), (n * dn) as i64) }, "moe out")?;
        }
        self.gather_cols(np(&a.mout), n, dn, 2, out, prefill)
    }

    // ------------------------------------------------------------------ model
    /// Host -> device of a pass's token ids, its lane table (`groups`: each lane's (lane, rows,
    /// first position), its rows in order) and its rows' temperatures (pinned staging, before any
    /// graph). The decoder's and the MTP layer's tables and temperatures have slots of their own.
    fn stage(&mut self, ids: &[u32], groups: &[(usize, usize, usize)], mtp: bool) -> Result<()> {
        let t = ids.len();
        if groups.is_empty() || groups.len() > MAX_LANES || groups.iter().map(|g| g.1).sum::<usize>() != t {
            return Err(format!("stage: {t} rows in lanes {groups:?}").into());
        }
        // the last stage's copies have read the staging buffers before this one writes them
        if !self.ev_stage.done() {
            self.stage_late += 1;
            self.ev_stage.synchronize()?;
        }
        for (d, &x) in self.h_ids.iter_mut().zip(ids) {
            *d = x as i32;
        }
        let slot = if mtp { 1 } else { 0 };
        let (mut row0, base) = (0usize, slot * MAX_LANES * 4);
        for (z, &(lane, n, pos0)) in groups.iter().enumerate() {
            if !mtp {
                for r in row0..row0 + n {
                    self.h_rlane[r] = lane as i32;
                }
            }
            let stride = if mtp { self.mtp_lane_rows } else { self.dec_lane_rows };
            self.h_lanes[base + 4 * z..base + 4 * z + 4].copy_from_slice(&[row0 as i32, n as i32, pos0 as i32, (lane * stride) as i32]);
            if row0 < HEAD_ROWS {
                let tt = self.lane_temp[lane];
                for r in row0..(row0 + n).min(HEAD_ROWS) {
                    self.h_temp[slot * HEAD_ROWS + r] = tt;
                }
            }
            row0 += n;
        }
        if mtp {
            self.mtp_nl = groups.len();
        } else {
            self.pass_nl = groups.len();
        }
        if self.fl.is_some() {
            self.flash_stage_meta(groups, mtp)?;
        }
        if self.ink.is_some() {
            self.ink_stage_meta(groups, mtp)?;
        }
        unsafe {
            tidelm_cuda::memcpy_async(np(&self.act.tok), self.h_ids.raw(), t * 4, tidelm_cuda::ffi::MEMCPY_HOST_TO_DEVICE, &self.st)?;
            tidelm_cuda::memcpy_async(at(&self.act.lanes, base), (self.h_lanes.raw() as *mut i32).add(base) as *const c_void,
                                      MAX_LANES * 16, tidelm_cuda::ffi::MEMCPY_HOST_TO_DEVICE, &self.st)?;
            tidelm_cuda::memcpy_async(at(&self.temp, slot * HEAD_ROWS), (self.h_temp.raw() as *mut f32).add(slot * HEAD_ROWS)
                                      as *const c_void, t.min(HEAD_ROWS) * 4, tidelm_cuda::ffi::MEMCPY_HOST_TO_DEVICE, &self.st)?;
            if !mtp {
                tidelm_cuda::memcpy_async(np(&self.act.rlane), self.h_rlane.raw(), t * 4, tidelm_cuda::ffi::MEMCPY_HOST_TO_DEVICE,
                                          &self.st)?;
            }
        }
        self.ev_stage.record(&self.st)?;
        Ok(())
    }

    /// The pass's positions from its staged lane table: each row's position, its cache rows in
    /// its lane's part (a split cache's own, or the lane's spare row), its bound and lane offset.
    fn positions(&self, t: usize, mtp: bool) -> Result<()> {
        let a = &self.act;
        if mtp {
            ck(unsafe { glm_positions(self.st.raw(), std::ptr::null(), t as i32, 0, 1, 0, np(&a.mpos), np(&a.mrows),
                                      np(&a.mbound), at(&a.lanes, MAX_LANES * 4), self.mtp_nl as i32, np(&a.mkoff)) },
               "mtp positions")
        } else {
            ck(unsafe { glm_positions(self.st.raw(), std::ptr::null(), t as i32, self.rank as i32,
                                      if self.opt.kv_split { self.world as i32 } else { 1 }, self.s_loc as i32, np(&a.pos),
                                      np(&a.rows), np(&a.bound), np(&a.lanes), self.pass_nl as i32, np(&a.koff)) }, "positions")
        }
    }

    /// The embedding rows of the staged ids (zeroed at position 0 for the MTP layer) -> bf16
    /// at `out`, summed over the pair's vocabulary halves.
    fn embed(&self, t: usize, mtp: bool, out: *mut c_void, prefill: bool) -> Result<()> {
        let a = &self.act;
        let h = self.cfg.hidden;
        if self.ink.is_some() {
            return self.embed_ink(t, out);
        }
        let crate::weights::Embed::Int8 { q: embed_q, s: embed_s } = &self.w.embed else { return self.embed_flash(t, mtp, out) };
        ck(unsafe { glm_embed(self.st.raw(), np(&a.tok), t as i32, np(embed_q), np(embed_s),
                              (self.rank * self.vl) as i32, self.vl as i32, h as i32,
                              if mtp { np(&a.mpos) } else { std::ptr::null_mut() }, np(&a.f32buf)) }, "embed")?;
        self.allreduce(np(&a.f32buf), t * h, out, prefill)
    }

    fn norm(&self, x: *mut c_void, add: bool, w: &DeviceBuffer<u16>, y: *mut c_void, t: usize) -> Result<()> {
        let h = self.cfg.hidden as i64;
        ck(unsafe { glm_rmsnorm(self.st.raw(), x, h, if add { np(&self.act.a) } else { std::ptr::null() }, h, np(w), y, h,
                                t as i32, h as i32, self.cfg.rms_eps) }, "norm")
    }

    /// Layer l's input norm (adding the previous MLP's output past layer 0), attention, the
    /// residual add and the post-attention norm.
    fn layer_pre(&self, l: usize, t: usize, prefill: bool) -> Result<()> {
        if self.cfg.hc.is_some() {
            return self.flash_layer_pre(l, t, prefill);
        }
        if self.ink.is_some() {
            return self.ink_layer_pre(l, t, prefill);
        }
        let lw = &self.w.layers[l];
        let a = &self.act;
        self.norm(np(&a.h), l > 0, &lw.ln_in, np(&a.xn), t)?;
        self.attention(l, t, prefill)?;
        self.norm(np(&a.h), true, &lw.ln_post, np(&a.xn), t)
    }

    /// The decoder layers over `t` rows (staged) at self.pos: the final norm into hn.
    fn layers(&self, t: usize, prefill: bool) -> Result<()> {
        self.positions(t, false)?;
        self.embed(t, false, np(&self.act.h), prefill)?;
        for l in 0..self.cfg.layers {
            self.layer_pre(l, t, prefill)?;
            self.mlp(l, t, prefill)?;
        }
        self.prefetch_join()?;
        self.final_norm(t)
    }

    /// A prefill chunk's decoder layers: layers(t, true), or with GLM_PF_LOAD each MoE layer's
    /// sub-chunks routed exactly, their missing experts read in (pfload.rs), then computed.
    fn layers_prefill(&mut self, t: usize) -> Result<()> {
        if self.pf.is_none() {
            return self.layers(t, true);
        }
        self.positions(t, false)?;
        self.embed(t, false, np(&self.act.h), true)?;
        for l in 0..self.cfg.layers {
            self.layer_pre(l, t, true)?;
            if matches!(self.w.layers[l].mlp, Mlp::Dense { .. }) {
                self.mlp(l, t, true)?;
                continue;
            }
            // mlp()'s MoE sub-chunks, a load point between each one's exact routing and the rest
            let sub = self.opt.moe_rows;
            let mut r0 = 0;
            while r0 < t {
                let n = sub.min(t - r0);
                self.moe_exact(l, r0, n)?;
                self.pf_load_point(l, n)?;
                self.moe_rest(l, r0, n, true)?;
                r0 += n;
            }
            self.pf_release()?;
        }
        self.prefetch_join()?;
        self.final_norm(t)
    }

    /// The exact top-k moe_exact left for its `n` rows (expert ids, weights) to the host, the
    /// stream waited for (a prefill load point).
    pub(crate) fn pf_routing(&self, n: usize, ids: &mut [i32], ws: &mut [f32]) -> Result<()> {
        let m = n * self.cfg.topk;
        self.act.eids.download_async(0, &mut ids[..m], &self.st)?;
        self.act.ew.download_async(0, &mut ws[..m], &self.st)?;
        self.st.synchronize()?;
        Ok(())
    }

    /// The decoder's last MLP output added and the final norm into hn (mHC: the streams' mean).
    fn final_norm(&self, t: usize) -> Result<()> {
        if self.cfg.hc.is_some() {
            return self.flash_final(t);
        }
        if self.ink.is_some() {
            return self.ink_final(t);
        }
        self.norm(np(&self.act.h), true, &self.w.norm, np(&self.act.hn), t)
    }

    /// A decode pass in pieces split where hot reads go: segment 0 runs through the first MoE
    /// layer's exact routing, segment i + 1 from MoE layer i's resident routing through the
    /// next one's exact routing, the last through the head's argmax (device only).
    fn decode_segment(&self, seg: usize, t: usize) -> Result<()> {
        let cfg = &self.cfg;
        let moe = &self.moe_layers;
        let start = if seg == 0 {
            self.positions(t, false)?;
            self.embed(t, false, np(&self.act.h), false)?;
            0
        } else {
            let l = moe[seg - 1];
            self.moe_rest(l, 0, t, false)?;
            l + 1
        };
        let end = if seg < moe.len() { moe[seg] } else { cfg.layers };
        for l in start..end {
            self.layer_pre(l, t, false)?;
            self.mlp(l, t, false)?;
        }
        if seg < moe.len() {
            self.layer_pre(end, t, false)?;
            self.moe_exact(end, 0, t)?;
            self.prefetch_join()?;
            if self.use_doorbell() {
                // Single-graph mapped coherent doorbell: keep shared_up overlapping with routed gate+up
                // and only ring host NVMe readers on the ~0.2% of layers with a miss >= must_thr.
                let pf = self.pf.as_ref().unwrap();
                let db = pf.doorbell.as_ref().unwrap();
                let thr = pf.must.unwrap();
                ck(unsafe {
                    glm_must_doorbell(self.st.raw(), self.hot_region(end), np(&self.lut), np(&self.allowed),
                                      np(&db.pending_dev), np(&self.arena.k2g), np(&self.arena.k2u),
                                      np(&self.arena.k2d), db.dev_ptr(), end as i32, t as i32,
                                      self.cfg.topk as i32, self.cfg.experts as i32, thr)
                }, "must doorbell")?;
                return Ok(());
            }
            let must = self.pf.as_ref().is_some_and(|p| p.must.is_some());
            if let Some(h) = self.hot.as_ref().filter(|h| h.asynch.is_none() || h.rescue.is_some() || must) {
                // a segment its own graph (synchronous or rescue hot reads): its side work ends inside it
                self.shared_join()?;
                unsafe {
                    tidelm_cuda::memcpy_async(h.host.raw(), self.hot_region(end), t * self.cfg.topk * 8,
                                              tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST, &self.st)?;
                }
            }
            return Ok(());
        }
        self.final_norm(t)?;
        self.head_dev(np(&self.act.hn), t, false)?;
        self.prefetch_join()?;
        self.hot_table_copy()
    }

    /// TIDELM_GLM_ACT_PLAN=N (debug): the decode pass after the N-th async plan.
    fn act_debug_now(&self) -> bool {
        let Some(a) = self.hot.as_ref().and_then(|h| h.asynch.as_ref()) else { return false };
        std::env::var("TIDELM_GLM_ACT_PLAN").ok().and_then(|v| v.parse::<usize>().ok()) == Some(a.plans)
    }

    /// After decode segment `seg` (MoE layer seg-1's experts, then through MoE layer seg's
    /// attention): each row's residual max |x| and rms, and the non-finite count.
    fn act_stats(&self, seg: usize, t: usize) -> Result<()> {
        self.st.synchronize()?;
        let h = self.cfg.hidden;
        let v = self.act.h.download()?;
        let mut line = format!("act rank {} seg {seg} (to layer {}):", self.rank,
                               self.moe_layers.get(seg).copied().unwrap_or(self.cfg.layers));
        for r in 0..t {
            let row = &v[r * h..(r + 1) * h];
            let (mut mx, mut ss, mut bad) = (0f32, 0f64, 0usize);
            for &b in row {
                let x = f32::from_bits((b as u32) << 16);
                if !x.is_finite() {
                    bad += 1;
                    continue;
                }
                mx = mx.max(x.abs());
                ss += (x as f64) * (x as f64);
            }
            line += &format!(" [max {mx:.1} rms {:.3}{}]", (ss / h as f64).sqrt(), if bad > 0 { format!(" nonfinite {bad}") } else { String::new() });
        }
        eprintln!("{line}");
        Ok(())
    }

    /// Async hot reads: every MoE layer's candidates to the host behind the head (inside a
    /// decode pass's graph), the table the next plan reads.
    fn hot_table_copy(&self) -> Result<()> {
        let Some(a) = self.hot.as_ref().and_then(|h| h.asynch.as_ref()) else { return Ok(()) };
        unsafe {
            tidelm_cuda::memcpy_async(a.table.raw(), np(&self.act.hot), a.table.len() * 4, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST,
                                      &self.st)?;
        }
        Ok(())
    }

    pub(crate) fn moe_layers(&self) -> &[usize] {
        &self.moe_layers
    }

    /// The head over `t` rows of `x` (bf16 [t][H]) and each row's argmax into out_tok (the
    /// candidates' sums at the decoder's or, `mtp`, the MTP pass's row temperatures).
    fn head_dev(&self, x: *const c_void, t: usize, mtp: bool) -> Result<()> {
        let a = &self.act;
        let st = self.st.raw();
        // an MTP pass's drafts over the listed vocabulary: the draft head's columns (sharded across TP ranks)
        let (head, vl, off) = match self.draft_head(mtp) {
            Some(d) => {
                let dvl = d.ids.len() / self.world;
                (&d.head, dvl, self.rank * dvl)
            }
            None => (&self.w.head, self.vl, self.rank * self.vl),
        };
        self.lin(head, x, self.cfg.hidden, t, np(&a.head), false)?;
        if self.ink.is_some() {
            // Inkling 2's logits: softcapped, the head's padding rows never
            self.ink_logits_fix(np(&a.head), vl, t)?;
        }
        ck(unsafe { glm_argmax(st, np(&a.head), vl as i64, t as i32, vl as i32, off as i32, np(&a.pairs)) }, "argmax")?;
        self.gather(np(&a.pairs), t * 8, at(&a.pairs, 2 * HEAD_ROWS * 2), false)?;
        ck(unsafe { glm_argmax_combine(st, at(&a.pairs, 2 * HEAD_ROWS * 2), self.world as i32, t as i32, np(&a.out_tok)) },
           "argmax combine")?;
        if self.sampled {
            let c = np(&self.cand);
            ck(unsafe { glm_row_lse(st, np(&a.head), vl as i64, t as i32, vl as i32,
                                    at(&self.temp, if mtp { HEAD_ROWS } else { 0 }), 1, c, CROW as i64) },
               "row lse")?;
            ck(unsafe { glm_topk(st, np(&a.head), vl as i64, std::ptr::null(), 1, 0, vl as i32, CAND as i32, t as i32,
                                 at(&self.cand, 2 + CAND), CROW as i64, at(&self.cand, 2), CROW as i64) }, "candidates")?;
            let nbytes = t * CROW * 4;
            self.gather(c, nbytes, np(&a.gs), false)?;
            unsafe {
                tidelm_cuda::memcpy_async(self.h_cand.raw(), np(&a.gs), self.world * nbytes, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST,
                                          &self.st)?;
            }
        }
        Ok(())
    }

    /// The draft head an MTP pass's logits go through, if this engine holds one and it is on.
    fn draft_head(&self, mtp: bool) -> Option<&crate::weights::DraftHead> {
        self.w.draft.as_ref().filter(|_| mtp && self.draft_on && self.draft_pass)
    }

    /// Whether this engine drafts over a listed vocabulary at all.
    pub fn has_draft_list(&self) -> bool {
        (self.w.draft.is_some() && self.draft_on) || self.ink.as_ref().is_some_and(|s| s.draft_on && s.draft_listed.is_some())
    }

    /// Whether the draft head can propose `id` (true without one).
    pub fn draft_lists(&self, id: u32) -> bool {
        if let Some(m) = self.ink.as_ref().and_then(|s| s.draft_listed.as_ref()) {
            return m.get(id as usize).copied().unwrap_or(false);
        }
        self.w.draft.as_ref().is_none_or(|d| d.listed.get(id as usize).copied().unwrap_or(false))
    }

    /// The MTP passes from here on: over the listed vocabulary (`listed`) or over every id.
    /// Mirrored to rank 1 when changed so both ranks stay in lockstep on the sharded draft head.
    pub fn set_draft_pass(&mut self, listed: bool) -> Result<()> {
        if self.draft_pass != listed {
            self.mirror(|m| {
                m.u32(OP_DRAFT_PASS).u32(listed as u32);
            })?;
            self.draft_pass = listed;
        }
        Ok(())
    }

    /// Row `row` of the last sampled pass: its candidates over the pair's vocabulary.
    pub fn candidates(&self, row: usize) -> RowCands {
        let t = self.cand_rows;
        let mut rc = RowCands::default();
        for w in 0..self.world {
            let base = (w * t + row) * CROW;
            let r = &self.h_cand[base..base + CROW];
            rc.lse.push((r[0], r[1]));
            for i in 0..CAND {
                let id = r[2 + CAND + i].to_bits() as i32;
                if id >= 0 {
                    rc.vals.push(r[2 + i]);
                    rc.ids.push(match self.w.draft.as_ref().filter(|_| self.cand_listed) {
                        Some(d) => {
                            let dvl = d.ids.len() / self.world;
                            d.ids.get(id as usize + w * dvl).copied().unwrap_or(id as u32)
                        }
                        None => (id as usize + w * self.vl) as u32,
                    });
                }
            }
            rc.min.push(r[2..2 + CAND].iter().cloned().fold(f32::INFINITY, f32::min));
        }
        rc
    }

    /// Sampling on or off for the passes that follow (every row's candidates, both ranks: they
    /// are a gather), the selected lane's rows' sums at this temperature.
    pub fn set_sampling(&mut self, temp: Option<f32>) -> Result<()> {
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_SAMPLING).u32(lane as u32).u32(temp.map(|t| t.to_bits()).unwrap_or(0)).u32(temp.is_some() as u32);
        })?;
        self.sampling_local(lane, temp);
        Ok(())
    }

    fn sampling_local(&mut self, lane: usize, temp: Option<f32>) {
        self.sampled = temp.is_some();
        if let Some(t) = temp {
            self.lane_temp[lane] = t;
        }
    }

    /// Row `row` of the last pass's logits over the whole vocabulary (the nucleus fallback).
    pub fn full_row(&mut self, row: usize) -> Result<Vec<f32>> {
        self.mirror(|m| {
            m.u32(OP_FULL_ROW).u32(row as u32);
        })?;
        self.full_row_local(row)
    }

    fn full_row_local(&mut self, row: usize) -> Result<Vec<f32>> {
        if let Some(d) = self.w.draft.as_ref().filter(|_| self.cand_listed) {
            // a draft pass's row: its listed columns (sharded across TP ranks), every other id at -inf
            let n = d.ids.len();
            let dvl = n / self.world;
            let mut cols = vec![0f32; n];
            if self.world > 1 {
                self.gather(at(&self.act.head, row * dvl), dvl * 4, np(&self.act.gs), false)?;
                self.act.gs.download_async(0, unsafe { std::slice::from_raw_parts_mut(cols.as_mut_ptr() as *mut u8, n * 4) },
                                           &self.st)?;
            } else {
                self.act.head.download_async(row * n, &mut cols, &self.st)?;
            }
            self.st.synchronize()?;
            let mut out = vec![f32::NEG_INFINITY; self.cfg.vocab];
            for (&i, &z) in d.ids.iter().zip(&cols) {
                out[i as usize] = z;
            }
            return Ok(out);
        }
        let vl = self.vl;
        self.gather(at(&self.act.head, row * vl), vl * 4, np(&self.act.gs), false)?;
        let mut out = vec![0f32; vl * self.world];
        self.act.gs.download_async(0, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) },
                                   &self.st)?;
        self.st.synchronize()?;
        Ok(out)
    }

    /// out_tok's first `t` rows to the host (synchronizes the stream).
    fn read_tokens(&mut self, t: usize) -> Result<Vec<u32>> {
        unsafe {
            tidelm_cuda::memcpy_async(self.h_tok.raw(), np(&self.act.out_tok), t * 4, tidelm_cuda::ffi::MEMCPY_DEVICE_TO_HOST,
                                      &self.st)?;
        }
        self.st.synchronize()?;
        self.cand_rows = t;
        self.cand_listed = false;
        Ok(self.h_tok[..t].iter().map(|&x| x as u32).collect())
    }

    /// The MTP layer over `t` staged rows (token i + 1 at position pos0 + i of its lane) and
    /// their previous hidden at `hp` (bf16 [t][H]) -> its post-norm hidden in mhn and, with
    /// `logits`, each row's argmax in out_tok (device only).
    fn mtp_dev(&self, t: usize, hp: *mut c_void, logits: bool) -> Result<()> {
        let l = self.cfg.mtp_layer();
        let (cfg, a) = (&self.cfg, &self.act);
        let st = self.st.raw();
        let h = cfg.hidden;
        let lw = &self.w.layers[l];
        let mx = lw.mtp.as_ref().ok_or("no MTP layer")?;
        // past 16 rows (the fill after a long copy) a prefill pass, as before HEAD_ROWS: the MTP
        // layer's cache is whole, so a prefill pass of it gathers nothing
        let prefill = t > MAX_ROWS;
        self.positions(t, true)?;
        // e = embed(next ids), zero at position 0; x = eh_proj(cat(enorm(e), hnorm(h_prev)))
        self.embed(t, true, np(&a.xn), prefill)?;
        ck(unsafe { glm_rmsnorm(st, np(&a.xn), h as i64, std::ptr::null(), 0, np(&mx.enorm), np(&a.ehin), (2 * h) as i64, t as i32,
                                h as i32, cfg.rms_eps) }, "enorm")?;
        ck(unsafe { glm_rmsnorm(st, hp, h as i64, std::ptr::null(), 0, np(&mx.hnorm), at(&a.ehin, h), (2 * h) as i64, t as i32,
                                h as i32, cfg.rms_eps) }, "hnorm")?;
        self.lin(&mx.eh, np(&a.ehin), 2 * h, t, np(&a.ehout), true)?;
        self.gather_cols(np(&a.ehout), t, mx.eh.n_total(), 2, np(&a.h), prefill)?;
        self.norm(np(&a.h), false, &lw.ln_in, np(&a.xn), t)?;
        self.attention(l, t, prefill)?;
        self.norm(np(&a.h), true, &lw.ln_post, np(&a.xn), t)?;
        self.mlp(l, t, prefill)?;
        self.norm(np(&a.h), true, &mx.sh_norm, np(&a.mhn), t)?;
        self.prefetch_join()?;
        if logits {
            self.head_dev(np(&a.mhn), t, true)?;
        }
        Ok(())
    }

    /// Where an MTP row group's previous hidden is: `lane`'s kept one, or rows of mhn / hn.
    fn hidden_ptr(&self, lane: usize, h: Hidden) -> *mut c_void {
        let hd = self.cfg.hidden;
        match h {
            Hidden::Last => at(&self.act.hlast, lane * hd),
            Hidden::Mtp(f) => at(&self.act.mhn, f * hd),
            Hidden::Target(f) => at(&self.act.hn, f * hd),
        }
    }

    /// The MTP layer over every group's rows in one pass (each its lane's cache rows): one
    /// group's hidden is read where it is, several are first gathered into hprev.
    fn mtp_core(&mut self, groups: &[MtpRows], logits: bool) -> Result<Option<Vec<u32>>> {
        let t: usize = groups.iter().map(|g| g.ids.len()).sum();
        // past MAX_ROWS the MTP layer's prefill pass: one lane's
        if groups.is_empty() || (groups.len() > 1 && t > MAX_ROWS) {
            return Err(format!("an MTP pass of {} lanes and {t} rows", groups.len()).into());
        }
        for g in groups {
            self.kv_ensure(g.lane, g.pos0 + g.ids.len())?;
        }
        let ids: Vec<u32> = groups.iter().flat_map(|g| g.ids.iter().copied()).collect();
        let tab: Vec<(usize, usize, usize)> = groups.iter().map(|g| (g.lane, g.ids.len(), g.pos0)).collect();
        self.mtp_pos = groups[0].pos0;
        self.stage(&ids, &tab, true)?;
        let (hp, code) = if groups.len() == 1 {
            (self.hidden_ptr(groups[0].lane, groups[0].hidden), hidden_code(groups[0].lane, groups[0].hidden))
        } else {
            let h = self.cfg.hidden;
            let mut r0 = 0;
            for g in groups {
                let n = g.ids.len();
                unsafe {
                    tidelm_cuda::memcpy_async(at(&self.act.hprev, r0 * h), self.hidden_ptr(g.lane, g.hidden), n * h * 2,
                                              tidelm_cuda::ffi::MEMCPY_DEVICE_TO_DEVICE, &self.st)?;
                }
                r0 += n;
            }
            (np(&self.act.hprev), u16::MAX)
        };
        if t <= MAX_ROWS && self.graphs {
            let key = GraphKey::Mtp { t, nl: groups.len(), logits, hidden: code, sampled: self.sampled,
                                      listed: logits && self.draft_head(true).is_some() };
            self.replay(key, |e| e.mtp_dev(t, hp, logits))?;
        } else {
            self.mtp_dev(t, hp, logits)?;
        }
        if !logits {
            return Ok(None);
        }
        let mut toks = self.read_tokens(t)?;
        if let Some(d) = self.draft_head(true) {
            // a row with no finite logit keeps argmax's "none" (0x7fffffff), as over the whole head
            for x in toks.iter_mut() {
                *x = d.ids.get(*x as usize).copied().unwrap_or(*x);
            }
            self.cand_listed = true;
        }
        Ok(Some(toks))
    }

    /// Replay the graph for `key`, capturing it on first use: that first call runs `work`
    /// eagerly (its results are the pass's), then records it for the next.
    fn replay(&mut self, key: GraphKey, work: impl Fn(&Engine) -> Result<()>) -> Result<()> {
        if let Some(g) = self.graphs_map.get(&key) {
            return g.launch(&self.st).map_err(Into::into);
        }
        work(self)?;
        // Wait for the eager pass to finish before beginning capture/instantiation: if the eager
        // pass rings the mapped must-rescue doorbell, cudaGraphInstantiate holding the driver lock
        // can deadlock against the host NVMe reader thread's cudaMemcpyAsync.
        self.st.synchronize()?;
        self.st.begin_capture()?;
        let recorded = work(self);
        let g = self.st.end_capture();
        recorded?;
        self.graphs_map.insert(key, g?);
        Ok(())
    }
}

/// A sampled row's candidates from both ranks: each rank's (max, sum exp((z - max) / T)), its
/// top CAND logits (ids global) and the smallest of them.
#[derive(Clone, Debug, Default)]
pub struct RowCands {
    pub lse: Vec<(f32, f32)>,
    pub vals: Vec<f32>,
    pub ids: Vec<u32>,
    pub min: Vec<f32>,
}

/// A captured pass: its rows and lanes (the lane table is read on the device, so one graph
/// serves any split of t rows into nl lanes), and an MTP pass's hidden source.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum GraphKey {
    /// decoder rows t, the whole pass (doorbell: mapped coherent must-rescue inside the single graph)
    Target { t: usize, nl: usize, sampled: bool, doorbell: bool },
    /// decoder rows t, one segment between hot-read points
    Segment { t: usize, nl: usize, seg: usize, sampled: bool },
    Mtp { t: usize, nl: usize, logits: bool, hidden: u16, sampled: bool, listed: bool },
}

/// An MTP pass's hidden source in its graph key (u16::MAX: gathered into hprev).
fn hidden_code(lane: usize, h: Hidden) -> u16 {
    match h {
        Hidden::Last => 0x8000 | lane as u16,
        Hidden::Mtp(f) => 0x4000 | f as u16,
        Hidden::Target(f) => f as u16,
    }
}

/// Decode attention's 16-head m tiles a block (glm_mla's mt): 1, so a row's 64 heads over 16 splits
/// are 64 blocks on the 48 SMs instead of 32. A head's scores, softmax and PV do not depend on the
/// heads beside it in the tile, and decode_split still counts 32-head blocks: the same splits, the
/// same partials, bit-identical.
const MLA_DECODE_MT: i32 = 2;

/// o_proj's bytes prefetched into L2 during a decode layer's attention core (of 31.5 MB a rank;
/// the L2 holds 24 MB). These budgets x1.5 with the weights evict-first: 1 / 4 / 8 rows +0.6 / +0.1 /
/// -0.5% (in-boot A/B, 2026-10-30)
const PF_O: usize = 12 << 20;
/// during the MoE's gather the routed experts' down rows (of ~19 MB at one row) and the shared
/// down's (of 3.9 MB); during its output's gather and the norms the next layer's q_a (of 7.9 MB) and
/// kv_a (of 2.5 MB)
const PF_DOWN: usize = 6 << 20;
const PF_SH_DOWN: usize = 2 << 20;
const PF_QA: usize = 3 << 20;
/// GLM-5.3-Flash: a KDA layer's o_proj (33.6 MB) during f_b, g_b and the conv (~25 us before the
/// chain takes the memory for its state), the shared expert's gate | up (16.8 MB) during the MLP's
/// mHC site
pub(crate) const PF_KDA_O: usize = 6 << 20;
pub(crate) const PF_SH_UP: usize = 3 << 20;
const PF_KVA: usize = 1 << 20;

/// A decode row's bytes in the split gather: its heads' absorbed queries (bf16 [hl][576]) then
/// its top-2048 index scores (fp32).
fn qrow_bytes(hl: usize) -> usize {
    hl * 576 * 2 + TOPK * 4
}
/// A decode row's partials for the other rank's heads: fp16 [hl][512] then fp32 lse [hl].
fn row2_bytes(hl: usize) -> usize {
    hl * 512 * 2 + hl * 4
}

/// Flash-decoding splits for `heads` heads over `k` picks at `t` rows: (splits, picks a split, a
/// multiple of 32). ~128 programs a launch, where sparse_attn.sparse_mla's ~32 left a verify
/// step's rows walking 32 tiles each one after another (132 us a layer, nsys); at most 16
/// splits, so the fp32 partials stay a few MB.
fn decode_split(k: usize, heads: usize, t: usize) -> (usize, usize) {
    let hb = heads.div_ceil(32);
    let want = 128usize.div_ceil(hb * t).next_power_of_two().clamp(1, 16);
    let chunk = k.div_ceil(want).div_ceil(32) * 32;
    (k.div_ceil(chunk), chunk)
}

impl Act {
    fn new(cfg: &GlmConfig, opt: &Options, hl: usize, vl: usize, s_loc: usize, slots: usize, lanes: usize) -> Result<Self> {
        let r = opt.chunk.max(HEAD_ROWS);
        let d = HEAD_ROWS;
        let h = cfg.hidden;
        let il = cfg.moe_inter / (cfg.heads / hl);
        let world = cfg.heads / hl;
        let mr = opt.moe_rows.min(r);
        let p = mr * cfg.topk;
        let pd = p.max(VERIFY_ROWS * cfg.topk);
        let nb = (unsafe { ds_route_blocks(p as i32, slots as i32, 64) }).max(1) as usize;
        let ms = opt.max_seq;
        let z = |n: usize| -> Result<DeviceBuffer<u16>> { Ok(DeviceBuffer::new(n.max(1))?) };
        // MLA's and the indexer's buffers (the split cache's gathers are sized by the context): one
        // element each on Inkling 2, which has neither
        let ml = if cfg.is_inkling() { 0 } else { 1 };
        let pair_bytes = pd * il * 2 + mr * il * 2;
        let gs_bytes = [
            2 * r * h * 2,                  // a gathered bf16 [rows][H] (dense layer intermediates, MLP outputs)
            2 * pair_bytes,                 // the MoE pair
            2 * d * qrow_bytes(hl),         // split decode queries
            2 * d * h * 4,                  // decode all-reduce
            2 * r * h * 2,
        ]
        .into_iter()
        .max()
        .unwrap();
        let max_k = (2 * h).max(cfg.inter).max(cfg.heads / world * 256);
        let max_kn = [cfg.inter * h / world, 2 * h * h / world, hl * 256 * h, h * cfg.heads / world * 256, cfg.q_lora * 4096]
            .into_iter()
            .max()
            .unwrap();
        let max_zn = (r * (hl * 256).max(4096).max(h)).max(8 * d * 2 * 6144);
        Ok(Act {
            tok: DeviceBuffer::zeroed(r)?,
            lanes: DeviceBuffer::zeroed(2 * MAX_LANES * 4)?,
            pos: DeviceBuffer::zeroed(r)?,
            rows: DeviceBuffer::zeroed(r)?,
            bound: DeviceBuffer::zeroed(r)?,
            koff: DeviceBuffer::zeroed(r)?,
            mpos: DeviceBuffer::zeroed(r)?,
            mrows: DeviceBuffer::zeroed(r)?,
            mbound: DeviceBuffer::zeroed(r)?,
            mkoff: DeviceBuffer::zeroed(r)?,
            rlane: DeviceBuffer::zeroed(r)?,
            h: z(r * h * cfg.hc.map(|c| c.mult).unwrap_or(1))?,
            xn: z(r * h)?,
            a: z(r * h)?,
            f32buf: DeviceBuffer::new(r * h)?,
            gs: DeviceBuffer::new(gs_bytes)?,
            qa: z(r * cfg.q_lora)?,
            qr: z(r * cfg.q_lora)?,
            ckv: z(r * 640)?,
            c: z(r * 512)?,
            kr: z(r * 64)?,
            qb: z(r * hl * 256)?,
            qf: z(ml * r * hl * 576)?,
            qsend: DeviceBuffer::zeroed(d * qrow_bytes(hl))?,
            qi: z(r * 4096)?,
            ki: z(r * 128)?,
            iw: DeviceBuffer::new(r * 32)?,
            scores: DeviceBuffer::new(SCORE_VALUES.max(ml * d * ms).max(ml * d * s_loc))?,
            idx: DeviceBuffer::new((ml * r * TOPK).max(1))?,
            olat: z(ml * r * hl * 512)?,
            o: z(r * hl * 256)?,
            pm: DeviceBuffer::new(d * cfg.heads * 16)?,
            pl: DeviceBuffer::new(d * cfg.heads * 16)?,
            pacc: DeviceBuffer::new((ml * d * cfg.heads * 16 * 512).max(1))?,
            own_o: DeviceBuffer::new(d * hl * 512)?,
            own_l: DeviceBuffer::new(d * hl)?,
            send2: DeviceBuffer::new(d * row2_bytes(hl))?,
            gcq: DeviceBuffer::new(ml * world * s_loc * 512 + 512)?,
            gcs: DeviceBuffer::new(ml * world * s_loc * 4 + 4)?,
            gcr: z(ml * world * s_loc * 64 + 64)?,
            giq: DeviceBuffer::new(ml * world * s_loc * 128 + 128)?,
            gis: DeviceBuffer::new(ml * world * s_loc + 1)?,
            kvb_bf: z(hl * 448 * 512)?,
            split_part: DeviceBuffer::new(8 * d * cfg.experts.max(4096))?,
            logits: DeviceBuffer::new(mr.max(d) * cfg.experts)?,
            eids: DeviceBuffer::new(mr.max(d) * cfg.topk)?,
            ew: DeviceBuffer::new(mr.max(d) * cfg.topk)?,
            pick: DeviceBuffer::new(mr.max(d) * cfg.topk)?,
            wts: DeviceBuffer::new(mr.max(d) * cfg.topk)?,
            hot: DeviceBuffer::new((cfg.dense.iter().filter(|&&x| !x).count() + 1) * MAX_ROWS * cfg.topk * 2)?,
            gu: z(r * 2 * (cfg.inter / world).max(il))?,
            pair: DeviceBuffer::new(pair_bytes)?,
            xdf: z(pd * il * world)?,
            hf: z(mr.max(d) * il * world)?,
            xh0: z(pd * h)?,
            xh1: z(pd * h)?,
            zup: DeviceBuffer::new(2 * pd * il)?,
            zd: DeviceBuffer::new(pd * h / world)?,
            local: DeviceBuffer::new(mr.max(d) * h / world)?,
            shout: DeviceBuffer::new(r * h / world)?,
            mout: z(r * h / world)?,
            dact: z(r * cfg.inter / world)?,
            dfull: z(r * cfg.inter)?,
            uids: DeviceBuffer::new(64)?,
            ucount: DeviceBuffer::new(1)?,
            members: DeviceBuffer::new((nb * 64).max(64 * 16))?,
            route_work: DeviceBuffer::new(3 * slots + 64)?,
            block_slot: DeviceBuffer::new(nb)?,
            block_pair: DeviceBuffer::new(nb * 64)?,
            block_route: DeviceBuffer::new(nb * 64)?,
            head: DeviceBuffer::new(HEAD_ROWS * vl)?,
            pairs: DeviceBuffer::new(2 * HEAD_ROWS * 2 * (1 + world))?,
            out_tok: DeviceBuffer::new(HEAD_ROWS)?,
            hn: z(r * h)?,
            mhn: z(r * h)?,
            hlast: z(lanes * h)?,
            hprev: z(HEAD_ROWS * h)?,
            ehin: z(r * 2 * h)?,
            ehout: z(r * h / world)?,
            x3s: Exl3Scratch::new(r, max_k, max_kn, max_zn)?,
            x3s2: Exl3Scratch::new(GEMV_ROWS, max_k, 8, 8 * 2 * MAX_ROWS * 6144)?,
            split_part2: DeviceBuffer::new(24 * d * 128)?,
        })
    }
}

/// An arena for `items` (layer, expert): a class for each width triple among them in sorted order,
/// slots handed out in item order within a class; with `transient` (the decoder's MoE layers and a
/// count), that many more slots as wide as any of those layers' records, the last class. Returns each
/// item's slot.
pub fn class_arena(pack: &Pack, items: &[(usize, usize)], transient: Option<(&[usize], usize)>, world: usize, hidden: usize,
                   inter: usize) -> Result<(Arena, Vec<usize>)> {
    let bits: Vec<crate::arena::Bits> = items.iter().map(|&(l, x)| pack.record(l, x).map(|r| r.bits)).collect::<Result<_>>()?;
    let mut counts: std::collections::BTreeMap<crate::arena::Bits, usize> = std::collections::BTreeMap::new();
    for b in &bits {
        *counts.entry(*b).or_default() += 1;
    }
    let mut classes: Vec<(crate::arena::Bits, usize)> = counts.into_iter().collect();
    if let Some((layers, count)) = transient {
        let mut w = [0usize; 3];
        for (&(l, _), r) in &pack.records {
            if layers.contains(&l) {
                for i in 0..3 {
                    w[i] = w[i].max(r.bits[i]);
                }
            }
        }
        classes.push((w, count));
    }
    let arena = Arena::new(&classes, pack.cb, world, hidden, inter)?;
    let mut next: Vec<usize> = arena.classes.iter().map(|c| c.first).collect();
    let slots = bits.iter().map(|b| {
        let c = classes.iter().position(|x| x.0 == *b).unwrap();
        next[c] += 1;
        next[c] - 1
    }).collect();
    Ok((arena, slots))
}

/// Load records (slot, layer, expert) into an arena on reader threads, each with its own
/// O_DIRECT buffer and stream.
pub fn load_slots(pack: &Pack, arena: &Arena, items: &[(usize, usize, usize)]) -> Result<()> {
    let threads = 12usize.min(items.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let arena_ptr = arena as *const Arena as usize;
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let run = || -> Result<()> {
                    let arena = unsafe { &*(arena_ptr as *const Arena) };
                    tidelm_cuda::set_device(0)?;
                    let st = Stream::new()?;
                    let mut buf = pack.buffer()?;
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= items.len() {
                            return Ok(());
                        }
                        let (slot, l, e) = items[i];
                        let r = pack.read(l, e, &mut buf)?;
                        if r.bits != arena.bits(slot) {
                            return Err(format!("expert ({l}, {e}) is {:?} bits, its slot {slot} {:?}", r.bits, arena.bits(slot)).into());
                        }
                        arena.load(slot, &buf[..r.nbytes], &st)?;
                        st.synchronize()?;
                    }
                };
                if let Err(e) = run() {
                    *err.lock().unwrap() = Some(e.to_string());
                }
            });
        }
    });
    match err.into_inner().unwrap() {
        Some(e) => Err(e.into()),
        None => Ok(()),
    }
}

// ------------------------------------------------------------------ the engine's calls
/// What a forward returns: each row's argmax (decode), or the last prompt row's.
impl Engine {
    pub(crate) fn mirror_msg(&mut self, msg: impl FnOnce(&mut tidelm_comm::Msg)) -> Result<()> {
        self.mirror(msg)
    }

    fn mirror(&mut self, msg: impl FnOnce(&mut tidelm_comm::Msg)) -> Result<()> {
        if self.rank == 0 {
            if let Some(p) = self.pair.as_mut() {
                let mut m = tidelm_comm::Msg::default();
                msg(&mut m);
                p.ctl.send(&m.0)?;
            }
        }
        Ok(())
    }

    /// Select the lane the single-sequence calls act on: its position and tokens become
    /// self.pos / self.tokens. Rank 0's choice, host only: each call carries its lane to rank 1.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        if lane >= self.seqs.len() {
            return Err(format!("lane {lane} of {}", self.seqs.len()).into());
        }
        if lane != self.lane {
            let next = std::mem::take(&mut self.seqs[lane]);
            self.seqs[self.lane] = Seq { pos: self.pos, tokens: std::mem::take(&mut self.tokens) };
            self.pos = next.pos;
            self.tokens = next.tokens;
            self.lane = lane;
        }
        Ok(())
    }

    /// The lanes the engine serves (GLM_LANES).
    pub fn lanes(&self) -> usize {
        self.seqs.len()
    }

    /// A lane's position and tokens (the selected lane's are self.pos / self.tokens).
    pub fn lane_pos(&self, lane: usize) -> usize {
        if lane == self.lane { self.pos } else { self.seqs[lane].pos }
    }

    pub fn lane_tokens(&self, lane: usize) -> &[u32] {
        if lane == self.lane { &self.tokens } else { &self.seqs[lane].tokens }
    }

    /// Map `lane`'s cache chunks for every position below `end` (both ranks run the same calls,
    /// so their pools stay alike).
    pub(crate) fn kv_ensure(&mut self, lane: usize, end: usize) -> Result<()> {
        if end > 0 {
            self.paged.ensure(lane, end - 1)?;
        }
        Ok(())
    }

    /// Whether `lane` can grow to `end` positions from the pool's free chunks (host only: the
    /// caller decides before the pass, which fails the pair if the pool cannot back it).
    pub fn kv_room(&self, lane: usize, end: usize) -> bool {
        end == 0 || self.paged.need(lane, end - 1) <= self.paged.free_chunks()
    }

    /// The chunks `lane` would map to reach `end` positions.
    pub fn kv_need(&self, lane: usize, end: usize) -> usize {
        if end == 0 { 0 } else { self.paged.need(lane, end - 1) }
    }

    /// The pool's free and total chunks, and the chunks a lane holds.
    pub fn kv_chunks(&self) -> (usize, usize) {
        (self.paged.free_chunks(), self.paged.total_chunks())
    }

    pub fn kv_held(&self, lane: usize) -> usize {
        self.paged.held(lane)
    }

    /// `lane`'s decoder rows' routing since boot: [picks, missed picks, routed weight, missed
    /// weight] (rank 0's counters; a miss is a pick that was not routable, DS's definition).
    pub fn lane_miss(&self, lane: usize) -> Result<[f64; 4]> {
        self.st.synchronize()?;
        let v = self.lane_miss.download()?;
        Ok([v[4 * lane], v[4 * lane + 1], v[4 * lane + 2], v[4 * lane + 3]])
    }

    /// `lane`'s routed weight per (layer, expert) since the last call, which restarts it (rank 0
    /// only: nothing is mirrored, rank 1's counts run on unread).
    pub fn take_lane_demand(&mut self, lane: usize) -> Result<Vec<f32>> {
        let n = self.cfg.n_layers() * self.cfg.experts;
        self.st.synchronize()?;
        let mut v = vec![0f32; n];
        self.lane_demand.download_async(lane * n, &mut v, &self.st)?;
        self.st.synchronize()?;
        ck(unsafe { tidelm_cuda::ffi::cudaMemsetAsync(at(&self.lane_demand, lane * n), 0, n * 4, self.st.raw()) },
           "lane demand reset")?;
        Ok(v)
    }

    /// Truncate `lane` to its first `n` positions and give the pool back the chunks past them (an
    /// idle lane's rows for another's growth, or a lane taking a prompt that keeps less of it).
    pub fn kv_shrink(&mut self, lane: usize, n: usize) -> Result<usize> {
        self.mirror(|m| {
            m.u32(OP_KV_SHRINK).u32(lane as u32).u32(n as u32);
        })?;
        self.kv_shrink_local(lane, n)
    }

    fn kv_shrink_local(&mut self, lane: usize, n: usize) -> Result<usize> {
        let sel = self.lane;
        self.select(lane)?;
        // through set_pos: GLM-5.3-Flash's KDA state must go back with the positions (truncating
        // only them left an emptied lane's next prompt starting from its old sequence's state)
        let cut = if n < self.pos { self.set_pos_local(n) } else { Ok(()) };
        self.select(sel)?;
        cut?;
        // chunks_for(n) covers the rows below n (PagedKv's floor keeps a row past it); 0 gives back all
        Ok(self.paged.shrink(lane, n)?)
    }

    /// Run `ids` at the selected lane's end: up to MAX_ROWS rows the decode path, more in prefill
    /// chunks, MAX_ROWS + 1 ..= HEAD_ROWS either (HEAD_ROWS above); up to HEAD_ROWS rows every
    /// row's argmax comes back, past it the last row's. With `mtp_fill`, the MTP layer's cache follows
    /// every row whose next token is in `ids` (the last row waits for the sampled token).
    pub fn forward(&mut self, ids: &[u32], mtp_fill: bool) -> Result<Vec<u32>> {
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_FORWARD).u32(lane as u32).u32(mtp_fill as u32).u32s(ids);
        })?;
        self.forward_local(ids, mtp_fill, None)
    }

    /// A part of a prompt (more than HEAD_ROWS rows) at the selected lane's end, `next` the
    /// prompt's token after it: the prefill chunks of `forward(prompt, mtp_fill)` that cover
    /// these rows, the part's last row's MTP fill from `next`, no head (a prompt prefilled in
    /// parts beside decoding lanes; its last part goes through `forward`).
    pub fn forward_part(&mut self, ids: &[u32], mtp_fill: bool, next: u32) -> Result<()> {
        if ids.len() <= HEAD_ROWS {
            return Err(format!("forward_part of {} rows", ids.len()).into());
        }
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_FORWARD_PART).u32(lane as u32).u32(mtp_fill as u32).u32(next).u32s(ids);
        })?;
        self.forward_local(ids, mtp_fill, Some(next))?;
        Ok(())
    }

    fn forward_local(&mut self, ids: &[u32], mtp_fill: bool, next: Option<u32>) -> Result<Vec<u32>> {
        let t = ids.len();
        if t == 0 {
            return Err("forward of no rows".into());
        }
        if self.pos + t > self.opt.max_seq {
            return Err(format!("context {} exceeds max_seq {}", self.pos + t, self.opt.max_seq).into());
        }
        let h = self.cfg.hidden;
        let mtp = mtp_fill && self.cfg.mtp;
        let lane = self.lane;
        self.kv_ensure(lane, self.pos + t)?;
        // async hot reads planned after the last decode pass become routable for this one, and a
        // background adaptation's newcomers once its pass has come
        self.hot_install()?;
        self.passes += 1;
        self.adapt_install(false)?;
        self.verify_residency()?;
        // a pass over image rows writes them into the stream eagerly: never a captured decode pass
        let images = self.has_image_spans(lane);
        // the lane's snapshot (want_snapshot): taken where this forward reaches its position
        let want = self.rec_snap_want(lane).filter(|&p| p >= self.pos && p <= self.pos + t);
        if want == Some(self.pos) {
            self.rec_take_snapshot(lane, self.pos, self.pos)?;
        }
        if next.is_none() && !images && (t <= MAX_ROWS || (t <= HEAD_ROWS && self.pos >= self.wide_from)) {
            let p0 = self.pos;
            let out = self.decode_pass(ids, &[(lane, t, p0)])?;
            self.tokens.extend_from_slice(ids);
            self.pos += t;
            if mtp && t > 1 {
                self.mtp_core(&[MtpRows { lane, ids: &ids[1..], hidden: Hidden::Target(0), pos0: p0 }], false)?;
            }
            // after the MTP fill: the snapshot holds the MTP layer's ring too, and one taken before the
            // fill kept that ring without this pass's rows - a restore then built the MTP layer's next
            // pool from rows 64 positions old (drafts only: the decoder's rings were whole)
            if let Some(p) = want.filter(|&p| p > p0) {
                // the pass saved its rows (t <= SAVE_ROWS): a replay to p, or the state at its end
                self.rec_take_snapshot(lane, self.pos, p)?;
            }
            return Ok(out);
        }
        let mut out = vec![];
        let mut c0 = 0;
        while c0 < t {
            let mut n = self.opt.chunk.min(t - c0);
            // a chunk's edge at the snapshot's position (more than HEAD_ROWS rows: the forward returns
            // the last row's argmax alone, so the split changes nothing it gives back; up to HEAD_ROWS
            // the one chunk saves its rows and the snapshot replays them)
            if let Some(p) = want.filter(|&p| t > HEAD_ROWS && p > self.pos && p < self.pos + n) {
                n = p - self.pos;
            }
            let part = &ids[c0..c0 + n];
            self.stage(part, &[(lane, n, self.pos)], false)?;
            self.layers_prefill(n)?;
            self.flash_commit(&[(lane, n, self.pos)]);
            self.last_rows = n;
            if next.is_some() {
                // a part: its rows' cache only
            } else if c0 + n == t && t <= HEAD_ROWS {
                self.head_dev(np(&self.act.hn), n, false)?;
                out = self.read_tokens(n)?;
            } else if c0 + n == t {
                self.head_dev(at(&self.act.hn, (n - 1) * h), 1, false)?;
                out = self.read_tokens(1)?;
            }
            let p0 = self.pos;
            self.tokens.extend_from_slice(part);
            self.pos += n;
            if mtp {
                let mut fill = ids[c0 + 1..(c0 + n + 1).min(t)].to_vec();
                if c0 + n == t {
                    fill.extend(next);
                }
                if !fill.is_empty() {
                    self.mtp_core(&[MtpRows { lane, ids: &fill, hidden: Hidden::Target(0), pos0: p0 }], false)?;
                }
            }
            // after the chunk's MTP fill (the decode path above: the MTP layer's ring)
            if let Some(p) = want.filter(|&p| p > p0 && p <= self.pos) {
                self.rec_take_snapshot(lane, self.pos, p)?;
            }
            c0 += n;
        }
        self.st.synchronize()?;
        if std::env::var("TIDELM_GLM_STAGE_LOG").as_deref() == Ok("1") {
            eprintln!("stage: rank {} forward of {t} rows from {}: {} staging(s) so far found the last one unread", self.rank,
                      self.pos - t, self.stage_late);
        }
        Ok(out)
    }

    /// One decode-path pass over `ids`, the groups' rows in order (each (lane, rows, first
    /// position)): every row's argmax, the next hot reads planned. Lanes are not advanced.
    fn decode_pass(&mut self, ids: &[u32], groups: &[(usize, usize, usize)]) -> Result<Vec<u32>> {
        let t = ids.len();
        let nl = groups.len();
        self.stage(ids, groups, false)?;
        let mut doorbell_armed = false;
        if t <= MAX_ROWS && self.graphs && self.act_debug_now() {
            // TIDELM_GLM_ACT_PLAN (debug): this pass's graph run as its segments, eagerly, with
            // the residual stream's statistics between them
            for seg in 0..=self.moe_layers.len() {
                self.decode_segment(seg, t)?;
                self.act_stats(seg, t)?;
            }
        } else if t <= MAX_ROWS && self.graphs {
            // segments with host points when hot reads are synchronous, or GLM_HOT_RESCUE reads
            // inline beside the async plan (unless covered by the single-graph mapped doorbell);
            // else the whole pass one graph (its table copy inside)
            let doorbell = self.use_doorbell();
            let must = self.pf.as_ref().is_some_and(|p| p.must.is_some());
            if !doorbell && self.hot.as_ref().is_some_and(|h| h.asynch.is_none() || h.rescue.is_some() || must) {
                self.hot_begin();
                let n = self.moe_layers.len();
                for seg in 0..=n {
                    self.replay(GraphKey::Segment { t, nl, seg, sampled: self.sampled }, |e| e.decode_segment(seg, t))?;
                    if seg < n {
                        self.hot_point(self.moe_layers[seg], t, seg, n)?;
                    }
                }
                self.hot_release()?;
            } else {
                if doorbell {
                    self.doorbell_arm()?;
                    doorbell_armed = true;
                }
                let nseg = self.moe_layers.len() + 1;
                let res = self.replay(GraphKey::Target { t, nl, sampled: self.sampled, doorbell },
                                      |e| (0..nseg).try_for_each(|seg| e.decode_segment(seg, t)));
                if let Err(err) = res {
                    if doorbell_armed {
                        let _ = self.st.synchronize();
                        let _ = self.doorbell_finish();
                    }
                    return Err(err);
                }
            }
        } else {
            self.layers(t, false)?;
            self.head_dev(np(&self.act.hn), t, false)?;
            self.hot_table_copy()?;
        }
        self.last_rows = t;
        self.flash_commit(groups);
        let out = self.read_tokens(t)?;
        if doorbell_armed {
            self.doorbell_finish()?;
        }
        if t <= MAX_ROWS {
            self.route_record(ids, groups); // the expert map's routes, from the table hot_plan reads
            self.hot_plan(ids, groups[0].2)?; // wider passes leave no candidates (moe_exact)
        }
        Ok(out)
    }

    /// One decode pass over several lanes' rows (`blocks`: each lane's ids at its end, distinct
    /// lanes, at most HEAD_ROWS rows in all): each block's rows' argmaxes, in order (candidates and
    /// hidden rows as the blocks lie in the pass). The lanes advance by their rows.
    pub fn forward_lanes(&mut self, blocks: &[(usize, &[u32])]) -> Result<Vec<Vec<u32>>> {
        self.mirror(|m| {
            m.u32(OP_FORWARD_LANES).u32(blocks.len() as u32);
            for (l, ids) in blocks {
                m.u32(*l as u32).u32s(ids);
            }
        })?;
        self.forward_lanes_local(blocks)
    }

    fn forward_lanes_local(&mut self, blocks: &[(usize, &[u32])]) -> Result<Vec<Vec<u32>>> {
        let t: usize = blocks.iter().map(|b| b.1.len()).sum();
        let mut seen = [false; MAX_LANES];
        for &(l, ids) in blocks {
            if l >= self.seqs.len() || seen[l] || ids.is_empty() {
                return Err(format!("forward_lanes: lane {l} (of {}) twice, out of range or empty", self.seqs.len()).into());
            }
            seen[l] = true;
        }
        if blocks.is_empty() || t > HEAD_ROWS {
            return Err(format!("forward_lanes: {} lanes, {t} rows", blocks.len()).into());
        }
        let mut groups = vec![];
        for &(l, ids) in blocks {
            let p = self.lane_pos(l);
            if p + ids.len() > self.opt.max_seq {
                return Err(format!("lane {l}: context {} exceeds max_seq {}", p + ids.len(), self.opt.max_seq).into());
            }
            self.kv_ensure(l, p + ids.len())?;
            groups.push((l, ids.len(), p));
        }
        self.hot_install()?;
        self.passes += 1;
        self.adapt_install(false)?;
        let ids: Vec<u32> = blocks.iter().flat_map(|b| b.1.iter().copied()).collect();
        let out = self.decode_pass(&ids, &groups)?;
        let sel = self.lane;
        let (mut res, mut r0) = (vec![], 0);
        for &(l, ids) in blocks {
            self.select(l)?;
            self.tokens.extend_from_slice(ids);
            self.pos += ids.len();
            res.push(out[r0..r0 + ids.len()].to_vec());
            r0 += ids.len();
        }
        self.select(sel)?;
        Ok(res)
    }

    /// The MTP layer over `ids` at the selected lane's positions pos0.. with the previous hidden
    /// from `h`: each row's argmax with `logits`, else only its cache rows.
    pub fn mtp(&mut self, ids: &[u32], h: Hidden, pos0: usize, logits: bool) -> Result<Option<Vec<u32>>> {
        let lane = self.lane;
        self.mtp_lanes(&[MtpRows { lane, ids, hidden: h, pos0 }], logits)
    }

    /// The MTP layer over several lanes' rows in one pass (`groups` in order, distinct lanes):
    /// every row's argmax with `logits` (candidates as the rows lie), else only their cache rows.
    pub fn mtp_lanes(&mut self, groups: &[MtpRows], logits: bool) -> Result<Option<Vec<u32>>> {
        self.mirror(|m| {
            m.u32(OP_MTP).u32(logits as u32).u32(groups.len() as u32);
            for g in groups {
                let (kind, from) = match g.hidden {
                    Hidden::Last => (0, 0),
                    Hidden::Mtp(f) => (1, f as u32),
                    Hidden::Target(f) => (2, f as u32),
                };
                m.u32(g.lane as u32).u32(kind).u32(from).u32(g.pos0 as u32).u32s(g.ids);
            }
        })?;
        self.mtp_core(groups, logits)
    }

    /// Keep row `row` of the last forward's post-norm hidden as the selected lane's next MTP input.
    pub fn keep_hidden(&mut self, row: usize) -> Result<()> {
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_KEEP_HIDDEN).u32(lane as u32).u32(row as u32);
        })?;
        self.keep_hidden_local(lane, row)
    }

    fn keep_hidden_local(&mut self, lane: usize, row: usize) -> Result<()> {
        let h = self.cfg.hidden;
        self.act.hlast.copy_from(lane * h, &self.act.hn, row * h, h, &self.st)?;
        Ok(())
    }

    /// `lane`'s caches and kept hidden scanned for non-finite values on both ranks, each its own
    /// copies (rank 1 logs its line): by layer, cache and position. Read only, the stream waited
    /// for: changes nothing either rank computes. For a pass that came back with no finite logit
    /// (Server::nan_scan), whose cause no log has shown.
    pub fn nan_scan(&mut self, lane: usize) -> Result<String> {
        self.mirror(|m| {
            m.u32(OP_NAN_SCAN).u32(lane as u32);
        })?;
        self.nan_scan_local(lane)
    }

    fn nan_scan_local(&self, lane: usize) -> Result<String> {
        // a cache's element: FP8 e4m3 (NaN S.1111.111, no infinity), BF16, or FP32 (its high half
        // a BF16's bits); every buffer is u16 elements
        #[derive(Clone, Copy)]
        enum Ty {
            Fp8,
            Bf16,
            F32,
        }
        fn bad(ty: Ty, row: &[u16]) -> bool {
            let nf = |x: u16| x & 0x7f80 == 0x7f80;
            match ty {
                Ty::Fp8 => row.iter().any(|&x| x & 0x7f == 0x7f || (x >> 8) & 0x7f == 0x7f),
                Ty::Bf16 => row.iter().copied().any(nf),
                Ty::F32 => row.iter().skip(1).step_by(2).copied().any(nf),
            }
        }
        // positions as ranges, a gap of one row's positions or less inside one
        fn ranges(ps: &[usize], step: usize) -> String {
            let mut out: Vec<(usize, usize)> = vec![];
            for &p in ps {
                match out.last_mut() {
                    Some(r) if p <= r.1 + step => r.1 = p,
                    _ => out.push((p, p)),
                }
            }
            let shown: Vec<String> = out.iter().take(6).map(|&(a, b)| if a == b { format!("{a}") } else { format!("{a}-{b}") }).collect();
            let more = if out.len() > 6 { format!(" and {} more ranges", out.len() - 6) } else { String::new() };
            format!("{}{more}", shown.join(", "))
        }
        const KEEP: usize = 4096; // positions listed a cache (the count is every one)
        const BLOCK: usize = 8192; // rows a download
        self.st.synchronize()?;
        let p = self.lane_pos(lane);
        let h = self.cfg.hidden;
        let mut hv = vec![0u16; h];
        self.act.hlast.download_async(lane * h, &mut hv, &self.st)?;
        self.st.synchronize()?;
        let hbad = hv.iter().filter(|&&x| x & 0x7f80 == 0x7f80).count();
        let mtp = self.cfg.mtp.then(|| self.cfg.mtp_layer());
        let (mut layers, mut found) = (0usize, vec![]);
        let mut buf: Vec<u16> = vec![];
        for (l, kv) in self.kv.iter().enumerate() {
            let Some(kv) = kv.as_ref() else { continue };
            layers += 1;
            // this rank's positions of the lane: every one, or a split layer's j * world + rank
            let (stride, off) = if kv.split { (self.world, self.rank) } else { (1, 0) };
            let npos = if p > off { (p - off).div_ceil(stride) } else { 0 };
            let mut caches: Vec<(&str, KvBuf, Ty)> = vec![("latent", kv.cq, Ty::Fp8), ("latent scale", kv.cs, Ty::F32)];
            caches.extend(kv.cr.map(|c| ("rope key", c, Ty::Bf16)));
            if let (Some(iq), Some(is)) = (kv.iq, kv.is) {
                caches.push(("index key", iq, Ty::Fp8));
                caches.push(("index scale", is, Ty::F32));
            }
            let mut parts = vec![];
            for ((name, b, ty), &(rb, ppr)) in caches.into_iter().zip(&kv.rows) {
                let (w, nrows) = (rb / 2, npos.div_ceil(ppr.max(1)));
                let base = lane * kv.lane_rows * w;
                let (mut n, mut at) = (0usize, vec![]);
                let mut r0 = 0;
                while r0 < nrows {
                    let r1 = (r0 + BLOCK).min(nrows);
                    buf.resize((r1 - r0) * w, 0);
                    b.download_async(base + r0 * w, &mut buf, &self.st)?;
                    self.st.synchronize()?;
                    for (j, row) in buf.chunks_exact(w).enumerate() {
                        if bad(ty, row) {
                            n += 1;
                            if at.len() < KEEP {
                                at.push((r0 + j) * ppr * stride + off);
                            }
                        }
                    }
                    r0 = r1;
                }
                if n > 0 {
                    parts.push(format!("{name} {n} of {nrows} rows at {}", ranges(&at, ppr * stride)));
                }
            }
            if !parts.is_empty() {
                let tag = if mtp == Some(l) { " (MTP)" } else { "" };
                found.push(format!("layer {l}{tag}: {}", parts.join(", ")));
            }
        }
        let hidden = if hbad > 0 { format!("{hbad} of {h} values non-finite") } else { "finite".to_string() };
        let caches = if found.is_empty() { format!("every one of {layers} layers' caches finite") }
                     else { format!("{} of {layers} layers non-finite: {}", found.len(), found.join("; ")) };
        Ok(format!("lane {lane} at {p}: kept hidden {hidden}; {caches}"))
    }

    /// What a prompt that shares `keep` positions with `lane`'s sequence can keep of it: `keep` for
    /// GLM-5.3's positional caches; for GLM-5.3-Flash where KDA's state can go back to - `keep` inside
    /// the lane's last saved pass, else its snapshot at or before `keep`, else 0 (serve's admission).
    pub fn reusable(&self, lane: usize, keep: usize) -> usize {
        if !self.rec() || self.rec_can_rewind(lane, self.lane_pos(lane), keep) {
            keep
        } else {
            self.rec_restore_point(lane, keep)
        }
    }

    /// Whether set_pos(n) can take the selected lane back to `n` positions: always for GLM-5.3's KV
    /// caches; GLM-5.3-Flash's KDA state only to 0, to where it is, or into its last saved pass.
    pub fn can_rewind(&self, n: usize) -> bool {
        !self.rec() || self.rec_can_rewind(self.lane, self.pos, n)
    }

    /// The furthest position at most `keep` the lane's sequence can go back to when `keep`
    /// itself is out of reach: its KDA snapshot's, else 0 (GLM-5.3: `keep`).
    pub fn restore_point(&self, lane: usize, keep: usize) -> usize {
        if !self.rec() { keep } else { self.rec_restore_point(lane, keep) }
    }

    /// GLM-5.3-Flash: the selected lane's next forward snapshots its KDA state at position `p`
    /// (a prompt's end: Engine docs in flash_fwd), committed by commit_snapshot. Both ranks: it
    /// splits the prefill at `p`.
    pub fn want_snapshot(&mut self, p: usize) -> Result<()> {
        if !self.rec() || p == 0 {
            return Ok(());
        }
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_SNAP_WANT).u32(lane as u32).u32(p as u32);
        })?;
        self.want_snapshot_local(lane, p);
        Ok(())
    }

    fn want_snapshot_local(&mut self, lane: usize, p: usize) {
        if let Some(fl) = self.fl.as_mut() {
            fl.snap_want[lane] = Some(p);
        }
        if let Some(s) = self.ink.as_mut() {
            s.snap_want[lane] = Some(p);
        }
    }

    /// Whether lanes carry recurrent state beside their positional caches (GLM-5.3-Flash's KDA
    /// state, Inkling 2's rings): a set_pos reaches only where that state can go back to.
    fn rec(&self) -> bool {
        self.fl.is_some() || self.ink.is_some()
    }

    fn rec_can_rewind(&self, lane: usize, pos: usize, n: usize) -> bool {
        if self.ink.is_some() { self.ink_can_rewind(lane, pos, n) } else { self.flash_can_rewind(lane, pos, n) }
    }

    fn rec_restore_point(&self, lane: usize, keep: usize) -> usize {
        if self.ink.is_some() { self.ink_restore_point(lane, keep) } else { self.flash_restore_point(lane, keep) }
    }

    fn rec_snap_want(&self, lane: usize) -> Option<usize> {
        match (&self.fl, &self.ink) {
            (Some(fl), _) => fl.snap_want[lane],
            (_, Some(s)) => s.snap_want[lane],
            _ => None,
        }
    }

    fn rec_take_snapshot(&mut self, lane: usize, pos: usize, p: usize) -> Result<()> {
        if self.ink.is_some() { self.ink_take_snapshot(lane, pos, p) } else { self.flash_take_snapshot(lane, pos, p) }
    }

    fn rec_commit_snapshot(&mut self, lane: usize) {
        self.flash_commit_snapshot(lane);
        self.ink_commit_snapshot(lane);
    }

    /// The lane decodes: the snapshot its prompt's prefill took is the one a later prompt restores.
    pub fn commit_snapshot(&mut self, lane: usize) -> Result<()> {
        if !self.rec() {
            return Ok(());
        }
        self.mirror(|m| {
            m.u32(OP_SNAP_COMMIT).u32(lane as u32);
        })?;
        self.rec_commit_snapshot(lane);
        Ok(())
    }

    /// Truncate the selected lane's sequence to `n` positions (rejected drafts; a new prompt's reuse).
    pub fn set_pos(&mut self, n: usize) -> Result<()> {
        let lane = self.lane;
        self.mirror(|m| {
            m.u32(OP_SET_POS).u32(lane as u32).u32(n as u32);
        })?;
        self.set_pos_local(n)
    }

    /// set_pos on this rank (rank 1 as rank 0 does: KDA's state goes back with the positions).
    fn set_pos_local(&mut self, n: usize) -> Result<()> {
        let lane = self.lane;
        if n > self.pos {
            return Err(format!("set_pos {n} past lane {lane}'s {}", self.pos).into());
        }
        if self.fl.is_some() {
            self.flash_set_pos(lane, self.pos, n)?;
        }
        if self.ink.is_some() {
            self.ink_set_pos(lane, self.pos, n)?;
        }
        if let Some(v) = self.vis.as_mut() {
            // images from n on are no longer the lane's (one cut through keeps its entry: a prompt's
            // reuse into it re-encodes it, encode_images)
            v.lanes[lane].seq.retain(|&(s, _, _)| s < n);
        }
        self.pos = n;
        self.tokens.truncate(n);
        Ok(())
    }

    /// Forget the demand and miss counters so far (after a warm-up) on both ranks.
    pub fn zero_demand(&mut self) -> Result<()> {
        self.mirror(|m| {
            m.u32(OP_ZERO_DEMAND);
        })?;
        self.demand.zero_async(&self.st)?;
        self.miss.zero_async(&self.st)?;
        Ok(())
    }

    /// Rank 0, benchmarks only: switch BENCH_KNOBS[name] on both ranks and drop the captured graphs, so
    /// two schedules alternate in one boot instead of across boots (+-3-5% apart on one binary).
    pub fn bench_knob(&mut self, name: &str, on: bool) -> Result<()> {
        let code = BENCH_KNOBS.iter().position(|&k| k == name)
            .ok_or_else(|| format!("bench knob {name}: one of {BENCH_KNOBS:?}"))? as u32;
        self.mirror(|m| {
            m.u32(OP_BENCH_KNOB).u32(code).u32(on as u32);
        })?;
        self.bench_knob_local(code, on)
    }

    /// Every exlr8 codebook this rank decodes with - the routed arenas, the dense matrices - at the
    /// format's rounding (`exact`) or the two-instruction one. A boot's choice (GLM_EXLR8_ROUND, in the
    /// guard) or the bench knob `round`; an EXL3 pack or matrix is not touched.
    pub fn set_exlr8_round(&mut self, exact: bool) {
        // each matrix keeps its hash (the release's experts are mul1 since 0.6, its dense matrices mcg)
        for a in std::iter::once(&mut self.arena).chain(self.mtp_arena.iter_mut()) {
            a.cb = tidelm_kernels::exl3::exlr8_round(a.cb, exact);
        }
        self.w.for_each_mat(&mut |m| {
            m.cb = tidelm_kernels::exl3::exlr8_round(m.cb, exact);
        });
        self.exlr8_exact = exact;
    }

    /// The boot's rounding (--exlr8-round), each rank from its own arguments: they are in the guard.
    pub fn set_exlr8_boot_round(&mut self, exact: bool) {
        self.set_exlr8_round(exact);
        self.exlr8_boot_exact = exact;
    }

    /// Rank 0: BENCH_KNOBS[name] back to what the boot set (on, unless its environment switch
    /// turned it off).
    pub fn bench_knob_reset(&mut self, name: &str) -> Result<()> {
        if name == "split" {
            // back to the pack's default on both ranks (the knob's code, then the Option cleared here
            // and by the next toggle there: a reset is the last thing a bench does with it)
            let on = is_exlr8(self.arena_of(self.moe_layers()[0]).cb);
            self.bench_knob(name, on)?;
            self.routed_split = None;
            return Ok(());
        }
        if name == "rescue" {
            return self.bench_knob(name, true); // a rescue A/B boots with it on
        }
        if name == "pfload" || name == "must" {
            return self.bench_knob(name, true); // as rescue: an A/B boots with it on
        }
        if name == "round" {
            let boot = self.exlr8_boot_exact;
            return self.bench_knob(name, boot);
        }
        if name == "hc_fused" {
            return self.bench_knob(name, std::env::var("TIDELM_FLASH_HC_FUSED").as_deref() != Ok("0"));
        }
        if name == "flash_both" {
            self.bench_knob("hc_fused", std::env::var("TIDELM_FLASH_HC_FUSED").as_deref() != Ok("0"))?;
            return self.bench_knob("flash_pf", std::env::var("TIDELM_FLASH_PF").as_deref() != Ok("0"));
        }
        if name == "draft_vocab" {
            return self.bench_knob(name, true);
        }
        if name == "flash_pf" {
            return self.bench_knob(name, std::env::var("TIDELM_FLASH_PF").as_deref() != Ok("0"));
        }
        if name == "osplit" || name == "qsplit" || name == "rot1" {
            return self.bench_knob(name, name == "osplit");     // the boot's: o_proj wide; q_b and one rotation not
        }
        let var = match name {
            "l2pf" => "TIDELM_L2_PREFETCH",
            "pdl" => "TIDELM_PDL",
            "mla_half" => "TIDELM_GLM_MLA_HALF",
            "index_side" => "TIDELM_GLM_INDEX_SIDE",
            "fat" => "TIDELM_GLM_FAT",
            "hot_plan" => "TIDELM_GLM_HOT_PLAN",
            _ => "TIDELM_GLM_EVICT_FIRST",
        };
        self.bench_knob(name, std::env::var(var).as_deref() != Ok("0"))
    }

    fn bench_knob_local(&mut self, code: u32, on: bool) -> Result<()> {
        self.st.synchronize()?;
        match code {
            0 => self.l2pf = on,
            1 => unsafe {
                glm_set_pdl(on as i32);
                exl3m_set_pdl(on as i32);
                tidelm_kernels::ds41::ds_set_pdl(on as i32);
                tidelm_kernels::flash::flash_set_pdl(on as i32);
                tidelm_comm::roce::set_pdl(on);
            },
            2 => unsafe {
                tidelm_kernels::exl3::exl3m_set_evict_first(on as i32);
            },
            3 => unsafe {
                tidelm_kernels::glm::glm_set_stream_loads(on as i32);
            },
            4 => unsafe {
                tidelm_kernels::ds41::ds_set_stream_weights(on as i32);
            },
            5 => unsafe {
                glm_set_mla_half(on as i32);
            },
            6 => self.index_side = on,
            7 => self.fat = on,
            8 => self.routed_split = Some(on),
            11 => self.rot1 = on,
            // on: the format's E4M3 rounding; off: the two-instruction one (exl3::CB_MCG_E4M3_FAST)
            12 => self.set_exlr8_round(on),
            // an exlr8 o_proj / q_b (CB_MCG_E4M3) at a wider split-K: measurement only
            9 => self.w.layers.iter_mut().filter_map(|l| if let crate::weights::Attn::Mla(m) = &mut l.attn { Some(m) } else { None })
                .filter(|m| is_exlr8(m.o.cb))
                .for_each(|m| m.o.split = if on { crate::weights::SPLIT_O_E4M3 } else { crate::weights::SPLIT_O }),
            10 => self.w.layers.iter_mut().filter_map(|l| if let crate::weights::Attn::Mla(m) = &mut l.attn { Some(m) } else { None })
                .filter(|m| is_exlr8(m.q_b.cb)).for_each(|m| m.q_b.split = if on { 4 } else { crate::weights::SPLIT_QB }),
            13 => self.hot_plan_on = on,
            // GLM_HOT_RESCUE at the boot's threshold, or off: the segment structure's cost in one boot
            14 => match self.hot.as_mut() {
                Some(h) if h.rescue_boot.is_some() => h.rescue = if on { h.rescue_boot } else { None },
                _ => return Err("bench knob rescue: boot with GLM_HOT_RESCUE (and GLM_HOT_ASYNC=1)".into()),
            },
            15 => self.hc_fused = on,
            16 => self.flash_pf = on,
            // the listed draft head on or off; a serving warm-up before the bench may have left the
            // passes on the whole head (its random prompts are mostly unlisted)
            18 => {
                self.draft_on = on;
                self.draft_pass = true;
            }
            // the two together (they share a KDA layer's idle windows: their gains do not add)
            17 => {
                self.hc_fused = on;
                self.flash_pf = on;
            }
            // Inkling 2's merged small kernels (TIDELM_INK_FUSE): the vectorized mix, a decode pass's
            // convolutions with their ring writes
            19 => {
                let s = self.ink.as_mut().ok_or("bench knob ink_fuse: an Inkling 2 engine's")?;
                s.fuse = on;
                unsafe { tidelm_kernels::inkling::ink_set_mix_v(on as i32) };
            }
            // GLM_PF_LOAD: off still measures (the coverage counters), it reads nothing
            20 => match self.pf.as_mut() {
                Some(p) => p.on = on,
                None => return Err("bench knob pfload: boot with GLM_PF_LOAD".into()),
            },
            // GLM_HOT_MUST between the boot's threshold and off
            21 => match self.pf.as_mut() {
                Some(p) if p.must_boot.is_some() => p.must = if on { p.must_boot } else { None },
                _ => return Err("bench knob must: boot with GLM_HOT_MUST".into()),
            },
            _ => return Err(format!("bench knob {code}").into()),
        }
        self.graphs_map.clear();
        Ok(())
    }

    /// Rank 0: release rank 1's follow loop.
    pub fn stop_follower(&mut self) -> Result<()> {
        self.mirror(|m| {
            m.u32(OP_EXIT);
        })
    }

    /// Rank 1: run rank 0's calls until it exits.
    pub fn follow(&mut self) -> Result<()> {
        loop {
            let msg = self.pair.as_mut().ok_or("follow needs a pair")?.ctl.recv()?;
            let mut r = tidelm_comm::Reader::new(&msg);
            match r.u32()? {
                OP_FORWARD => {
                    self.select(r.u32()? as usize)?;
                    let fill = r.u32()? != 0;
                    let ids = r.u32s()?;
                    self.forward_local(&ids, fill, None)?;
                }
                OP_FORWARD_PART => {
                    self.select(r.u32()? as usize)?;
                    let (fill, next) = (r.u32()? != 0, r.u32()?);
                    let ids = r.u32s()?;
                    self.forward_local(&ids, fill, Some(next))?;
                }
                OP_FORWARD_LANES => {
                    let n = r.u32()? as usize;
                    let mut blocks = vec![];
                    for _ in 0..n {
                        let l = r.u32()? as usize;
                        blocks.push((l, r.u32s()?));
                    }
                    let b: Vec<(usize, &[u32])> = blocks.iter().map(|(l, v)| (*l, v.as_slice())).collect();
                    self.forward_lanes_local(&b)?;
                }
                OP_MTP => {
                    let (logits, n) = (r.u32()? != 0, r.u32()? as usize);
                    let mut raw = vec![];
                    for _ in 0..n {
                        let (lane, kind, from, pos0) = (r.u32()? as usize, r.u32()?, r.u32()? as usize, r.u32()? as usize);
                        let h = match kind {
                            0 => Hidden::Last,
                            1 => Hidden::Mtp(from),
                            _ => Hidden::Target(from),
                        };
                        raw.push((lane, h, pos0, r.u32s()?));
                    }
                    let groups: Vec<MtpRows> = raw.iter().map(|(lane, h, pos0, ids)| MtpRows { lane: *lane, ids, hidden: *h, pos0: *pos0 })
                        .collect();
                    self.mtp_core(&groups, logits)?;
                }
                OP_KEEP_HIDDEN => {
                    let (lane, row) = (r.u32()? as usize, r.u32()? as usize);
                    self.keep_hidden_local(lane, row)?;
                }
                OP_NAN_SCAN => {
                    let lane = r.u32()? as usize;
                    let t0 = std::time::Instant::now();
                    let s = self.nan_scan_local(lane)?;
                    eprintln!("[nan-scan] rank 1 {s} ({:.2} s)", t0.elapsed().as_secs_f64());
                }
                OP_DRAFT_PASS => {
                    self.draft_pass = r.u32()? != 0;
                }
                OP_SET_POS => {
                    self.select(r.u32()? as usize)?;
                    let n = (r.u32()? as usize).min(self.pos);
                    self.set_pos_local(n)?;
                }
                OP_SNAP_WANT => {
                    let (lane, p) = (r.u32()? as usize, r.u32()? as usize);
                    self.want_snapshot_local(lane, p);
                }
                OP_SNAP_COMMIT => {
                    let lane = r.u32()? as usize;
                    self.rec_commit_snapshot(lane);
                }
                OP_KV_SHRINK => {
                    let (lane, n) = (r.u32()? as usize, r.u32()? as usize);
                    self.kv_shrink_local(lane, n)?;
                }
                OP_SAMPLING => {
                    let (lane, bits, on) = (r.u32()? as usize, r.u32()?, r.u32()? != 0);
                    self.sampling_local(lane, if on { Some(f32::from_bits(bits)) } else { None });
                }
                OP_FULL_ROW => {
                    let row = r.u32()? as usize;
                    self.full_row_local(row)?;
                }
                crate::adapt::OP_ADAPT => self.follow_adapt(&mut r)?,
                crate::adapt::OP_ADAPT_BG => self.follow_adapt_bg(&mut r)?,
                op @ (crate::prefix::OP_DISK_SAVE | crate::prefix::OP_DISK_LOAD) => self.follow_disk(op, &mut r)?,
                crate::flash_image::OP_INK_IMAGES => self.follow_ink_images(&mut r)?,
                inkling_fwd::OP_INK_DRAFT => self.follow_ink_draft(&mut r)?,
                crate::adapt::OP_BG => self.follow_bg(&mut r)?,
                OP_BENCH_KNOB => {
                    let (code, on) = (r.u32()?, r.u32()? != 0);
                    self.bench_knob_local(code, on)?;
                }
                OP_ZERO_DEMAND => {
                    self.demand.zero_async(&self.st)?;
                    self.miss.zero_async(&self.st)?;
                }
                OP_EXIT => return Ok(()),
                op => return Err(format!("rank 1: unknown op {op}").into()),
            }
        }
    }
}
