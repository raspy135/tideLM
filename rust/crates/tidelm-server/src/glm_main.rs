//! tidelm-server for a GLM-5.3 checkpoint (crates/tidelm-glm): the same HTTP front, the GLM
//! engine behind it, --lanes requests at a time (serve.rs's scheduler; 1: server/muse_app.py's
//! queue). main() comes here when
//! --model-dir's config.json has model_type glm_moe_dsa.
//!
//!   tidelm-server --model-dir DIR --pack PACK_r{rank}of2.bin --db HISTORY [--world 2 --rank R
//!                 --addr H:P] [--slots 12500] [--max-seq 262144] [--chunk 4096] [--graphs]
//!                 [--hot 1] [--hot-async 0] [--hot-keep 32] [--hot-rescue 0.4] [--depth 7] [--cal 0.36 | --dyn 0.9] [--lookup 8] [--copy 1]
//!                 [--adapt 1] [--adapt-every 200] [--adapt-prefill 512] [--adapt-decode 256]
//!                 [--bg-every 2] [--loop-break 12] [--two-pass 512] [--two-pass-miss 0.15] [--preload 512]
//!                 [--lanes 1] [--lane-chunk 1024] [--pf-load 4] [--pf-load-slots 32] [--hot-must 0.3]
//!                 [--state-db FILE] [--host 0.0.0.0] [--port 8000] [--served-model-name glm-5.3]
//!
//! The routing history: --db is read at boot (the Python engine's torch.save .pt or this
//! engine's .npz); adaptation writes its own .npz at --state-db (default ~/tidelm-rust-state/
//! glm-stats-rust.npz), never the Python server's file.

use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use tidelm_glm::forward::{Engine, Options, Pair, ROCE_BYTES};
use tidelm_glm::serve::{ServeOptions, Server};
use tidelm_text::Text;

use crate::{anthropic, arg, http, Cmd, Ctx, Family};

pub fn is_glm(model_dir: &std::path::Path) -> bool {
    std::fs::read(model_dir.join("config.json")).ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|c| matches!(c["model_type"].as_str(), Some("glm_moe_dsa") | Some("glm5_next") | Some("inkling2")))
}

pub fn main(args: &[String], model_dir: PathBuf) -> tidelm_engine::Result<()> {
    const VALUED: [&str; 60] = ["--hot-must", "--pf-load", "--pf-load-slots", "--exlr8-round", "--kv-tokens", "--bench-nll-ab", "--bench-nll-adapt", "--hot-predict", "--hot-victim", "--hot-rescue", "--bench-prefill-ab", "--bench-ab", "--bench-ab-rounds", "--bench-nll-skip", "--bench-nll-rows", "--bench-nll-max", "--lanes", "--lane-chunk", "--bench-nll-out", "--bench-nll", "--bench-widths", "--copy", "--hot-async", "--bench-width", "--bench-ctx", "--model-dir", "--pack", "--db", "--state-db", "--world", "--rank", "--addr", "--slots",
                                "--max-seq", "--chunk", "--hot", "--hot-keep", "--depth", "--cal", "--dyn", "--lookup",
                                "--adapt", "--adapt-every", "--adapt-prefill", "--adapt-decode", "--bg-every", "--loop-break",
                                "--two-pass", "--two-pass-miss", "--host", "--port", "--served-model-name", "--moe-rows",
                                "--kv-split", "--reduce", "--warmup", "--prefix-disk", "--prefix-disk-gb",
                                "--prefix-min", "--preload"];
    const FLAGS: [&str; 1] = ["--graphs"];
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUED.contains(&a) {
            i += 2;
        } else if FLAGS.contains(&a) {
            i += 1;
        } else {
            return Err(format!("tidelm-server (GLM): unknown argument {a}").into());
        }
    }
    let num = |name: &str, d: f64| -> tidelm_engine::Result<f64> {
        Ok(arg(args, name).map(|v| v.parse::<f64>()).transpose().map_err(|e| format!("{name}: {e}"))?.unwrap_or(d))
    };
    let t0 = Instant::now();
    let world = num("--world", 1.0)? as usize;
    let rank = num("--rank", 0.0)? as usize;
    let pack = arg(args, "--pack").ok_or("--pack PACK_r{rank}of2.bin")?.replace("{rank}", &rank.to_string());
    // --exlr8-round fast|exact (GLM_EXLR8_ROUND; an exlr8 pack or matrix only): its codebook's E4M3
    // rounding in two instructions (default: 1,078 of 65,536 states decode to a neighbouring value; a
    // pass 1.7-2.0% shorter, held-out NLL -0.0002 +- 0.0042) or the format's own. In the boot guard.
    let exlr8_exact = match arg(args, "--exlr8-round").as_deref() {
        None | Some("fast") => false,
        Some("exact") => true,
        Some(v) => return Err(format!("--exlr8-round {v}: fast or exact").into()),
    };
    let cfg = tidelm_glm::config::GlmConfig::load(&model_dir)?;
    // --pf-load TH (GLM_PF_LOAD): a prefill chunk's missing experts whose summed share over a MoE
    // sub-chunk's rows reaches TH tokens' worth read in before the layer's MoE (tidelm_glm::pfload), into
    // --pf-load-slots scratch slots (GLM_PF_LOAD_SLOTS, 32) taken out of the --slots budget; 0 off. In
    // the guard. On at 4 for every family. Measured on GLM-5.3 (bit280, 2026-11-23: ten far-domain
    // 3,584-token prompts, the 512 tokens after each scored, NLL 1.6562 -> 1.5876, paired -0.069 [-0.102,
    // -0.038], the prompts' routing weight on substitutes ~30% -> ~5%, prefill ~10% slower). On Inkling 2
    // the same protocol bought nothing (11,833 residents, 89% of the prompts' missed weight read in: NLL
    // 1.6564 -> 1.6596, paired +0.003 [-0.019, +0.026] - Japanese science and history -0.09 / -0.10,
    // Chinese physics, chemistry and biology +0.09 / +0.10 / +0.09, all five outside 0 - for 21% more
    // prefill); it is on there by the author's choice, to judge sudden changes of topic in use.
    // GLM-5.3-Flash at TP=1 gained as GLM-5.3 did (7,250 residents, 81% of the prompts' missed weight
    // read in: NLL 1.8129 -> 1.7374, paired -0.076 [-0.102, -0.049], no text worse outside its interval,
    // for 23% more prefill); at TP=2 every expert is resident and they are off (below).
    let mut pf_load = num("--pf-load", 4.0)? as f32;
    let mut pf_slots = if pf_load > 0.0 { num("--pf-load-slots", 32.0)? as usize } else { 0 };
    if pf_load > 0.0 && pf_slots == 0 {
        return Err("--pf-load-slots 0: prefill loads need scratch slots (--pf-load 0 turns them off)".into());
    }
    // nothing to load where --slots holds every decoder expert (GLM-5.3-Flash at TP=2): off, so the
    // scratch takes no residents. From the records' widths, the same on both ranks.
    if pf_slots > 0 {
        let p = tidelm_glm::arena::Pack::open(std::path::Path::new(&pack), cfg.hidden, cfg.moe_inter)?;
        let size = |bits| tidelm_glm::arena::record_sizes(bits, world, cfg.hidden, cfg.moe_inter).iter().sum::<usize>();
        let all: usize = p.records.iter().filter(|((l, _), _)| *l < cfg.layers && !cfg.dense[*l]).map(|(_, r)| size(r.bits)).sum();
        if num("--slots", 12500.0)? as usize * size([3; 3]) >= all {
            eprintln!("[glm] prefill loads off: --slots holds every expert");
            (pf_load, pf_slots) = (0.0, 0);
        }
    }
    let opt = Options {
        max_seq: num("--max-seq", 262144.0)? as usize,
        chunk: num("--chunk", 4096.0)? as usize,
        slots: num("--slots", 12500.0)? as usize,
        kv_split: world > 1 && arg(args, "--kv-split").as_deref() != Some("0"),
        kv_tokens: num("--kv-tokens", 0.0)? as usize,
        prefill_reduce_bf16: arg(args, "--reduce").as_deref() != Some("fp32"),
        moe_rows: num("--moe-rows", 2048.0)? as usize,
        pf_slots: pf_slots,
        pack: PathBuf::from(&pack),
        lanes: num("--lanes", 1.0)? as usize,
        guard_extra: format!("graphs {} hot {} async {} predict {} victim {} rescue {} oracle {} prefix {} gb {} preload {} exlr8-round {} pf-load {pf_load} must {} draft-vocab {}:{} db {}",
                             args.iter().any(|a| a == "--graphs"),
                             arg(args, "--hot").unwrap_or_else(|| "1".into()), arg(args, "--hot-async").unwrap_or_default(),
                             arg(args, "--hot-predict").unwrap_or_default(), arg(args, "--hot-victim").unwrap_or_default(),
                             arg(args, "--hot-rescue").unwrap_or_default(),
                             tidelm_glm::adapt::HotOracle::guard(rank)?, arg(args, "--prefix-disk").is_some(), arg(args, "--prefix-disk-gb").unwrap_or_default(),
                             arg(args, "--preload").unwrap_or_default(), if exlr8_exact { "exact" } else { "fast" },
                             arg(args, "--hot-must").unwrap_or_else(|| "0.3".into()),
                             std::env::var("GLM_DRAFT_VOCAB").unwrap_or_default(),
                             std::env::var("GLM_DRAFT_VOCAB_ROWS").unwrap_or_default(),
                             std::env::var("TIDELM_GLM_DOORBELL").unwrap_or_else(|_| "1".into())),
    };
    tidelm_cuda::set_device(0)?;
    let e = cfg.experts;
    let mut pair = None;
    if world == 2 {
        let p = tidelm_glm::arena::Pack::open(&opt.pack, cfg.hidden, cfg.moe_inter)?;
        let boot = opt.boot_config(&model_dir, &p)?;
        let addr = arg(args, "--addr").unwrap_or_else(|| "10.0.0.1:29711".into());
        let (comm, mut ctl) = tidelm_comm::join(rank, &addr, &boot, std::time::Duration::from_secs(1800))?;
        let hcas: Option<Vec<String>> = std::env::var("NCCL_IB_HCA").ok().map(|v| v.split(',').map(|s| s.to_string()).collect());
        let roce = tidelm_comm::roce::Roce::setup(rank, &mut ctl, ROCE_BYTES, hcas.as_deref())?;
        pair = Some(Pair { comm, ctl, roce });
    } else if world != 1 {
        return Err("--world 1 or 2".into());
    }
    // the boot residents: rank 0 places them from the history (tp._db_resident), rank 1 takes them
    let swap: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
    let state_db = arg(args, "--state-db").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("tidelm-rust-state/glm-stats-rust.npz")
    });
    let mut mass = None;
    let residents: Vec<(usize, usize)> = if rank == 0 {
        let db = if state_db.exists() { state_db.clone() } else { PathBuf::from(arg(args, "--db").ok_or("--db HISTORY")?) };
        let m = tidelm_glm::residency::read_mass(&db, cfg.n_layers(), e)?;
        eprintln!("boot: routing history {} ", db.display());
        // the expert memory is --slots 3-bit experts' worth: a pack of narrower experts holds more
        let pack = tidelm_glm::arena::Pack::open(&opt.pack, cfg.hidden, cfg.moe_inter)?;
        let unit: usize = tidelm_glm::arena::record_sizes([3; 3], world, cfg.hidden, cfg.moe_inter).iter().sum();
        let cost = |l: usize, x: usize| pack.records.get(&(l, x)).map(|r| r.nbytes).unwrap_or(usize::MAX);
        // GLM_PF_LOAD's scratch slots come out of it: each as wide as the widest expert of the MoE layers
        let mut wide = [0usize; 3];
        for (&(l, _), r) in &pack.records {
            if swap.contains(&l) {
                for i in 0..3 {
                    wide[i] = wide[i].max(r.bits[i]);
                }
            }
        }
        let scratch = opt.pf_slots * tidelm_glm::arena::record_sizes(wide, world, cfg.hidden, cfg.moe_inter).iter().sum::<usize>();
        let budget = (opt.slots * unit).checked_sub(scratch).ok_or("--pf-load-slots: the scratch is over the --slots budget")?;
        let r = tidelm_glm::residency::placement_bytes(&m, e, &swap, budget, 2 * cfg.topk, &cost);
        if let Some(p) = pair.as_mut() {
            let mut msg = tidelm_comm::Msg::default();
            msg.u32s(&r.iter().map(|&(l, x)| (l * e + x) as u32).collect::<Vec<_>>());
            p.ctl.send(&msg.0)?;
        }
        mass = Some(m);
        r
    } else {
        let msg = pair.as_mut().ok_or("rank 1 needs the pair")?.ctl.recv()?;
        tidelm_comm::Reader::new(&msg).u32s()?.into_iter().map(|v| (v as usize / e, v as usize % e)).collect()
    };
    let log = move |s: &str| {
        if rank == 0 {
            eprintln!("{s}");
        }
    };
    let mut eng = Engine::load(&model_dir, opt, rank, world, pair, &residents, &log)?;
    eng.set_exlr8_boot_round(exlr8_exact);
    eng.graphs = arg(args, "--graphs").is_some() || args.iter().any(|a| a == "--graphs");
    // async hot reads (GLM_HOT_ASYNC) go into the background period's victims, and have none
    // without it (tp.py's rule)
    let hot_async = num("--hot-async", 0.0)? > 0.0;
    if hot_async && (num("--hot", 1.0)? == 0.0 || num("--bg-every", 2.0)? == 0.0 || num("--hot-keep", 32.0)? == 0.0
                     || num("--adapt", 1.0)? == 0.0) {
        return Err("--hot-async 1 needs --hot 1, --adapt 1 and the background period's victims (--bg-every, --hot-keep)".into());
    }
    if num("--hot", 1.0)? > 0.0 {
        eng.enable_hot(hot_async, &arg(args, "--hot-predict").unwrap_or_default(),
                       &arg(args, "--hot-rescue").unwrap_or_default())?;
        // --hot-victim slow (GLM_HOT_VICTIM): kept hot reads' cold victims ranked by slowly
        // decayed demand first (adapt.rs BG_SLOW), else by the long-run score
        eng.res.victim_slow = match arg(args, "--hot-victim").as_deref() {
            None | Some("") | Some("score") => false,
            Some("slow") => true,
            Some(v) => return Err(format!("--hot-victim {v}: score or slow").into()),
        };
    }
    if pf_load > 0.0 {
        eng.enable_pf_load(pf_load, pf_slots)?;
        log(&format!("[glm] prefill loads on: a missing expert with {pf_load} tokens' worth of a prefill sub-chunk's routing read \
                      in before its layer's MoE, {pf_slots} scratch slots"));
    }
    // --hot-must TH (GLM_HOT_MUST): must-rescue, every missed decode pick with at least TH of its row's
    // routed weight read before its layer's MoE, no budget (tidelm_glm::pfload must_point), into the
    // prefill loads' scratch slots, kept over a victim after; 0 off. It rides on async hot reads and
    // needs the scratch slots: without either it is off (an explicit --hot-must without async hot reads
    // is refused). 0.3 by default, GLM_HOT_RESCUE's threshold, whose two reads a pass it then lifts.
    // bit280, 2026-11-24, serving settings (adaptation, async hot reads, rescue 0.3, prefill loads) but
    // one lane, one boot an arm from the same history (boots are deterministic: a repeat of the off arm
    // gave the same dump byte for byte). Six texts switching topic mid-answer (English code / an ML
    // report -> Japanese, Chinese, English law; history -> code; Japanese -> English), scored 64 tokens
    // before the switch to 1,087 after; error = top-1 disagreement with the text, against off:
    //   TH    8-32 after        0-64 after          64-256    before   steady texts   reads a pass
    //   0.3   -8.3 pts, NLL -0.16 [-0.31, -0.04]   -4.4 [-7.3, -1.3]   -1.6     +0.3     -0.003         2.0 / 1.3
    //   0.4   -3.5               -2.9 [-5.5, -0.3]   -1.1     +1.6     -0.001         0.43 / 0.31
    //   0.5   -2.1               -0.5                -0.8     +1.3     +0.004         0.12 / 0.08
    //   0.6   -1.4               -0.5                 0.0     +1.9     -0.001         0.03 / 0.03
    // Off, the error went 27% before the switch -> 77% (0-8) -> 71% (8-16) -> 44% (16-32) -> 33% (32-64)
    // -> 27% by 64; no setting moves the first 8 tokens (the new text itself is unpredictable). Steady
    // texts: the ten far-domain prompts' 512 tokens, NLL within +-0.004 at every TH. Bench time 187 s
    // against 187 off (steady), 224 against 221 (switches); decode tok/s not measured with bench.py.
    // Switching topic inside the prompt (answer in the new text) showed no spike to cut (23% error,
    // every arm): prefill loads and the post-prefill adaptation already cover it.
    let must_arg = arg(args, "--hot-must");
    let must: f32 = must_arg.as_deref().unwrap_or("0.3").trim().parse().map_err(|e| format!("--hot-must: {e}"))?;
    if must > 0.0 {
        let asynch = eng.hot.as_ref().is_some_and(|h| h.asynch.is_some());
        if eng.pf.is_none() {
            log("[glm] must rescue off: no prefill-load scratch slots to read into");
        } else if !asynch && must_arg.is_none() {
            log("[glm] must rescue off: it rides on async hot reads");
        } else {
            eng.enable_must(must)?;
            log(&format!("[glm] must rescue on: every missed decode pick with share >= {must} read before its layer's MoE"));
        }
    }
    // GLM-5.3-Flash's image input (GLM_VISION=1): the tower and a request's features on demand
    if eng.cfg.is_flash() && std::env::var("GLM_VISION").as_deref() == Ok("1") {
        let max: usize = std::env::var("GLM_VISION_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(8000);
        eng.enable_vision(&model_dir, max)?;
        log(&format!("[vision] image input on: up to {max} tokens an image, the tower loaded on demand into lent expert slots"));
    }
    // Inkling 2's drafter (--depth > 0; GLM_INK_DRAFT=0 keeps decoding plain): on the pair's last rank
    if eng.cfg.is_inkling() && num("--depth", 7.0)? > 0.0 && std::env::var("GLM_INK_DRAFT").as_deref() != Ok("0") {
        let bytes = eng.enable_drafter(&model_dir, tidelm_glm::inkling::dense_fp8()?)?;
        if rank + 1 == world {
            eprintln!("[draft] DSpark drafter on rank {rank}: {:.2} GB (7 drafts a round, a block pass each)", bytes as f64 / 1e9);
        }
    }
    // Inkling 2's (GLM_VISION=1): its tower resident on the pair's last rank, the features gathered
    // to the others (both ranks: rank 1 holds the tower or the spans)
    if eng.cfg.is_inkling() && std::env::var("GLM_VISION").as_deref() == Ok("1") {
        let max: usize = std::env::var("GLM_VISION_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        eng.enable_vision(&model_dir, max)?;
        if rank + 1 == world {
            eprintln!("[vision] image input on: up to {max} tokens an image (40 x 40 px each), the tower resident on rank {rank} ({:.2} GB)",
                      tidelm_glm::inkling_vision::bytes_for(max) as f64 / 1e9);
        }
    }
    if rank == 0 {
        if let Some(p) = state_db.parent() {
            std::fs::create_dir_all(p)?;
        }
        eng.res.db_mass = mass;
        eng.res.db_path = Some(state_db);
    }
    let sopt = ServeOptions {
        depth: num("--depth", 7.0)? as usize,
        cal: arg(args, "--cal").map(|v| v.parse()).transpose().map_err(|e| format!("--cal: {e}"))?,
        dyn_gate: num("--dyn", 0.9)?,
        lookup: num("--lookup", 8.0)? as usize,
        copy: if num("--copy", 1.0)? > 0.0 { Some(tidelm_glm::serve::glm_copy_config()?) } else { None },
        adapt: num("--adapt", 1.0)? > 0.0,
        adapt_every: num("--adapt-every", 200.0)? as usize,
        adapt_prefill: num("--adapt-prefill", 512.0)? as usize,
        adapt_decode: num("--adapt-decode", 256.0)? as usize,
        bg_every: num("--bg-every", 2.0)? as usize,
        hot_keep: num("--hot-keep", 32.0)? as usize,
        loop_break: num("--loop-break", 12.0)? as usize,
        two_pass: num("--two-pass", 512.0)? as usize,
        two_pass_miss: num("--two-pass-miss", 0.15)?,
        preload: num("--preload", 0.0)? as usize,
        lane_chunk: num("--lane-chunk", 1024.0)? as usize,
        prefill_share: std::env::var("GLM_PREFILL_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
    };
    // the disk prefix store: its namespace is everything that changes what a cached row means
    let mut store = None;
    // GLM-5.3-Flash: the store holds KV rows and not KDA's state, so nothing saved could be restored
    // (serve.rs start()). Until 2026-11-13 GLM_PREFIX_DISK=1 there still built the store and saved every
    // request's rows at its end (up to --prefix-disk-gb of disk, the engine thread held for each write).
    let prefix_disk = arg(args, "--prefix-disk").map(PathBuf::from);
    // Inkling 2's segments end with its rings' state (a prompt-end snapshot: prefix.rs seg_write), so
    // its store restores whole segments
    let positional = !eng.cfg.is_flash();
    if prefix_disk.is_some() && !positional && rank == 0 {
        eprintln!("boot: GLM_PREFIX_DISK is not used for GLM-5.3-Flash (the store holds no KDA state): off");
    }
    if let Some(root) = prefix_disk.filter(|_| positional) {
        use sha2::Digest;
        let cfg_bytes = std::fs::read(model_dir.join("config.json"))?;
        let key = format!("glm-rust-kv v1 {:x} {} {} {} {}", sha2::Sha256::digest(&cfg_bytes), eng.pack.source_sha256,
                          eng.opt.max_seq, eng.opt.kv_split, world);
        // an exlr8 pack is served with one of several dense checkpoints (the EXL3 one, or exlr8's trellis
        // matrices in it: tools/glm_exlr8_dense.py - the same config.json) and one of two roundings: each
        // changes the rows. (An EXL3 pack's key stays as it was: its stores keep their namespaces.)
        let key = if eng.pack.is_exlr8() {
            let index = std::fs::read(model_dir.join("model.safetensors.index.json"))?;
            format!("{key} dense {:x} round {}", sha2::Sha256::digest(&index), if exlr8_exact { "exact" } else { "fast" })
        } else {
            key
        };
        // Inkling 2's dense format changes every row
        let key = if eng.cfg.is_inkling() {
            format!("{key} ink dense {} kv {}", if tidelm_glm::inkling::dense_fp8()? { "fp8" } else { "bf16" },
                    if tidelm_glm::inkling::kv_fp8()? { "fp8" } else { "bf16" })
        } else {
            key
        };
        // GLM_ABLIT changes every row past its first edited layer: its own namespace (stock: unchanged)
        let ablit = tidelm_glm::ablit::digest()?;
        let key = if ablit.is_empty() { key } else { format!("{key} ablit {ablit}") };
        let ns = format!("{:x}", sha2::Sha256::digest(key.as_bytes()))[..16].to_string();
        let gb = num("--prefix-disk-gb", 20.0)?;
        let mut st = tidelm_glm::prefix::Store::open(&root, &ns, rank, (gb * 1e9) as u64, num("--prefix-min", 256.0)? as usize)?;
        st.whole_only = eng.cfg.is_inkling();
        eng.prefix_dir = Some(st.dir.clone());
        if rank == 0 {
            eprintln!("boot: prefix store {} ({} segments, {gb} GB)", st.dir.display(), st.index.segs.len());
            store = Some(st);
        }
    }
    if rank == 1 {
        tidelm_cuda::mem::mark_up();
        eprintln!("memory at boot: {}", tidelm_cuda::mem::report());
        eng.follow()?;
        return Ok(());
    }
    let mut srv = Server::new(eng, sopt, Box::new(|s: &str| eprintln!("{s}")));
    srv.store = store;
    // DS's routing history for GLM's traffic, beside the state db (residency::DsHistory). GLM-5.3's
    // profiles share glm-ds-history.npz (one model); GLM-5.3-Flash's is its state db's own
    // (<state db>.ds-history.npz): sharing GLM-5.3's name, its first save replaced GLM-5.3's history
    // (another shape, so opened empty) with its own (2026-11-12)
    if let Some(p) = srv.eng.res.db_path.clone() {
        let path = if srv.eng.cfg.is_flash() || srv.eng.cfg.is_inkling() {
            p.with_extension("ds-history.npz")
        } else {
            p.with_file_name("glm-ds-history.npz")
        };
        let h = tidelm_glm::residency::DsHistory::open(&path, srv.eng.cfg.n_layers(), srv.eng.cfg.experts);
        eprintln!("boot: DS-rule routing history {} ({} folds)", path.display(), h.folds);
        srv.ds_history = Some(h);
    }
    if num("--warmup", 1.0)? > 0.0 {
        let tw = Instant::now();
        srv.warmup()?;
        eprintln!("boot: warm-up {:.1} s", tw.elapsed().as_secs_f64());
    }
    // --bench-width TEXT (rank 0, instead of serving): verify passes of each width timed on the
    // file's own continuation - what a longer copy costs - then rank 1 is released
    // --bench-nll JSONL (rank 0, instead of serving): teacher-forced NLL of each line's text
    if let Some(path) = arg(args, "--bench-nll") {
        let text = Text::load(&model_dir)?;
        let keep = num("--hot-keep", 32.0)? as usize;
        // --bench-nll-skip N: prefill each text's first N tokens (default 32) before scoring;
        // --bench-nll-rows A,B,..: the passes' rows, cycled (default 8; 17-33 take the wide decode
        // path past its position); --bench-nll-max: tokens a text is cut at (default 4096)
        let rows: Vec<usize> = arg(args, "--bench-nll-rows").unwrap_or_else(|| "8".into()).split(',')
            .map(|v| v.trim().parse()).collect::<std::result::Result<_, _>>().map_err(|e| format!("--bench-nll-rows: {e}"))?;
        let shape = (num("--bench-nll-skip", 32.0)? as usize, rows, num("--bench-nll-max", 4096.0)? as usize);
        // with --bench-width too, the width bench follows in the same boot
        let last = arg(args, "--bench-width").is_none();
        // --bench-nll-ab KNOB: the NLL twice in this boot, the knob off then on, the dumps to
        // --bench-nll-out's path with .off / .on appended
        if let Some(knobs) = arg(args, "--bench-nll-ab") {
            // KNOB[,KNOB..]: each in turn, with no adaptation in the bench itself; exact with
            // GLM_HOT=0 (hot reads in one arm would change what the next routes to)
            let out = arg(args, "--bench-nll-out");
            let knobs: Vec<&str> = knobs.split(',').map(str::trim).collect();
            for (i, knob) in knobs.iter().enumerate() {
                for on in [false, true] {
                    srv.eng.bench_knob(knob, on)?;
                    eprintln!("bench-nll-ab: {knob} {}", if on { "on" } else { "off" });
                    let o = out.as_ref().map(|p| format!("{p}.{knob}.{}", if on { "on" } else { "off" }));
                    // no adaptation inside the A/B: it moved residents between arms (each run of one
                    // setting differed from the last, the second of a boot 0.027 NLL better)
                    bench_nll(&mut srv.eng, &path, &text, keep, o, &shape, last && on && i + 1 == knobs.len(), false)?;
                }
                srv.eng.bench_knob_reset(knob)?;
            }
        } else {
            // --bench-nll-adapt 0: no adaptation in the bench. Residents then move only by hot reads,
            // which a TIDELM_GLM_HOT_TRACE replay can follow; with GLM_HOT=0 they are the boot's, and
            // two packs of one history are scored over the same experts.
            let adapt = num("--bench-nll-adapt", 1.0)? > 0.0;
            bench_nll(&mut srv.eng, &path, &text, keep, arg(args, "--bench-nll-out"), &shape, last, adapt)?;
        }
        if last {
            return Ok(());
        }
    }
    if let Some(path) = arg(args, "--bench-width") {
        let text = Text::load(&model_dir)?;
        let list = |k: &str, d: &str| -> tidelm_engine::Result<Vec<usize>> {
            Ok(arg(args, k).unwrap_or_else(|| d.into()).split(',').map(|v| v.trim().parse()).collect::<std::result::Result<_, _>>()
                .map_err(|e| format!("{k}: {e}"))?)
        };
        // --bench-ab KNOB[,KNOB..] (forward::BENCH_KNOBS): each context's widths with each knob off and
        // on in turn, --bench-ab-rounds times (ABBA order), one knob after another, in this one boot
        let ab = arg(args, "--bench-ab").map(|k| (k, num("--bench-ab-rounds", 3.0).map(|v| v as usize)));
        let ab = match ab {
            Some((k, r)) => Some((k, r?)),
            None => None,
        };
        // --bench-prefill-ab KNOB[,KNOB..]: the first context's prefill timed with each knob off and on
        // (ABBA, --bench-ab-rounds), before its widths
        let pab = arg(args, "--bench-prefill-ab").map(|k| (k, num("--bench-ab-rounds", 3.0).unwrap_or(3.0) as usize));
        return bench_width(&mut srv.eng, &path, &list("--bench-ctx", "2500")?, &list("--bench-widths", "1,2,4,6,8,9,12,16,17,24,32,33")?,
                           &text, ab, pab);
    }
    let text = Text::load(&model_dir)?;
    let family = Family::load(&model_dir, &text)?;
    let (eos, think_end) = match &family {
        Family::Glm(g) => (g.stop()[0], g.think_end()),
        Family::Ds => return Err("not a GLM checkpoint".into()),
    };
    let max_seq = srv.eng.opt.max_seq;
    let (tx, rx) = mpsc::channel::<Cmd>();
    let ctx = Arc::new(Ctx {
        text,
        model: arg(args, "--served-model-name").unwrap_or_else(|| "glm-5.3".into()),
        max_seq,
        default_thinking: true,
        default_effort: 75,
        eos,
        think_end,
        vision: None,
        engine: tx,
        next_id: AtomicU64::new(1),
        family,
        memo: anthropic::ReasoningMemo::default(),
        api_keys: crate::api_keys(),
        convlog: crate::convlog::Log::from_env(),
        map_last: Default::default(),
    });
    let addr = format!("{}:{}", arg(args, "--host").unwrap_or_else(|| "0.0.0.0".into()),
                       arg(args, "--port").unwrap_or_else(|| "8000".into()));
    let listener = TcpListener::bind(&addr)?;
    eprintln!("engine up in {:.1}s; serving {} on {addr} ({}, depth {}, {})", t0.elapsed().as_secs_f64(), ctx.model, srv.eng.cfg.arch.name(),
              srv.opt.depth, match srv.opt.cal { Some(t) => format!("calibrated gate {t}"), None => format!("flat gate {}", srv.opt.dyn_gate) });
    eprintln!("api keys: {}", match ctx.api_keys.len() {
        0 => "none (TIDELM_API_KEY unset: every client is answered)".to_string(),
        n => format!("{n} (Authorization: Bearer or x-api-key; /health open)"),
    });
    tidelm_cuda::mem::mark_up();
    eprintln!("memory at boot: {}", tidelm_cuda::mem::report());
    {
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let ctx = ctx.clone();
                std::thread::spawn(move || http::serve(stream, &ctx));
            }
        });
    }
    engine_loop(srv, rx)
}

/// The engine thread: the scheduler's turns (serve.rs: requests into lanes in arrival order, a
/// round of every decoding lane a turn), cancels and new requests taken between turns. An engine
/// error is fatal: a pair that failed one call cannot go on.
fn engine_loop(mut srv: Server, rx: mpsc::Receiver<Cmd>) -> tidelm_engine::Result<()> {
    let apply = |srv: &mut Server, c: Cmd| match c {
        Cmd::Submit(j) => srv.submit(j),
        Cmd::Cancel(id) => srv.cancel(id),
        // host data, read here between turns: nothing reaches the device or rank 1
        Cmd::Map(to) => {
            let _ = to.send(Some(srv.eng.expert_map(srv.busy())));
        }
    };
    'serve: loop {
        // an idle engine answers the expert map without taking a turn
        while !srv.busy() {
            match rx.recv() {
                Ok(c) => {
                    let work = !matches!(c, Cmd::Map(_));
                    apply(&mut srv, c);
                    if work {
                        break;
                    }
                }
                Err(_) => break 'serve,
            }
        }
        while let Ok(c) = rx.try_recv() {
            apply(&mut srv, c);
        }
        match srv.step() {
            Ok(done) => {
                for f in done {
                    eprintln!("{}", f.line);
                }
            }
            Err(e) => {
                eprintln!("engine failed: {e}");
                let _ = srv.eng.stop_follower();
                std::process::exit(1);
            }
        }
    }
    srv.eng.stop_follower()?;
    Ok(())
}

/// The verify cost by width: each of --bench-ctx's lengths (ascending) of a text file as context,
/// then passes of --bench-widths rows of its continuation, each rolled back (20 timed after 5
/// warm; past 16 rows the path wide_decode_from() picks), and the MTP draft pass a copy round
/// skips.
fn bench_width(eng: &mut Engine, path: &str, ctxs: &[usize], widths: &[usize], text: &Text, ab: Option<(String, usize)>,
               pab: Option<(String, usize)>) -> tidelm_engine::Result<()> {
    let ids = text.encode(&std::fs::read_to_string(path)?).map_err(|e| format!("{path}: {e:?}"))?;
    let wmax = widths.iter().copied().max().unwrap_or(1);
    eng.set_sampling(None)?;
    eng.set_pos(0)?;
    for &ctx in ctxs {
        if ids.len() < ctx + wmax || ctx <= eng.pos {
            return Err(format!("{path}: {} tokens; contexts must ascend and leave {wmax}", ids.len()).into());
        }
        if let (Some((knobs, rounds)), true) = (&pab, ctx == ctxs[0]) {
            // the whole context prefilled from position 0 each time, lane 0's rows rewritten
            for knob in knobs.split(',').map(str::trim) {
                let mut by: [Vec<f64>; 2] = [vec![], vec![]];
                for r in 0..*rounds {
                    for on in if r % 2 == 0 { [false, true] } else { [true, false] } {
                        eng.bench_knob(knob, on)?;
                        eng.set_pos(0)?;
                        let t = Instant::now();
                        eng.forward(&ids[..ctx], false)?;
                        let dt = t.elapsed().as_secs_f64();
                        eprintln!("bench-prefill-ab: {knob} {}: {ctx} tokens in {dt:.3} s", if on { "on" } else { "off" });
                        by[on as usize].push(dt);
                    }
                }
                eng.bench_knob_reset(knob)?;
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                let f = |v: &[f64]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" / ");
                let (a, b) = (mean(&by[0]), mean(&by[1]));
                eprintln!("bench-prefill-ab: {knob} context {ctx}: off {a:.3} s ({}), on {b:.3} s ({}), {:+.1}%", f(&by[0]), f(&by[1]),
                          100.0 * (b - a) / a);
            }
            eng.set_pos(0)?;
        }
        let t = Instant::now();
        eng.forward(&ids[eng.pos..ctx], false)?;
        eprintln!("bench-width: context to {ctx} tokens prefilled in {:.3} s", t.elapsed().as_secs_f64());
        eng.keep_hidden(eng.last_rows - 1)?;
        let Some((knobs, rounds)) = &ab else {
            bench_widths(eng, &ids, ctx, widths)?;
            continue;
        };
        for knob in knobs.split(',').map(str::trim) {
            // [arm][width (the MTP pass last)] -> each round's median
            let mut by: [Vec<Vec<f64>>; 2] = [vec![vec![]; widths.len() + 1], vec![vec![]; widths.len() + 1]];
            for r in 0..*rounds {
                for on in if r % 2 == 0 { [false, true] } else { [true, false] } {
                    eng.bench_knob(knob, on)?;
                    eprintln!("bench-ab: {knob} {}, round {}", if on { "on" } else { "off" }, r + 1);
                    for (i, m) in bench_widths(eng, &ids, ctx, widths)?.into_iter().enumerate() {
                        by[on as usize][i].push(m);
                    }
                }
            }
            // the next knob is measured against the boot's own setting of this one
            eng.bench_knob_reset(knob)?;
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            for (i, name) in widths.iter().map(|w| format!("{w:2} rows")).chain(eng.cfg.mtp.then(|| "MTP pass".to_string())).enumerate() {
                let (a, b) = (mean(&by[0][i]), mean(&by[1][i]));
                let f = |v: &[f64]| v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" / ");
                eprintln!("bench-ab: {knob} context {ctx}: {name}: off {a:.2} ms ({}), on {b:.2} ms ({}), {:+.1}%", f(&by[0][i]),
                          f(&by[1][i]), 100.0 * (b - a) / a);
            }
        }
    }
    eng.stop_follower()?;
    Ok(())
}

/// Each width's verify median, then the MTP pass's (ms), as printed.
fn bench_widths(eng: &mut Engine, ids: &[u32], ctx: usize, widths: &[usize]) -> tidelm_engine::Result<Vec<f64>> {
    let base = eng.pos;
    let median = |mut ts: Vec<f64>| -> (f64, f64, f64) {
        ts.sort_by(f64::total_cmp);
        (ts[ts.len() / 2], ts[0], ts[ts.len() - 1])
    };
    eprintln!("bench-width: context {base} tokens");
    let mut out = vec![];
    for &w in widths {
        let block = &ids[ctx..ctx + w];
        let mut ts = Vec::new();
        for i in 0..25 {
            let t = Instant::now();
            eng.forward(block, false)?;
            let dt = t.elapsed().as_secs_f64() * 1e3;
            eng.set_pos(base)?;
            if i >= 5 {
                ts.push(dt);
            }
        }
        let (m, lo, hi) = median(ts);
        eprintln!("bench-width: {w:2} rows: verify {m:.2} ms (min {lo:.2}, max {hi:.2})");
        out.push(m);
    }
    // an engine without the MTP layer (Inkling 2: its drafter is not this pass) times widths only
    if !eng.cfg.mtp {
        return Ok(out);
    }
    let mut ts = Vec::new();
    let mut draft = None;
    for i in 0..25 {
        let t = Instant::now();
        draft = eng.mtp(&[ids[ctx]], tidelm_glm::forward::Hidden::Last, base - 1, true)?;
        if i >= 5 {
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let (m, lo, hi) = median(ts);
    eprintln!("bench-width: MTP draft pass {m:.2} ms (min {lo:.2}, max {hi:.2}), its draft {:?}", draft.unwrap_or_default());
    out.push(m);
    Ok(out)
}

/// Teacher-forced NLL of each JSONL line's "text" (by its "category") through the serving path:
/// a 32-token prefill and its adaptation, then passes of 8 rows as a verify runs them (graphs, hot
/// reads, the background period's victims every 2 passes, an adaptation every 200 tokens). A row's
/// next token's -log p at T = 1 comes from the pair's candidates, or the whole row when it is not
/// among them; top-1 is the row's argmax. Texts are cut at 4,096 tokens.
/// The NLL of `t` from a pass's row `r` (bench_nll's formula), and the row's top candidate.
fn row_nll(eng: &mut Engine, r: usize, t: u32) -> tidelm_engine::Result<(f64, u32)> {
    let rc = eng.candidates(r);
    let m = rc.lse.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = rc.lse.iter().map(|&(mr, s)| s as f64 * ((mr - m) as f64).exp()).sum();
    let zt = match rc.ids.iter().position(|&x| x == t) {
        Some(j) => rc.vals[j] as f64,
        None => eng.full_row(r)?[t as usize] as f64,
    };
    let top = rc.vals.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(j, _)| rc.ids[j]).unwrap_or(0);
    Ok((m as f64 + z.ln() - zt, top))
}

/// TIDELM_GLM_PREFILL_CHECK: the prefill just made (its last row's candidates) against the same
/// tokens again as decode passes of up to 8 rows, hot reads held; the decode passes' KV stays.
fn prefill_check(eng: &mut Engine, ids: &[u32], skip: usize, n: usize) -> tidelm_engine::Result<()> {
    let (a, ta) = row_nll(eng, 0, ids[skip])?;
    eng.bench_knob("hot_plan", false)?;
    eng.set_pos(0)?;
    let mut c = 0;
    let mut last = 0;
    while c < skip {
        let m = (skip - c).min(8);
        eng.forward(&ids[c..c + m], false)?;
        last = m;
        c += m;
    }
    let (b, tb) = row_nll(eng, last - 1, ids[skip])?;
    eng.bench_knob("hot_plan", true)?;
    eprintln!("prefill check, text {n}: next-token NLL {a:.4} through the prefill path (top {ta}), {b:.4} as decode passes (top {tb})");
    Ok(())
}

fn bench_nll(eng: &mut Engine, path: &str, text: &Text, keep: usize, out: Option<String>,
             (skip, rows, max): &(usize, Vec<usize>, usize), last: bool, adapt: bool) -> tidelm_engine::Result<()> {
    eng.set_sampling(Some(1.0))?;
    // --bench-nll-out: each scored token's "category nll top1" a line, for paired comparisons
    let mut dump = out.map(std::fs::File::create).transpose()?;
    let mut acc: std::collections::BTreeMap<String, (f64, f64, f64, usize)> = Default::default();
    let t0 = Instant::now();
    let mut nans = 0usize;
    // the scored passes' miss counters [picks, missed, mass, missed mass], hot reads, and passes
    let (mut miss, s0, mut npass) = ([0f64; 4], (eng.res.stats.hot_reads, eng.res.stats.hot_unkept, eng.res.stats.hot_wait_s,
                                                  eng.res.stats.hot_rescue), 0usize);
    // TIDELM_GLM_PREFILL_CHECK=N (debug): text N's prefill computed twice, through the prefill
    // path and as decode passes of 8 rows (no hot reads planned between), the last row compared
    let check: Option<usize> = std::env::var("TIDELM_GLM_PREFILL_CHECK").ok().and_then(|v| v.parse().ok());
    // GLM_PF_LOAD's counters (the texts' prefills: the skipped rows each text starts with)
    let pf0 = eng.res.stats.pf.clone();
    let mut ntext = 0usize;
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let cat = v["category"].as_str().unwrap_or("all").to_string();
        let mut ids = text.encode(v["text"].as_str().unwrap_or("")).map_err(|e| format!("{path}: {e:?}"))?;
        // a sudden change of topic: {"then": TEXT, "cut": N} continues the text's first N tokens with
        // TEXT's, and each dumped token carries its position from the switch; "skip" sets the line's
        // own prefill (so a switch can fall inside the prompt or inside the scored passes)
        let switch = match v["then"].as_str() {
            Some(then) => {
                let cut = v["cut"].as_u64().ok_or(format!("{path}: \"then\" needs \"cut\""))? as usize;
                ids.truncate(cut);
                let at = ids.len();
                ids.extend(text.encode(then).map_err(|e| format!("{path}: {e:?}"))?);
                Some(at)
            }
            None => None,
        };
        let skip = &v["skip"].as_u64().map(|x| x as usize).unwrap_or(*skip);
        if ids.len() < skip + 16 {
            continue;
        }
        let ids = &ids[..ids.len().min(*max)];
        eng.set_pos(0)?;
        eng.forward(&ids[..*skip], false)?;
        if check.is_some_and(|c| c == ntext) {
            prefill_check(eng, ids, *skip, ntext)?;
        }
        ntext += 1;
        if adapt {
            eng.adapt(512)?;
        }
        let ma = eng.miss_totals()?;
        let (mut i, mut since, mut passes) = (*skip, 0usize, 0usize);
        let a = acc.entry(cat).or_default();
        while i + 1 < ids.len() {
            let n = rows[passes % rows.len()].min(ids.len() - 1 - i);
            let am = eng.forward(&ids[i..i + n], false)?;
            for r in 0..n {
                let t = ids[i + r + 1];
                let rc = eng.candidates(r);
                if rc.vals.iter().chain(rc.lse.iter().map(|x| &x.0)).any(|v| v.is_nan()) {
                    nans += 1;
                    eprintln!("bench-nll: NaN in the candidates of row {r} of a {n}-row pass at position {i}");
                }
                let m = rc.lse.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
                let z: f64 = rc.lse.iter().map(|&(mr, s)| s as f64 * ((mr - m) as f64).exp()).sum();
                let zt = match rc.ids.iter().position(|&x| x == t) {
                    Some(j) => rc.vals[j] as f64,
                    None => eng.full_row(r)?[t as usize] as f64,
                };
                let nll = m as f64 + z.ln() - zt;
                if let Some(f) = dump.as_mut() {
                    use std::io::Write;
                    match switch {
                        Some(at) => writeln!(f, "{} {nll:.6} {} {}", v["category"].as_str().unwrap_or("all"), (am[r] == t) as u8,
                                             (i + r + 1) as i64 - at as i64)?,
                        None => writeln!(f, "{} {nll:.6} {}", v["category"].as_str().unwrap_or("all"), (am[r] == t) as u8)?,
                    }
                }
                a.0 += nll;
                a.1 += nll * nll;
                a.2 += (am[r] == t) as u8 as f64;
                a.3 += 1;
            }
            i += n;
            since += n;
            passes += 1;
            if passes % 2 == 0 && eng.hot.is_some() {
                eng.bg_step(keep)?;
            }
            if since >= 200 {
                if adapt {
                    eng.adapt(256)?;
                }
                since = 0;
            }
        }
        let mb = eng.miss_totals()?;
        for j in 0..4 {
            miss[j] += mb[j] - ma[j];
        }
        npass += passes;
    }
    let (mut tn, mut tsum) = (0usize, 0f64);
    for (cat, (s, s2, top, n)) in &acc {
        let mean = s / *n as f64;
        let sd = (s2 / *n as f64 - mean * mean).max(0.0).sqrt();
        eprintln!("bench-nll: {cat}: {n} tokens, NLL {mean:.4} (sd {sd:.3}), top-1 {:.2}%", 100.0 * top / *n as f64);
        tn += n;
        tsum += s;
    }
    eprintln!("bench-nll: all: {tn} tokens, NLL {:.4}, {:.0} s, {nans} rows with NaN", tsum / tn.max(1) as f64,
              t0.elapsed().as_secs_f64());
    let st = &eng.res.stats;
    let reads = st.hot_reads - s0.0;
    eprintln!("bench-nll: scored passes {npass}: miss {:.2}% (by score {:.2}%), hot reads {reads} ({:.2} a pass, {:.3} a token; \
               {} unkept, {} inline rescues, {:.2} s waited)", 100.0 * miss[1] / miss[0].max(1.0), 100.0 * miss[3] / miss[2].max(1e-20),
              reads as f64 / npass.max(1) as f64, reads as f64 / tn.max(1) as f64, st.hot_unkept - s0.1, st.hot_rescue - s0.3,
              st.hot_wait_s - s0.2);
    if eng.pf.is_some() {
        eprintln!("bench-nll: {}", st.pf.bench_line(&pf0));
        if eng.pf.as_ref().is_some_and(|p| p.must_boot.is_some()) {
            eprintln!("bench-nll: {}", st.pf.must_line(&pf0));
        }
    }
    if last {
        eng.stop_follower()?;
    }
    Ok(())
}
