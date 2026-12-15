#!/usr/bin/env bash
# ---------------------------------------------------------------------------------------
# rust-up.sh ENV_FILE -- serve a DeepSeek V4.1 profile with the Rust engine (rust/, the
# tidelm-server binary): rank 0 here, rank 1 on PEER, each in a container of the serving image
# (`tidelm-rank0`, `tidelm-rank1`; `scripts/tide.sh build` builds the binary into it and ships
# it). `scripts/tide.sh start` (tide-up.sh) runs this for every profile the Rust engine can serve
# unless it sets TIDE_ENGINE=python; `scripts/tide.sh stop` stops it.
#
# rust-up.sh --check ENV_FILE only validates: exit 0 if the Rust engine serves the profile, else
# the reason on stderr and exit 1, with nothing started or stopped (tide-up.sh asks it first).
#
# From the profile, as the Python launcher reads them: MODEL_DIR, SERVED_MODEL_NAME, HOST,
# PORT, MAX_SEQ, SPEC, PEER, MASTER_ADDR / MASTER_PORT, NCCL_*,
# KEEP_FREE_GB (the memory guard), DSV41_ADAPT_SENSITIVITY / _PRIOR / _DECODE_TOKENS,
# DSV41_PROBE_PREFILL, DSV41_PREFIX_CACHE / _SNAPSHOTS / _DISK / _DISK_GB /
# _DISK_MIN_INTERVAL_S / _DISK_DEDUP, DSV41_VISION, DSV41_HOT_READS / _ASYNC / _MIN / _MAX /
# _RING, DSV41_PACKED_KV, DSV41_SWA_REPLAY, DSV41_ABLIT_WOB (the abliteration overlay, a host
# path). The Python kernels' other DSV41_* knobs mean nothing here.
#
# The Rust engine's own, with their defaults:
#   RUST_BUDGET=10000        resident experts (next to 512K tokens of context per lane)
#   RUST_LANES=1             decode lanes (the profile serves 2), sharing one hot-read ring
#   RUST_DEPTH=confidence    speculation depth policy (window, confidence, or a fixed depth)
#   RUST_ADAPT_DB=~/tidelm-rust-state/prune_demand_rust.npz
#                            its own demand history: the first launch copies the Python server's
#                            (DSV41_PRUNE_DB, written by its container as root), else the bundled
#                            seed profiles/learned-experts-v1.npz
#   RUST_TRACE=results/trace-union-1017/stats/coverage.json   the routing trace the history blends
#                            with, a host path (relative: to the checkout): the trace corpora routed
#                            by 1017. results/trace-union, routed by the original V4.1-Flash,
#                            differs by 0.038 a layer
#   RUST_PREFIX_DIR=~/tidelm-rust-state/prefix-cache     the prefix cache's disk tier
#   RUST_EXPERT_TOPP         unset: off (DSV41_EXPERT_TOPP=0.90 measured slower in Rust, rust/PORT.md)
#   RUST_COPY_DRAFT=1        the copy drafter (CPU prompt lookup in front of DSpark; 0 off)
#   DSV41_DREAM=1            both models: log finished chats for dreaming (unset: off), to
#                            DSV41_DREAM_DIR (host path, default ~/models/dream)/conversations
#   RUST_KV_TOKENS           unset: every lane can reach MAX_SEQ at once. Set: the compressed
#                            caches' page pool, in tokens over all lanes (at least MAX_SEQ: one lane
#                            always reaches it); under RUST_LANES x MAX_SEQ a lane short of pages
#                            swaps the newest request out to the prefix disk tier (DSV41_PREFIX_DISK)
#
# Both models: the image is IMAGE (or GLM_IMAGE), else tidelm:local, as dual-build.sh names it.
# Its tidelm.rust_sha label must match this checkout's Rust sources (scripts/code_digest.sh
# --rust), and the worker must hold the same image id; a mismatch is refused with the command
# that fixes it. RUST_BIN=path runs a binary built on this box instead (cargo build --release in
# rust/, for development): mounted over the image's on both ranks, copied to the worker first.
# The containers run as the calling user, with the model, its packs and ~/tidelm-rust-state
# mounted at their own paths. Logs: `scripts/tide.sh logs -f` (one line a request: prefill and
# decode speeds; --rank 1 the worker's).
# ---------------------------------------------------------------------------------------
#
# A GLM-5.3 profile (GLM_MODEL_DIR, GLM_* keys as scripts/glm-up.sh reads them) runs the GLM
# engine (rust/crates/tidelm-glm) instead: see the GLM section below for the keys it maps.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
err() { echo "ERROR: $*" >&2; exit 1; }
check=0
[[ "${1:-}" == --check ]] && { check=1; shift; }
f=${1:-${TIDE_ENV_FILE:-}}
[[ -n "$f" && -f "$f" ]] || err "usage: scripts/rust-up.sh [--check] ENV_FILE"
set -a; source "$f"; set +a
STATE="$HOME/tidelm-rust-state"
mkdir -p "$STATE"
# host paths the containers see at the same path: read-only, and read-write (created first)
ro=() rw=("$STATE")

# ---------------------------------------------------------------------------------------
# GLM-5.3: the profile's GLM_* keys, as engine/glm/tp.py reads them (its defaults where the
# profile leaves one out). The Rust engine implements the shipped profile's choices only and
# refuses the others rather than serving something else: GLM_KV=fp8, GLM_EXPERT_FORMAT=exl3
# (a native EXL3 checkpoint), GLM_HEAD=exl3, GLM_KVB_FP8=1, GLM_EMBED_8BIT=int8,
# GLM_MISS=substitute, no prefill prefetch (GLM_PF), no async hot reads, no index buckets, and
# GLM_PREFILL_REDUCE bf16 or fp32. Fixed, and not read: GLM_HOT_MIN=0.2, GLM_HOT_MAX=16,
# GLM_HOT_PACE=1, GLM_ADAPT_DECAY=0.9, GLM_ADAPT_MARGIN=1.5, GLM_BG_READS=0 (the Python engine's
# keys, at its shipped values). GLM_PREFIX_DISK=1 keeps prompts'
# rows on disk under its own directory (GLM_PREFIX_DISK_GB a node, GLM_PREFIX_DISK_MIN new tokens
# to save or restore; never the Python store's files, whose layout differs).
#   RUST_GLM_PREFIX_DIR=~/tidelm-rust-state/glm-prefix   the disk prefix store
#   RUST_GLM_STATE_DB=~/tidelm-rust-state/glm-stats-rust.npz   the routing history the engine
#       writes (read at boot when present, else GLM_STATS_DB: the Python server's db.pt is
#       written by its container as root and is never touched; a GLM-5.3 profile naming none
#       starts from the image's profiles/glm53-experts-v2.npz)
# ---------------------------------------------------------------------------------------
if [[ -n "${GLM_MODEL_DIR:-}" ]]; then
    MODEL_DIR=$GLM_MODEL_DIR
    want() { [[ "${!1:-$2}" == "$3" ]] || err "the Rust GLM engine runs $1=$3 only (profile: ${!1:-$2})"; }
    # Inkling 2 (model_type inkling2) on the same engine: its key / value caches are bf16, its head and
    # embedding the checkpoint's own, so GLM-5.3's format switches do not apply to it
    ink=0
    grep -Eq '"model_type" *: *"inkling2"' "$MODEL_DIR/config.json" 2> /dev/null && ink=1
    want GLM_EXPERT_FORMAT mxfp4 exl3
    if [[ $ink == 1 ]]; then
        want GLM_KV_SPLIT 0 0
    else
        want GLM_KV bf16 fp8
        want GLM_HEAD exl3 exl3
        want GLM_KVB_FP8 0 1
        want GLM_EMBED_8BIT "" int8
    fi
    want GLM_MISS substitute substitute
    want GLM_PF 0 0
    want GLM_INDEX_BUCKETS 0 0
    [[ "${GLM_PREFILL_REDUCE:-fp32}" == bf16 || "${GLM_PREFILL_REDUCE:-fp32}" == fp32 ]] \
        || err "the Rust GLM engine sums prefill partials in bf16 or fp32 only (profile: GLM_PREFILL_REDUCE=$GLM_PREFILL_REDUCE)"
    pack=${GLM_EXL3_PACK:-}
    [[ -n "$pack" ]] || err "$f sets no GLM_EXL3_PACK"
    [[ $check == 1 ]] && exit 0
    pack=${pack/#\/packs/${GLM_EXL3_DIR:-/packs}}
    db=${GLM_STATS_DB:-}
    db=${db/#\/app/$ROOT}
    state=${RUST_GLM_STATE_DB:-$STATE/glm-stats-rust.npz}
    if [[ -n "$db" && -f "$db" ]]; then
        ro+=("$(dirname "$db")")
    elif [[ $ink == 1 ]]; then
        # Inkling 2's own seed (GLM-5.3's is another model's, and another shape)
        db=/app/profiles/inkling2-history-v1.npz
    else
        db=/app/profiles/glm53-experts-v2.npz
    fi
    ro+=("$MODEL_DIR" "$(dirname "${pack//\{rank\}/0}")") rw+=("$(dirname "$state")")
    depth=${GLM_MTP_DEPTH:-3}
    [[ "${GLM_MTP:-1}" == 0 ]] && depth=0
    gate=(--dyn "${GLM_MTP_DYN:-0}")
    [[ -n "${GLM_MTP_CAL:-}" && "${GLM_MTP_CAL}" != 0 ]] && gate=(--cal "$GLM_MTP_CAL")
    bg=0
    [[ "${GLM_BG:-0}" == 1 ]] && bg=${GLM_BG_EVERY:-2}
    args=(--model-dir "$MODEL_DIR" --pack "$pack" --db "$db" --state-db "$state"
          --served-model-name "${SERVED_MODEL_NAME:-glm-5.3}" --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
          --slots "${GLM_SLOTS:-12500}" --max-seq "${GLM_MAX_SEQ:-32768}" --chunk "${GLM_CHUNK:-1024}"
          --kv-split "${GLM_KV_SPLIT:-0}" --reduce "${GLM_PREFILL_REDUCE:-fp32}"
          --hot "${GLM_HOT:-0}" --hot-async "${GLM_HOT_ASYNC:-0}" --hot-keep "${GLM_HOT_KEEP:-0}" --depth "$depth" "${gate[@]}" --lookup "${GLM_LOOKUP:-0}"
          --adapt "${GLM_ADAPT:-1}" --adapt-every "${GLM_ADAPT_EVERY:-200}" --adapt-prefill "${GLM_ADAPT_PREFILL_SWAPS:-2048}"
          --adapt-decode "${GLM_ADAPT_DECODE_SWAPS:-256}" --bg-every "$bg" --loop-break "${GLM_LOOP_BREAK:-0}"
          --two-pass "${GLM_PREFILL_TWO_PASS:-0}" --two-pass-miss "${GLM_PREFILL_TWO_PASS_MISS:-0}"
          --preload "${GLM_PRELOAD:-0}")
    # GLM_HOT_PREDICT=DECAY,MIN,PER_LAYER[,REACT]: async hot reads chosen by recent missed demand,
    # REACT=1 after the engine's own heaviest-miss candidates (unset: off; adapt.rs HotPredict)
    [[ -n "${GLM_HOT_PREDICT:-}" ]] && args+=(--hot-predict "$GLM_HOT_PREDICT")
    # GLM_HOT_VICTIM=slow: kept hot reads evict the residents least demanded over ~70 passes first
    [[ -n "${GLM_HOT_VICTIM:-}" ]] && args+=(--hot-victim "$GLM_HOT_VICTIM")
    # GLM_HOT_RESCUE=TH (GLM_HOT_ASYNC=1): a missed pick with share >= TH read into the transient
    # slot before its layer's MoE, inline in the pass (the catastrophic first occurrence; the
    # pass pays the segment structure; unset or 0: off). The profiles set it whatever their hot
    # reads are, so it is passed only beside async ones: the engine refuses it otherwise, and
    # sync hot reads already read a layer's heaviest miss in the pass that missed it.
    if [[ -n "${GLM_HOT_RESCUE:-}" && "$GLM_HOT_RESCUE" != 0 ]]; then
        if [[ "${GLM_HOT:-0}" == 1 && "${GLM_HOT_ASYNC:-0}" == 1 ]]; then
            args+=(--hot-rescue "$GLM_HOT_RESCUE")
        else
            echo "--- GLM_HOT_RESCUE=$GLM_HOT_RESCUE not applied: it rides on async hot reads (GLM_HOT=1, GLM_HOT_ASYNC=1)"
        fi
    fi
    # GLM_HOT_MUST=TH (GLM_HOT_ASYNC=1): must-rescue, every missed decode pick with share >= TH read
    # before its layer's MoE with no budget (GLM_HOT_RESCUE reads two a pass), into the prefill loads'
    # scratch slots, kept over a victim after. Unset: the server's default, 0.3 (off without async hot
    # reads); 0: off. Another TH is passed beside async hot reads only.
    if [[ "${GLM_HOT_MUST:-}" == 0 ]]; then
        args+=(--hot-must 0)
    elif [[ -n "${GLM_HOT_MUST:-}" ]]; then
        if [[ "${GLM_HOT:-0}" == 1 && "${GLM_HOT_ASYNC:-0}" == 1 ]]; then
            args+=(--hot-must "$GLM_HOT_MUST")
        else
            echo "--- GLM_HOT_MUST=$GLM_HOT_MUST not applied: it rides on async hot reads (GLM_HOT=1, GLM_HOT_ASYNC=1)"
        fi
    fi
    # GLM_PF_LOAD=TH: a prefill chunk's missing experts whose summed share over a MoE sub-chunk's
    # rows reaches TH tokens' worth are read in before the layer's MoE instead of computing on
    # substitutes (tidelm-glm pfload.rs), into GLM_PF_LOAD_SLOTS scratch slots (32) taken out of
    # GLM_SLOTS' budget. Unset: the server's default, 4 (every family); 0: off
    [[ -n "${GLM_PF_LOAD:-}" ]] && args+=(--pf-load "$GLM_PF_LOAD")
    [[ -n "${GLM_PF_LOAD_SLOTS:-}" ]] && args+=(--pf-load-slots "$GLM_PF_LOAD_SLOTS")
    [[ "${GLM_GRAPHS:-1}" == 1 ]] && args+=(--graphs)
    # GLM_EXLR8_ROUND=exact|fast: an exlr8 pack's (tools/glm_pack_exlr8.py) and exlr8 dense matrices'
    # (tools/glm_exlr8_dense.py) codebook rounded to E4M3 as the format defines it, or in two
    # instructions (the server's default: docs/exlr8.md); nothing to an EXL3 pack
    [[ -n "${GLM_EXLR8_ROUND:-}" ]] && args+=(--exlr8-round "$GLM_EXLR8_ROUND")
    # the long prompt copier, on unless GLM_COPY=0 (the server's default)
    [[ -n "${GLM_COPY:-}" ]] && args+=(--copy "$GLM_COPY")
    # lanes: requests served at once, sharing the KV pool (1 unless set)
    [[ -n "${GLM_LANES:-}" ]] && args+=(--lanes "$GLM_LANES" --lane-chunk "${GLM_LANE_CHUNK:-1024}")
    # GLM_KV_TOKENS: the KV pool in positions over all lanes (unset: one lane at GLM_MAX_SEQ, shared)
    [[ -n "${GLM_KV_TOKENS:-}" ]] && args+=(--kv-tokens "$GLM_KV_TOKENS")
    if [[ "${GLM_PREFIX_DISK:-0}" == 1 ]]; then
        args+=(--prefix-disk "${RUST_GLM_PREFIX_DIR:-$STATE/glm-prefix}"
               --prefix-disk-gb "${GLM_PREFIX_DISK_GB:-20}" --prefix-min "${GLM_PREFIX_DISK_MIN:-256}")
        rw+=("${RUST_GLM_PREFIX_DIR:-$STATE/glm-prefix}")
    fi
    envs=(NCCL_PROTO=Simple GLM_REASONING_EFFORT="${GLM_REASONING_EFFORT:-medium}"
          GLM_DEFAULT_MAX_TOKENS="${GLM_DEFAULT_MAX_TOKENS:-4096}")
    # GLM-5.3-Flash's non-expert weights: fp8 (32 x 32 block scales, the default) or bf16 (the
    # checkpoint's); it moves values, so the boot guard hashes it
    [[ -n "${GLM_FLASH_DENSE:-}" ]] && envs+=(GLM_FLASH_DENSE="$GLM_FLASH_DENSE")
    # the sampler's defaults when a request names none (unset: generation_config.json's, else 1)
    [[ -n "${GLM_TEMPERATURE:-}" ]] && envs+=(GLM_TEMPERATURE="$GLM_TEMPERATURE")
    [[ -n "${GLM_TOP_P:-}" ]] && envs+=(GLM_TOP_P="$GLM_TOP_P")
    # Inkling 2's DSpark drafter is on with GLM_MTP=1 (its depth is at most 7); GLM_INK_DRAFT=0 keeps
    # the other drafters (copy, lookup) without it
    [[ -n "${GLM_INK_DRAFT:-}" ]] && envs+=(GLM_INK_DRAFT="$GLM_INK_DRAFT")
    # TIDELM_INK_PF_FLASH=0: full layers' prefill attention through cuBLAS instead of the fused kernel
    [[ -n "${TIDELM_INK_PF_FLASH:-}" ]] && envs+=(TIDELM_INK_PF_FLASH="$TIDELM_INK_PF_FLASH")
    # TIDELM_INK_FLASH_DECODE=0: full layers' verify rows through the per-row decode kernel
    [[ -n "${TIDELM_INK_FLASH_DECODE:-}" ]] && envs+=(TIDELM_INK_FLASH_DECODE="$TIDELM_INK_FLASH_DECODE")
    # GLM_PREFILL_SHARE (0.5): a prompt's share of the engine's time beside decoding lanes
    [[ -n "${GLM_PREFILL_SHARE:-}" ]] && envs+=(GLM_PREFILL_SHARE="$GLM_PREFILL_SHARE")
    # TIDELM_INK_FUSE=0: Inkling 2's small decode kernels unmerged (the mix's first kernel, convolutions
    # and ring writes apart)
    [[ -n "${TIDELM_INK_FUSE:-}" ]] && envs+=(TIDELM_INK_FUSE="$TIDELM_INK_FUSE")
    # GLM_INK_KV=fp8|bf16: the full-attention layers' key / value cache (fp8 the default)
    [[ -n "${GLM_INK_KV:-}" ]] && envs+=(GLM_INK_KV="$GLM_INK_KV")
    # Inkling 2's likewise (GLM_INK_DENSE=fp8|bf16)
    [[ -n "${GLM_INK_DENSE:-}" ]] && envs+=(GLM_INK_DENSE="$GLM_INK_DENSE")
    # GLM-5.3-Flash on one box: the MTP draft passes score a listed vocabulary (unset: the built-in
    # ranking's first GLM_DRAFT_VOCAB_ROWS ids; all: every id; a host path: another ranking file)
    if [[ -n "${GLM_DRAFT_VOCAB:-}" ]]; then
        if [[ "$GLM_DRAFT_VOCAB" != all ]]; then
            [[ -f "$GLM_DRAFT_VOCAB" ]] || err "GLM_DRAFT_VOCAB=$GLM_DRAFT_VOCAB is not a file on this box (or: all)"
            ro+=("$(dirname "$GLM_DRAFT_VOCAB")")
        fi
        envs+=(GLM_DRAFT_VOCAB="$GLM_DRAFT_VOCAB")
    fi
    [[ -n "${GLM_DRAFT_VOCAB_ROWS:-}" ]] && envs+=(GLM_DRAFT_VOCAB_ROWS="$GLM_DRAFT_VOCAB_ROWS")
    # GLM-5.3-Flash's image input: the tower is loaded on demand into lent expert slots
    [[ "${GLM_VISION:-0}" == 1 ]] && envs+=(GLM_VISION=1 GLM_VISION_MAX_TOKENS="${GLM_VISION_MAX_TOKENS:-8000}")
    # GLM_ABLIT: the abliteration's directions (rust/crates/tidelm-glm/src/ablit.rs), a host path
    # mounted at that path on both ranks; unset serves the stock model
    if [[ -n "${GLM_ABLIT:-}" ]]; then
        [[ -f "$GLM_ABLIT" ]] || err "GLM_ABLIT=$GLM_ABLIT is not a file on this box"
        [[ -z "${PEER:-}" ]] || ssh -n "$PEER" "test -f '$GLM_ABLIT'" || err "GLM_ABLIT=$GLM_ABLIT is not a file on $PEER"
        envs+=(TIDELM_GLM_ABLIT="$GLM_ABLIT"); ro+=("$(dirname "$GLM_ABLIT")")
    fi
    for v in NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_ADDR_FAMILY NCCL_IB_ADDR_RANGE NCCL_IB_ROCE_VERSION_NUM \
             NCCL_IB_MERGE_NICS NCCL_CROSS_NIC; do
        [[ -n "${!v:-}" ]] && envs+=("$v=${!v}")
    done
    guard=${KEEP_FREE_GB:-4}
    pair=()
    [[ -n "${PEER:-}" ]] && pair=(--world 2 --addr "${MASTER_ADDR:-10.0.0.1}:${RUST_GLM_PORT:-29655}")
else   # DeepSeek V4.1, to the `fi` before the launch

[[ -n "${MODEL_DIR:-}" ]] || err "$f sets no MODEL_DIR"

# the demand history: on first use a copy of the Python server's (DSV41_PRUNE_DB), else of the
# bundled seed the Python engine starts a fresh install from (DSV41_EXPERT_SEED=1); on both boxes
db=${RUST_ADAPT_DB:-$STATE/prune_demand_rust.npz}
if [[ ! -f "$db" ]]; then
    src="${DSV41_PRUNE_DB:-}"; [[ -z "$src" || "$src" == /* ]] || src="$ROOT/$src"
    [[ -n "$src" && -f "$src" ]] || src="$ROOT/profiles/learned-experts-v1.npz"
    if [[ $check == 0 ]]; then
        mkdir -p "$(dirname "$db")"
        cp "$src" "$db"
        echo "--- demand history: copied $src to $db"
    fi
fi
[[ -z "${PEER:-}" || -n "${MASTER_ADDR:-}" ]] || err "$f sets PEER but no MASTER_ADDR"
# the abliteration overlay (README): a host path, mounted at that path on both ranks. A Python
# profile's /models/... container path is not one, and leaves the profile to the Python engine.
ablit=${DSV41_ABLIT_WOB:-}
if [[ -n "$ablit" ]]; then
    [[ -f "$ablit" ]] || err "DSV41_ABLIT_WOB=$ablit is not a file on this box (the Rust engine reads the host path)"
    [[ -z "${PEER:-}" ]] || ssh -n "$PEER" "test -f '$ablit'" || err "DSV41_ABLIT_WOB=$ablit is not a file on $PEER"
fi
# the routing trace the history blends with, read by rank 0 only: from the checkout, mounted on
# rank 0 alone, so a pulled trace needs no image rebuild and the worker gets no directory for it
trace=${RUST_TRACE:-results/trace-union-1017/stats/coverage.json}
[[ $trace == /* ]] || trace="$ROOT/$trace"
[[ -f "$trace" ]] || err "RUST_TRACE=$trace is not a file on this box"
[[ $check == 1 ]] && exit 0

lanes=${RUST_LANES:-1}
args=(--resident --graphs --model-dir "$MODEL_DIR" --served-model-name "${SERVED_MODEL_NAME:-deepseek}"
      --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --max-seq "${MAX_SEQ:-32768}"
      --lanes "$lanes" --vision "${DSV41_VISION:-1}"
      --adapt-db "$db" --trace "$trace"
      --budget "${RUST_BUDGET:-10000}" --adapt-sensitivity "${DSV41_ADAPT_SENSITIVITY:-high}"
      --adapt-prior "${DSV41_ADAPT_PRIOR:-4}" --adapt-decode-tokens "${DSV41_ADAPT_DECODE_TOKENS:-600}"
      --adapt-probe "${DSV41_PROBE_PREFILL:-1}"
      --prefix-cache "${DSV41_PREFIX_CACHE:-1}" --prefix-snapshots "${DSV41_PREFIX_SNAPSHOTS:-16}"
      --copy-draft "${RUST_COPY_DRAFT:-1}" --swa-replay "${DSV41_SWA_REPLAY:-1}")
[[ -n "${RUST_KV_TOKENS:-}" ]] && args+=(--kv-tokens "$RUST_KV_TOKENS")
if [[ "${SPEC:-1}" == 0 ]]; then args+=(--depth plain); else args+=(--depth "${RUST_DEPTH:-confidence}"); fi
if [[ "${DSV41_HOT_READS:-1}" == 1 && "${DSV41_HOT_ASYNC:-1}" == 1 ]]; then
    args+=(--hot-ring "${DSV41_HOT_RING:-128}")
else
    args+=(--hot-ring 0)
fi
# DSV41_PF_LOAD=TH: prefill loads (tidelm-engine pfload.rs): in a prompt's eager steps, a backbone
# layer's missing experts with TH tokens' worth of the step's routing read into DSV41_PF_LOAD_SLOTS
# scratch slots (32, out of RUST_BUDGET) before it routes. Unset: the server's default, 4; 0: off
[[ -n "${DSV41_PF_LOAD:-}" ]] && args+=(--pf-load "$DSV41_PF_LOAD")
[[ -n "${DSV41_PF_LOAD_SLOTS:-}" ]] && args+=(--pf-load-slots "$DSV41_PF_LOAD_SLOTS")
if [[ "${DSV41_PREFIX_DISK:-1}" == 1 ]]; then
    args+=(--prefix-disk "${RUST_PREFIX_DIR:-$STATE/prefix-cache}" --prefix-disk-gb "${DSV41_PREFIX_DISK_GB:-20}"
           --prefix-disk-interval "${DSV41_PREFIX_DISK_MIN_INTERVAL_S:-300}" --prefix-disk-dedup "${DSV41_PREFIX_DISK_DEDUP:-1}")
    rw+=("${RUST_PREFIX_DIR:-$STATE/prefix-cache}")
fi
ro+=("$MODEL_DIR") rw+=("$(dirname "$db")")

# what both ranks must run with (the boot guard compares it): RoCE, hot reads, packed KV
envs=(NCCL_PROTO=Simple TIDELM_PACKED_KV="${DSV41_PACKED_KV:-1}" TIDELM_HOT_MIN="${DSV41_HOT_MIN:-0.3}"
      TIDELM_HOT_MAX="${DSV41_HOT_MAX:-2}")
for v in NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_ADDR_FAMILY NCCL_IB_ADDR_RANGE NCCL_IB_ROCE_VERSION_NUM \
         NCCL_IB_MERGE_NICS NCCL_CROSS_NIC; do
    [[ -n "${!v:-}" ]] && envs+=("$v=${!v}")
done
[[ -n "${RUST_EXPERT_TOPP:-}" ]] && envs+=(TIDELM_EXPERT_TOPP="$RUST_EXPERT_TOPP")
# both ranks hash it into the boot guard and refuse to pair over different files
[[ -n "$ablit" ]] && { envs+=(TIDELM_ABLIT_WOB="$ablit"); ro+=("$(dirname "$ablit")"); }
guard=${KEEP_FREE_GB:-6}

pair=()
if [[ -n "${PEER:-}" ]]; then
    pair=(--world 2 --addr "$MASTER_ADDR:${MASTER_PORT:-29960}")
    # the history on both boxes
    ssh "$PEER" "mkdir -p '$(dirname "$db")'"
    ssh "$PEER" "test -f '$db'" || scp -q "$db" "$PEER:$db"
fi
fi   # the model

# ---------------------------------------------------------------------------------------
# Both models: rank 0 here and rank 1 on PEER, each in a container of the serving image, as the
# calling user, with every path the arguments name mounted at that path.
# ---------------------------------------------------------------------------------------
# RUST_ARGS: more tidelm-server arguments for both ranks (development: --bench-width, A/B flags)
[[ -n "${RUST_ARGS:-}" ]] && read -ra extra <<< "$RUST_ARGS" && args+=("${extra[@]}")
IMAGE=${IMAGE:-${GLM_IMAGE:-tidelm:local}}
img=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null) \
    || err "no image $IMAGE on this box: scripts/tide.sh build $f builds it and ships it to the worker"
bin=() peer_bin=() envf=()
if [[ -n "${RUST_BIN:-}" ]]; then
    RUST_BIN=$(realpath "$RUST_BIN")
    [[ -x "$RUST_BIN" ]] || err "RUST_BIN=$RUST_BIN is not an executable"
    # a host build's rpath names ~/.local/nccl, which the container does not have
    bin=(-v "$RUST_BIN:/usr/local/bin/tidelm-server:ro")
    peer_bin=(-v "$HOME/tidelm-rust-bin/tidelm-server:/usr/local/bin/tidelm-server:ro")
    envf=(-e LD_LIBRARY_PATH=/opt/nccl/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
else
    want=$("$ROOT/scripts/code_digest.sh" --rust "$ROOT")
    have=$(docker image inspect -f '{{index .Config.Labels "tidelm.rust_sha"}}' "$IMAGE")
    [[ "$have" == "$want" ]] || err "$IMAGE's Rust engine was built from other sources than this checkout \
(image $have, checkout $want): scripts/tide.sh build $f rebuilds and ships it"
fi
# TIDELM_MEM_LOG_MB: log every allocation of at least that many MB made after launch (default 8);
# TIDELM_GRAPH_CACHE: how many step graphs the engine keeps (default 128, ~4-8 MB each);
# TIDELM_STEP_SPLIT: a line per request splitting its decode step's time;
# TIDELM_GLM_WIDE_DECODE_FROM: GLM, the position from which a 17-33-row verify runs the decode path
# instead of a prefill chunk (default 32768); TIDELM_GLM_ROUND_LOG: GLM, a JSON
# line a speculative round to this path (in a mounted directory) for offline gate studies;
# TIDELM_PDL=0: kernels launched without programmatic dependent launch (default on);
# TIDELM_L2_PREFETCH=0: no L2 prefetch of the next weights from a parallel graph branch (default on);
# TIDELM_GLM_EVICT_FIRST=0: GLM's decode weights read without the L2 evict-first policy (default on)
# TIDELM_GLM_MLA_HALF=0: GLM decode attention's split partials in fp32 (default fp16);
# TIDELM_GLM_INDEX_SIDE=0: GLM, the indexer chain of a decode pass on the main stream (default beside q_b)
# TIDELM_GLM_FAT=0: GLM, prefill's routed experts through the smem tile instead of the fat tile (same bits)
# TIDELM_GLM_HOT_ORACLE=PATH,MIN: GLM debug (--bench-nll), an earlier run's trace's next-pass misses >= MIN
# read first - what rescuing the heavy misses is worth (adapt.rs HotOracle)
# TIDELM_FLASH_HC_FUSED=0: GLM-5.3-Flash, a decode pass's mHC sites as seven launches each instead of two (same bits)
# TIDELM_FLASH_PF=0: GLM-5.3-Flash, no L2 prefetch of o_proj / the shared gate | up in a KDA layer's idle windows
# TIDELM_GLM_STAGE_LOG=1: GLM, a line a forward counting the stagings that found the last one's copies still queued
# TIDELM_GLM_HOT_TRACE: GLM, rank 0 appends every decode pass's routing table and async hot reads to
# this path (in a mounted directory), for tools/glm_hot_sim.py
for v in TIDELM_MEM_LOG_MB TIDELM_GRAPH_CACHE TIDELM_STEP_SPLIT TIDELM_GLM_WIDE_DECODE_FROM TIDELM_GLM_ROUND_LOG TIDELM_PDL \
         TIDELM_L2_PREFETCH TIDELM_GLM_EVICT_FIRST TIDELM_GLM_MLA_HALF TIDELM_GLM_INDEX_SIDE TIDELM_GLM_FAT TIDELM_GLM_HOT_TRACE TIDELM_GLM_VERIFY_PLAN TIDELM_GLM_ACT_PLAN TIDELM_GLM_PREFILL_CHECK TIDELM_GLM_HOT_ORACLE TIDELM_FLASH_HC_FUSED TIDELM_FLASH_PF TIDELM_FLASH_PF_O TIDELM_FLASH_PF_SH TIDELM_GLM_STAGE_LOG TIDELM_GLM_DOORBELL TIDELM_DS_HEAD_FP8 TIDELM_DS_HC_FUSED; do [[ -n "${!v:-}" ]] && envs+=("$v=${!v}"); done
for e in "${envs[@]}"; do envf+=(-e "$e"); done
vols=() seen=" "
for p in "${rw[@]}"; do [[ $seen == *" $p "* ]] && continue; seen+="$p "; vols+=(-v "$p:$p"); done
for p in "${ro[@]}"; do [[ $seen == *" $p "* ]] && continue; seen+="$p "; vols+=(-v "$p:$p:ro"); done
mkdir -p "${rw[@]}"   # docker would create a missing one as root
r0vols=()   # rank 0's alone: the DS routing trace (above)
[[ -n "${trace:-}" && $seen != *" $(dirname "$trace") "* ]] && r0vols=(-v "$(dirname "$trace"):$(dirname "$trace"):ro")
dflags=(-d --network host --gpus all --device /dev/infiniband --cap-add IPC_LOCK --ipc host
        --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=65536
        --entrypoint /app/scripts/memguard.sh)
if [[ -n "${PEER:-}" ]]; then
    peer_img=$(ssh "$PEER" "docker image inspect -f '{{.Id}}' '$IMAGE'" 2>/dev/null) || peer_img="none"
    [[ "$peer_img" == "$img" ]] || err "the worker's $IMAGE ($peer_img) is not this box's ($img): \
scripts/tide.sh build $f ships it"
    ssh "$PEER" "mkdir -p $(printf '%q ' "${rw[@]}") ~/tidelm-rust-bin"
    [[ -n "${RUST_BIN:-}" ]] && rsync -a "$RUST_BIN" "$PEER:tidelm-rust-bin/tidelm-server"
fi

rank0=("${pair[@]}")
[[ -n "${PEER:-}" ]] && rank0+=(--rank 0)
# API_KEY: the key clients must send (Authorization: Bearer <key> or x-api-key: <key>; several,
# comma-separated); unset or empty, the server answers anyone. Handed to rank 0 (the HTTP server)
# by name, so the value is on no command line.
keyf=()
if [[ -n "${API_KEY:-}" ]]; then export TIDELM_API_KEY="$API_KEY"; keyf=(-e TIDELM_API_KEY); fi
# DSV41_DREAM=1 (either model, opt-in): rank 0 appends every finished chat completion, with its
# exact prompt and answer ids, to DSV41_DREAM_DIR/conversations/YYYY-MM-DD.jsonl for dreaming
# (rust/crates/tidelm-server/src/convlog.rs). DSV41_DREAM_DIR is a host path, default
# ~/models/dream, where dream/extract_facts.py reads. Unset: nothing is logged.
dreamf=()
if [[ "${DSV41_DREAM:-0}" == 1 ]]; then
    ddir="${DSV41_DREAM_DIR:-$HOME/models/dream}"
    mkdir -p "$ddir/conversations" && chmod 700 "$ddir/conversations"
    dreamf=(-e DSV41_DREAM=1 -e DSV41_DREAM_DIR="$ddir" -v "$ddir:$ddir")
fi
docker rm -f tidelm-rank0 > /dev/null 2>&1 || true
docker run "${dflags[@]}" --name tidelm-rank0 --user "$(id -u):$(id -g)" -e HOME="$HOME" \
    --health-cmd "curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1" --health-interval 30s \
    --health-start-period 10m "${vols[@]}" "${r0vols[@]}" "${envf[@]}" "${keyf[@]}" "${dreamf[@]}" "${bin[@]}" \
    "$IMAGE" "$guard" tidelm-server "${args[@]}" "${rank0[@]}" > /dev/null
if [[ -n "${PEER:-}" ]]; then
    ssh -n "$PEER" "docker rm -f tidelm-rank1 > /dev/null 2>&1; docker run $(printf '%q ' "${dflags[@]}") \
        --name tidelm-rank1 --user \$(id -u):\$(id -g) -e HOME=\$HOME --no-healthcheck \
        $(printf '%q ' "${vols[@]}" "${envf[@]}" "${peer_bin[@]}" "$IMAGE" "$guard" tidelm-server "${args[@]}" "${pair[@]}") \
        --rank 1 > /dev/null"
fi
if [[ "${RUST_ARGS:-}" == *--bench* ]]; then
    # a bench drives the pair and exits (no HTTP server, no "serving" line): wait for rank 0's
    # pass, then show its log instead of the health probe below
    while [[ $(docker inspect -f '{{.State.Running}}' tidelm-rank0 2>/dev/null) != false ]]; do sleep 2; done
    docker logs tidelm-rank0 2>&1
    exit 0
fi
running() { [[ $(docker inspect -f '{{.State.Running}}' tidelm-rank0 2>/dev/null) == true ]]; }
for _ in $(seq 600); do
    log=$(docker logs tidelm-rank0 2>&1)
    grep -q "serving" <<< "$log" && break
    if grep -qiE "error|panicked|GUARD" <<< "$log" || ! running; then
        tail -20 <<< "$log" >&2
        [[ -n "${PEER:-}" ]] && ssh "$PEER" 'docker logs --tail 10 tidelm-rank1 2>&1' | sed 's/^/rank 1: /' >&2
        err "the Rust server did not come up (docker logs tidelm-rank0)"
    fi
    sleep 1
done
grep -q "serving" <<< "$log" || err "the Rust server is still not up after 600 s (docker logs tidelm-rank0)"
grep -E "engine up" <<< "$log"
echo "--- logs: scripts/tide.sh logs -f${PEER:+   (--rank 1 for the worker)}"
