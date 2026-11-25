# Changelog

What a version means here: this repository is not a library and nothing imports it. What
you depend on is **the defaults the recipe ships and the measurements taken on them**, so
a release is a measurement epoch — the configuration as it stood, and the figures that
belong to it.

- **MAJOR** — the measurement basis changes (different hardware, model or checkpoint).
- **MINOR** — a shipped default changes, or the recipe gains a capability. Your numbers move.
- **PATCH** — documentation, corrections, tooling. Your numbers do not move.

`./run.sh` and the container print the version they were launched from, and the image is
tagged with it: `ghcr.io/<owner>/tidelm:<version>`. A `-wip` version means
exactly what it says: the defaults are not settled and the measurements are incomplete.

## Unreleased

- **Must-rescue, on by default** (`GLM_HOT_MUST=0.3`, GLM engine): in a decode pass every missed pick
  with at least 0.3 of its row's routed weight is read before its layer's MoE, with no budget
  (`GLM_HOT_RESCUE` reads two a pass), into the prefill loads' 32 scratch slots, and kept over a victim
  after. bit280, serving settings, six texts switching topic mid-answer, one boot an arm (boots are
  deterministic): off, the error rate goes 27% -> 77% / 71% / 44% / 33% at 0-8 / 8-16 / 16-32 / 32-64
  tokens after the switch and back by 64; at 0.3, tokens 8-32 -8.3 points [-13.2, -3.5] (NLL -0.16),
  0-64 -4.4 [-7.3, -1.3], 64-256 -1.6; 0.4 / 0.5 / 0.6 cut less (-2.9 / -0.5 / -0.5 over 0-64) and
  cost 1.3-1.9 points before the switch, which 0.3 does not. Steady texts unchanged (NLL within
  +-0.004); 2.0 must reads a pass after switches, 1.3 on steady text; bench time 224 s against 221
  (switches), 187 against 187 (steady). Decode tok/s with `bench/bench.py` not measured. The GLM
  bench gained topic switches (`{"then": TEXT, "cut": N}` lines, a per-line `"skip"`, each dumped
  token's position from the switch).
- **Prefill loads in every engine, on by default** (`DSV41_PF_LOAD=4` on DeepSeek, new in
  `rust/crates/tidelm-engine/src/pfload.rs`; `GLM_PF_LOAD=4` now on Inkling 2 and GLM-5.3-Flash too).
  DeepSeek: in a prompt's eager steps each backbone layer routes exactly first; its heavy missing
  experts are read into 32 scratch slots past the hot-read ring (taken out of `RUST_BUDGET`), or
  routed to their ring slot when the ring holds them, and none are loaded in the adaptation probe's
  steps. The DeepSeek server gained `--bench-nll` (and `--bench-nll-ab pfload`) for the A/B. Same
  protocol as GLM-5.3's below: Inkling 2 NLL 1.6564 -> 1.6596 (paired +0.003 [-0.019, +0.026]) for
  21% more prefill, DeepSeek 1.5771 -> 1.5885 (+0.011 [-0.011, +0.033]) for 7%, in both some texts
  better (Japanese, history) and others worse (Chinese physics, biology; chemistry on Inkling): on
  there by the author's choice, not a measured gain. GLM-5.3-Flash at TP=1 gained as GLM-5.3 did:
  1.8129 -> 1.7374 (-0.076 [-0.102, -0.049]) for 23% more prefill. With every expert resident
  (GLM-5.3-Flash at TP=2, a DeepSeek boot without `--budget`) they turn themselves off.
- **GLM-5.3 prefill loads, on by default** (`GLM_PF_LOAD=4`, `GLM_PF_LOAD_SLOTS=32`;
  `rust/crates/tidelm-glm/src/pfload.rs`): per MoE layer and prefill sub-chunk, the missing experts
  carrying at least 4 tokens' worth of the chunk's routing are read into 32 scratch slots before the
  layer's MoE and computed exactly, not on substitutes. One boot, `--bench-nll-ab pfload`, `bit280`, ten
  3,584-token prompts far from the routing history, the 512 tokens after each scored, adaptation and
  hot reads off: the prompts' routing weight on substitutes ~30% -> ~5%, NLL 1.6562 -> 1.5876 (paired
  -0.069, 95% [-0.102, -0.038]; code and maths unchanged, chemistry +0.09 on one text), prefill ~10%
  slower (~1.5 s a 3.5K prompt). The scratch comes out of `GLM_SLOTS`: 13,226 residents on `bit280`
  against 13,264. Off for GLM-5.3-Flash and Inkling 2, where it has not run; `GLM_PF_LOAD=0` turns it
  off. The README's first-token times were taken without it and have not been re-measured.
- **GLM-5.3 serves exlr8 `bit322`** (`configs/glm53-exlr8-bit322.env.example`, replacing
  `glm53-exlr8-home`): release 0.6 of `kindlingai/glm-5.3-exlr8-k2-k3-k4` re-encoded every expert in the
  mul1 codebook and removed `home`; 0.7's `bit322` (3.22 bpw) holds 11,543 experts at `GLM_SLOTS=12400`
  and decodes prose 20.35 / code 25.36 tok/s, 8K first token 17.09 s (`home`: 20.38 / 23.91, 17.18 s;
  `results/rust-glm53-exlr8-bit322-20261118`). Held-out NLL at fixed residents 1.907, against 1.855 for
  the old `bit260` with 2,800 more residents (docs/exlr8.md).
- **GLM-5.3 exlr8 `bit280`, the alternative** (`configs/glm53-exlr8-bit280.env.example`): 2.80 bpw
  from the same 0.7 release and dense directory as `bit322`, one more fetch and pack beside it. It holds
  13,264 experts at `GLM_SLOTS=12400` (`bit322` 11,543), held-out NLL at fixed residents 1.890 against
  1.907 (paired 95% [-0.029, -0.006]; that test favours residency), the release's KL with every expert
  loaded higher (0.086 against 0.058), prose 22.06 / code 27.65 tok/s against 20.35 / 25.36 on
  `bench/bench.py` (8K first token 17.09 s for both; `results/rust-glm53-exlr8-bit280-20261121`), hard
  to tell apart in use. `bit322` stays the default (docs/exlr8.md, `bit280`).
- **`GLM_HOT_RESCUE` 0.4 -> 0.3 in the GLM-5.3 examples** (exlr8 `bit322` and EXL3): on `bit322` it
  rescues 0.6-1.0 picks a pass for ~0.15 and `bench/bench.py` stays within noise. Its NLL A/B is still
  owed. Inkling-2-Small's example too, from serving with it (not measured there), and GLM-5.3-Flash's on
  one Spark: a same-build A/B gave 0.4 / 0.3 prose 21.86 / 22.01, code 26.64 / 26.62 tok/s, 8K first token
  12.11 / 12.00 s, with 4-5x the rescues.
- **exlr8's mul1 codebook**: kernel codebooks 5 and 6 (mul1 rounded to E4M3, exactly or in two
  instructions), the pack's `mul1-e4m3`, the dense directory's `.mul1_e4m3` marker; the tools read a
  trellis tensor's codebook from its name. Checked against the publisher's loader, and the kernels
  against the reference on a pack record (2.1e-4).
- **The expert map shows why experts move**: the engine keeps its recent residency events (a read
  after a miss with the miss's share of the token's routing, an inline rescue, a load by the routing
  history, a preload, and whose slot each took) and `/v1/expert-map` sends them; the page replays them,
  lights the cells behind a number when it is hovered or clicked, and tells a cell's last event in its
  tooltip. `/v1/expert-map` is open without the API key, like the page.
- **The expert map draws every decoded token's routing** (GLM-5.3, GLM-5.3-Flash, Inkling-2-Small):
  `/v1/expert-map` sends each token's top-k picks a layer with their shares and misses, copied from the
  async hot reads' table the decode pass already brings to the host, and takes `since` / `events_since`
  / `demand=0` so the page polls five times a second at ~40 KB. A route's token text goes only to a
  request with the API key. The page is a new design: each layer a section of a brain-like volume
  (WebGL; a grid view too), routes climbing it, the links many tokens share kept as fibres, loads and
  reads lighting their cells, a key that traces each kind, an observation log, a focal-plane gauge.
  Under 70 tokens a second plus a 2,000-expert preload, a frame costs 1.5 ms of CPU in the section
  (8.7 ms in the grid) in headless Chromium, where the first 2D canvas version took 67 ms.
- Logs name the serving family: `[inkling]` / `[flash]` boot lines and "request N, Inkling 2:" where
  they said `[glm]` and GLM for every family.

## 0.6.0 — 2026-11-17: the first release

The first tagged version of TideLM, and the first whose numbers are a release's rather than work in
progress. (The `-wip` versions below were never tagged; 0.6.0 follows on from them.) What it is: adaptive
expert residency on one or two DGX Sparks - the experts your traffic uses kept in memory, learned from the
router's own demand while it serves, the misses that matter read from NVMe as decoding goes on - in a Rust
engine (`rust/`, the default; the Python engine stays behind `TIDE_ENGINE=python`), for four models and
five profiles (`configs/`, `scripts/tide.sh start <profile>`). Measured with `bench/bench.py` as the
README states it (medians of three runs after a warmup, 1,024 tokens at temperature 0.6), each on the
build of its day:

| profile | Sparks | resident | context | prose | code | 8K prompt, first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ds41-mxfp4` (DeepSeek-V4.1-Flash-1017, MXFP4) | 2 | 10,000 / 15,360 | 1M (2 lanes) | 33.5 tok/s | 51.8 tok/s | 4.3 s |
| `glm53-exlr8-home` (GLM-5.3, exlr8 `home` 3.25 bpw) | 2 | 11,430 / 19,200 | 320K (2 lanes) | 20.4 tok/s | 23.9 tok/s | 17.2 s |
| `glm53-flash-40-tp1` (GLM-5.3-Flash, EXL3 4 bpw) | 1 | 7,282 / 12,096 | 320K (2 lanes) | 22.1 tok/s | 26.4 tok/s | 12.1 s |
| `glm53-flash-40-tp2` (GLM-5.3-Flash, EXL3 4 bpw) | 2 | 12,096 / 12,096 | 1M (2 lanes) | 36.8 tok/s | 46.6 tok/s | 7.6 s |
| `inkling2-small-40-tp2` (Inkling-2-Small, EXL3 4 bpw) | 2 | 11,865 / 18,432 | 768K (3 lanes) | 29.4 tok/s | 42.3 tok/s | 7.6 s |

Inkling-2-Small's row was measured at a 512K context with 11,967 experts resident (2026-11-16); the
profile has served 768K with 102 fewer since 2026-11-17.

Around the residency: each model's own drafter for speculative decoding (DeepSeek's DSpark heads,
GLM's MTP layer, Inkling's DSpark drafter); prompt caching in RAM and on disk; FP8 KV caches; paged
context caches the lanes share; image input (DeepSeek, GLM-5.3-Flash on one Spark, Inkling-2-Small);
tool calls, thinking and reasoning effort through an OpenAI-compatible API and an Anthropic route for
Claude Code; a live expert map (`/expert-map`). Setup: `tools/exlr8_fetch.py`, `tools/hf_mirror.py` and
`scripts/inkling2-setup.sh` fetch and lay out each model's weights; the routing seeds in `profiles/` give
a fresh install a starting history. The per-profile measurements, and every one that said no, are in
`results/`, `docs/` and the commit history.

## 0.2.0-wip — 2026-10-18: TideLM

**Work in progress, not a release.** The DeepSeek V4.1 engine and the GLM-5.3 engine forked from
it are one repository and one image, named TideLM, with three starting profiles in `configs/`
and one launcher (`scripts/tide-up.sh <profile>`, `scripts/tide-down.sh`). Measured on
2026-10-18 with `bench/bench.py`, each profile as shipped ([results](bench/results/2026-10-18/)):

| profile | prose | code | ~8,200-token prompt to first token |
| --- | ---: | ---: | ---: |
| `ds41-mxfp4` (DeepSeek-V4.1-Flash-1017) | 25.9 tok/s | 42.8 tok/s | 11.8 s |
| `glm53-mxfp4` (GLM-5.3, AMD Quark MXFP4) | 12.0 tok/s | 14.9 tok/s | 24.7 s |
| `glm53-exl3` (GLM-5.3, EXL3 3.0 bpw) | 13.6 tok/s | 18.2 tok/s | 19.5 s |

2026-10-20, GLM-5.3 EXL3 profile: the FP8 latent cache at 256K again (the FP4/FP8 mix hurt the
model's recall of its context in use); prefill 8K 18.9 -> ~17 s from a BF16 o_proj reduce
(`GLM_PREFILL_REDUCE=bf16`), the first chunk's attention walking only the causal prefix
(`GLM_DENSE_CAUSAL=1`), 4,096-row chunks with an EXL3 prefill kernel that decodes each expert once
a 64-row block (`GLM_CHUNK=4096`, `GLM_EXL3_PREFILL=smem:4x1x8x2`); q_a and kv_a as one FP8
projection (bit-identical, ~1 ms a decode round); the two-pass prefill skipped when the first pass
missed under 8% (`GLM_PREFILL_TWO_PASS_MISS`). Measured and rejected: a listed draft vocabulary for
the MTP head (docs/gotchas.md).

Changes since 0.1.0-wip that move numbers: async hot reads on DeepSeek (`DSV41_HOT_ASYNC`, ring
of 128; no measured decode cost, -0.007 / -0.138 nats held-out loss code / prose); urgent decode
adaptation removed (`DSV41_ADAPT_URGENT=1` refuses to boot). Renamed: the GLM engine's
`MUSE_*` settings are `GLM_*`. Removed as rejected: static topic profiles, prefill replicas, the
prefill EP overlap. Not yet repeated on a second day.

## 0.1.0-wip — 2026-09-10

**Work in progress, not a release.** The recipe serves, and the numbers it served at are
in [`RESULTS.md`](RESULTS.md), but the benchmark sweep is one row long, the container has
never been run, and nothing here has been repeated on a second day. This entry records
what exists on the day the engine first served and the container/documentation
scaffolding was added, so that the first real release has something to be a delta from.

Box: one DGX Spark class machine — NVIDIA GB10, `sm_121a`, 128 GB unified memory
(~121 GiB visible), 20 cores, one local NVMe — Ubuntu 24.04 / DGX OS, CUDA 13.

### What works

- **Phase 0 is complete.** Checkpoint layout, architecture notes and the public landscape
  survey in [`NOTES.md`](NOTES.md); the expert-routing tracer (`tools/expert_trace.py`,
  layer-streaming and resumable), the Engram row fetcher (`tools/engram_rows.py`,
  multipart HTTP ranges against the two 101 GB shards), the corpus builder and the
  coverage/LRU analysis (`tools/expert_stats.py`).
- **The full 40-layer routing histogram** over 10,760 teacher-forced tokens, in
  `results/trace-full-20260910/`. At ~4,500 resident experts (84.6 GB): 0.780 static
  coverage, 0.875 LRU hit per token, 0.796 per 6-token block.
- **The teacher-forced check of the pure-torch port**, all 40 layers plus the head: coding
  NLL 2.15 / top-1 63.8%, general NLL 3.41 / top-1 47.4%. A broken port would sit near 10%.
- **The engine runs.** `engine/` loads the real checkpoint and produces coherent greedy
  text: the arena + LRU + transient ring over `O_DIRECT` NVMe streaming
  (`engine/experts.py`), the chunked-prefill/decode-block model with caches
  (`engine/model.py`), Engram rows at serve time (`engine/engram.py`), and the generation
  loop with DSpark drafting and verification (`engine/v41_engine.py`).
- **The Triton FP4 grouped-MoE kernel** (`tools/fp4_moe.py`): 193–197 GB/s effective at
  decode sizes on GB10, relative error 4.4e-3 against the dequantised reference.
- **Chunk invariance.** `engine/model.py` is bit-exact under every chunking tested for
  sequences ≤ 512 tokens, including cache rollback after a 6-token speculative block.
- **The OpenAI-compatible server** (`server/app.py`, standard library only) with the
  thinking/effort mapping, `reasoning_content` streaming, DSML tool-call parsing and
  `x_engine_stats` on every response; 15 end-to-end tests against the mock engine.
- **The launcher and the harness**: `start.sh` / `stop.sh` with port and memory guards,
  `bench/bench.py` with the `x_engine_stats` medians.

### Added in this entry

- `Dockerfile` — arm64, `nvidia/cuda:13.0.2-devel-ubuntu24.04`, torch 2.13.0+cu130 from
  the PyTorch cu130 aarch64 index (which is also where the matching `triton` comes from),
  plus transformers / tokenizers / safetensors / numpy / sympy / huggingface_hub. No
  compile step: the only kernel is JIT-compiled on the box. The devel base rather than
  `-runtime` because Triton needs a `ptxas` that knows `sm_121a`, and
  `TRITON_PTXAS_PATH` points at the toolkit's.
- `compose.yaml` — loopback-only `127.0.0.1:8000`, `./models:/models` and
  `./results:/app/results`, `.env` pass-through, `ipc: host`, `memlock` unlimited, all
  GPUs, and `restart: on-failure:1` so a failing load can never loop the box.
- `run.sh` — `setup` / `serve` / `logs` / `stop` / `shell` / `bench` / `config`, reading
  the same `.env` as `start.sh`.
- `scripts/entrypoint.sh` — the container's `start.sh`: the same env knobs as
  `env.example`, the `MemAvailable` guard, and auto-discovery of the newest
  `results/trace-*/stats/coverage.json` to rank the warm start.
- `scripts/download-model.sh` — resumable `snapshot_download` of
  `deepseek-ai/DeepSeek-V4.1-Flash`, with the 510 GB warning and a free-space check.
- `.github/workflows/image.yml` — build and push to GHCR on `v*` tags and on demand,
  `ubuntu-24.04-arm`, `docker/build-push-action`, GHA cache.
- `.dockerignore`, `VERSION`, `docs/` (install, architecture, openai-api, benchmarking,
  gotchas), this file and `CREDITS.md`.

### Known not to work

Everything in [`LIMITATIONS.md`](LIMITATIONS.md). The short version: the container image
has never been built or run; decode is NVMe-bound at 2.6–2.7 tok/s and nothing overlaps the
expert reads with compute; bit-exactness stops at 512 tokens; long context, concurrency and
model quality beyond teacher forcing are all unmeasured; and one benchmark row is not a
benchmark.

### Measured on it

Everything in [`RESULTS.md`](RESULTS.md), all of it on 2026-09-10 on one GB10 box with the
pool to itself. The headline row, at a 73.8 GB arena (3,926 slots, 25.6 % of the routed
experts) on the `code` workload with DSpark on and thinking off:

| load to `/health` | TTFT (62-token prompt) | decode | acceptance | expert hit rate | NVMe per token |
|---|---|---|---|---|---|
| ~90 s | 11.05 s | 2.68 tok/s | 3.03 | 0.830 | 0.92 GB |

Plus the load breakdown (§1), the teacher-forced agreement with the pure-torch port (§2,
within 0.03 nats), the DSpark spec-on/spec-off A/B (§3, greedy output token-for-token
identical), and the two performance bugs the A/Bs caught (§5).

**Benchmarks are work in progress.** One workload row (`code`) exists. `prose`, both
one-shot generations and every thinking-on run were stopped before they produced a number,
so there is no measured long generation and no thinking-mode figure in this repo at all.
The earlier bring-up figures in `NOTES.md` taken on a 20 GB debug arena (6.9 % of the
routed experts) are a measurement of that arena, not of the recipe — do not quote them.

## 0.4.0-wip — 2026-09-12

**A configuration that writes whole files and whole stories.** v0.3.0-wip shipped a default that
scored better on teacher-forced loss and degenerated in free generation; this tag replaces the metric
that allowed it, rebuilds the expert keep-set on a corpus that contains the workloads, and fixes a
real routing bug in the graphed decode path.

### Fixed
- `engine/fastdecode.py`: the router gate runs in fp32, as `Model.moe` does. In bf16 it selected
  different experts for 11-31 % of tokens (RESULTS 4.4).
- `DSV41_FUSED_ATTN` now defaults to 0; the kernel measurably degrades agreement with the reference.
- The expert keep-set is ranked on `results/trace-union` (web, code, configuration, technical prose
  and narrative fiction; 190 sequences, 36,250 tokens) instead of a 50-document Python-only corpus.

### Added
- `corpus/trace_corpus_v2.jsonl`, `corpus/trace_corpus_v3.jsonl` and their sources under
  `corpus/sources/web` and `corpus/sources/prose`.
- Per-category histograms in `coverage.json`, so a keep-set can be built without the raw trace.
- `presence_penalty` / `frequency_penalty` per request and `DSV41_NO_REPEAT_NGRAM`, all defaulting
  to 0 — a frequency penalty fixes prose repetition and corrupts CSS, so none of them ships on.
- `engine/test_spec_lossless.py`; grammar-constrained DSML tool calls via xgrammar
  (`server/tool_grammar.py`, `DSV41_TOOL_GRAMMAR=1`, off by default).
- The engine refuses to start when host memory cannot hold the arena instead of squeezing.

### Changed
- Shipped defaults: `PRUNE_KEEP=0.44 EXPERT_FORMAT=cb3 ARENA_GB=98 TRANSIENT_SLOTS=8 KEEP_FREE_GB=6`
  with the union trace. 44.1 % of routed experts resident, hit rate 1.0.

### Measured on it
17-37 tok/s across nine workloads, prefill 337 tok/s on a 5,014-token prompt, every case passing a
900-2,000-token generation gate with structural checks (RESULTS.md v0.4.0-wip).

## 0.3.0-wip — 2026-09-11

**The shipped default changes: keep 40 % of the routed experts, all resident in the 3-bit CB3
format.** Decode 16.6 → 19.0 tok/s and held-out loss −0.03 (code) / −0.17 (prose) nats against
the 0.2.0-wip default, on the same box (RESULTS.md v0.3.0-wip).

### Added
- `EXPERT_FORMAT=cb3` / `--expert-format cb3`: the resident arena holds 3-bit per-row codebook
  experts (`tools/cb3.py`, 14.45 MB each), packed on the GPU at warm start from the FP4 shards;
  decode runs the CB3 v3 Triton kernel (`tools/cb3_moe.py`, 182 GB/s of expert bytes, 0.79x the
  FP4 kernel's time per expert); prefill unpacks to FP4 codes and runs the FP4 kernel. Unit test
  `tools/test_cb3_moe.py`.
- `tools/fp8_linear.py::fp8_grouped_linear`: the `wo_a` projection runs from its stored FP8
  (`DSV41_WOA_FP8=0` restores the bf16 einsum).
- `tools/decode_attn.py`: fused decode attention (bf16 keys, fp32 softmax with the sink, two KV
  segments without a copy; `DSV41_FUSED_ATTN=0` restores the fp32 torch path).
- `tools/fp32_skinny.py`: split-K fp32 kernel for the Hyper-Connection mixing GEMMs
  (`DSV41_HC_KERNEL=0` restores `F.linear`).
- `--prune-select global` / `PRUNE_SELECT`: cross-layer keep-set ranking; measured worse than
  uniform on the held-out corpus (NOTES.md 2026-09-11 10:00) and left as a documented option.
- CUDA graphs per step segmented at the Engram layers (`DSV41_GRAPH_SEGMENTS=0` restores per-layer
  graphs; no measurable gain either way), pinned Engram staging (`DSV41_ENGRAM_PINNED=1`, off).
- LM head and DSpark Markov head loaded in their stored bf16 (`DSV41_HEAD_FP32=1` restores fp32).

### Changed
- Default configuration in `env.example`/`docs/install.md`: `PRUNE_KEEP=0.40 EXPERT_FORMAT=cb3`
  for a 128 GB box. Warm start is 183 s in this format (19 s for FP4).
- Verify step with everything resident: 168 → 147 ms (FP4, keep 31 %); RESULTS.md addenda 2.9-2.11.

### Measured on it
RESULTS.md v0.3.0-wip: 18.98 tok/s greedy decode, TTFT 9.81 s on a 1,806-token prompt, held-out
1.5384 / 3.2087 nats. Not measured: thinking-on in this configuration, 8k+ prompts in this
configuration, sampled A/B, the image end to end.

## 0.2.0-wip — 2026-09-11

**The model math fix and the resident pruned configuration.** Everything in 0.1.0-wip ran on a port
with a transposed Hyper-Connection residual mix; this tag fixes it and rebuilds the decode path.

### Fixed
- `tools/v41_ref.py::hc_post`: sum over the first index of `comb` (combᵀ · residual), as in the
  reference `Block.hc_post`. Teacher-forced coding loss 2.16 -> 1.37 nats; greedy output no longer
  stutters; DSpark acceptance 2.4 -> 3.75 on code. (commit bd24743, 2026-09-11 00:50)
- Transient prefill ring must hold a whole layer (>= 384) unless every routable expert is resident.

### Added
- `engine/fastdecode.py`: CUDA-graph decode path (per-layer graphs, host slot resolve between them),
  fused HC Sinkhorn Triton kernel (`engine/hc_sinkhorn.py`), bf16 head, masked fixed-length indexer.
  Verify step 436 -> 173 ms with everything resident.
- `tools/fp8_linear.py`: dense projections in stored FP8 (Triton, 1.9x bf16 GEMM at decode size);
  `v41_ref.dense()` dispatch; `DSV41_DENSE_FP8=0` restores bf16 copies.
- Pruned all-resident serving: `--prune-keep F` (router restricted to the top-F experts per layer by
  trace frequency, exactly those warm-started), `--prune-sweep` teacher-forced ladder,
  `--transient-slots`, `--keep-free-gb`, `--arena-gb` pinned sizing.
- `engine/codebook_sim.py`, `tools/cb3.py`, `tools/cb3_moe.py`: 3-bit per-row codebook expert format
  (simulation, packer, and a correct-but-slow kernel).
- `engine/diag_decode.py` (decode == prefill consistency, per layer), `engine/test_fastdecode.py`,
  `engine/profile_decode.py`, `engine/profile_fast.py`.
- Held-out corpus `corpus/heldout_corpus.jsonl` (sources in `corpus/heldout_sources/`).

### Measured (RESULTS.md §v0.2.0-wip)
keep 31 % resident: 12.9 tok/s at +0.07 / +0.19 nats; unpruned streaming 3.5 tok/s; full ladder there.

### Process
Conventions applied from this tag on: no benchmark sweeps (single decode numbers only); docs
append-only with dates and per-tag sections; credits limited to the model vendor, the author's other
Spark recipes and the toolchain.
