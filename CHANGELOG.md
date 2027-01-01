# Changelog

## v0.25 (`gfx900` / Vega 10 — Dual-MI25 Unlock & Server Speculation Wave: Nemotron-Cascade-3 Parallel `G9_RSPLIT=0,1` (`+22.0%` Decode, `+62.0–76.7%` `W=16` Verify → `205.3 tok/s` Ceiling), Gemma 4 26B-A4B Dual-MI25 `G9_RSPLIT=0,1` + Native `v_pk_fma_f16` `Q5_1` MoE + `rotor4` 512-dim KV, Qwen4 Topology-Invariant Graphed `verify_tree` (`120.79 tok/s` Hybrid Tree, `0/96` Diffs), NemoChonk Graphed Grouped-Verify (`+11.1%` MTP-3) & Adaptive `HBM_MTP` (`+26.5%`), Muse Glimmer 30B + DFlash-2 Together on 1× 16 GiB MI25 (`24.31 tok/s`, `2.38×`, `0/52` Target Host Layers), and Server-Wide Grammar Jump + Paged-KV Unification)

- **Nemotron-Cascade-3 30B-A3B Parallel Tensor-Split (`G9_RSPLIT=0,1`) & Fused `gfx900` Kernels (`src/models/nemotron-cascade3/cascade.{h,hip}`, `tools/g9-cascade3-test.cpp`, `tools/g9-info.cpp`, `tests/test_cascade3_plan.cpp`):**
  - Implemented 2/4/8-card parallel tensor-split (`G9_RSPLIT=0,1`, opt-in `G9_CASCADE_AUTO_RSPLIT=1`) across all 52 layers: 23 Mamba-2 SSM layers (exact 5-section `ssm_in` / 3-section `ssm_conv1d` sharding, zero intra-SSM comm, halved recurrent state `24.97 MB/card`), 6 Attention layers (halved `f16`/`q8_0`/`rotor4` KV preserving single-card SO(4) seeds), 23 MoE layers (64-aligned rotated TP splitting `(960, 896)` alternating across layers for `< 40 MiB` VRAM delta, static dual-card execution with zero dynamic EP imbalance), sharded LM-head (`G9_CASCADE_RS_LM=1`, `65,536` rows/card), shared zero-copy pinned host `token_embd`, `RsPool` + graphed `CommN` replay, DPP `g9_sum64`, and fused `norm_pack` (`0` VGPR spills on `cascade.hip.o`).
  - **Dual-MI25 verified (`cascade-3-Q4_K_M.gguf`, `G9_KV=rotor4`, 75 W cap, peak 59 °C):** Balanced VRAM **`12.17 / 12.13 GB`** (`1M` max ctx via `g9-info --fit`), sped up graphed plain decode **`68.67 → 83.78 tok/s` (`+22.0%`, `130` replays)** vs `G9_SPLIT=0,1` pipeline, and accelerated `verify_n` by **`+26.1%` at `K=4` (`48.86 → 38.76 ms/pass`)**, **`+55.6%` at `K=8` (`79.87 → 51.32 ms/pass`, `155.9 tok/s` ceiling)**, and **`+62.0%` at `K=16` (`137.72 → 85.00 ms/pass`, `188.2 tok/s` `rotor4`; `77.95 ms/pass` / `205.3 tok/s` `f16` = `+76.7%`)** with **`0/15` verify diffs & `0` post-commit diffs**; `test_cascade3_plan` **133,450/133,450 PASS** (ASan+UBSan).
- **Gemma 4 26B-A4B Dual-MI25 Unlock (`G9_RSPLIT=0,1`), Native `v_pk_fma_f16` `Q5_1` MoE, 512-dim Low-Bit KV & Aliased `Scratch` (`src/models/gemma4/{gemma4_config.{h,cpp},gemma4.{h,hip}}`, `tools/g9-gemma4-test.cpp`, `tests/test_gemma4_rsplit.cpp`):**
  - Unlocked Gemma 4 26B-A4B on `2× 16 GiB MI25` via `G9_RSPLIT=0,1` (auto-enabled by `G9_G4_AUTO_RSPLIT=1` when 1 card lacks VRAM): expert-ID MoE sharding (`[0..63]` / `[64..127]`) with early-exit decode kernels (`G9_G4_RS_SKIP_EXP=1`, zero HBM2 reads on remote experts), packed `[2*nt, E]` dual-branch `CommN` all-reduce + HIP decode graphs, sharded 50/50 LM-head (`G9_G4_RS_LM=1`), and accurate `Gemma4::fit_cards()`.
  - Added native `gfx900` double-rate `v_pk_fma_f16` `Q5_1` MoE kernel (`G9_G4_Q51_PK16=1`, `0` VGPR spills), 512-dim `G9_KV=q8_0`/`rotor4` (`G9_G4_KV`) global KV (`4.00×` smaller at `rotor4` w/ 4-sink + 64-recent FP16 window, `0` spills), and phase-aliased `Scratch` (`G9_G4_SCRATCH_ALIAS=1`, **`-205.7 MiB` 1-card / `-152.5 MiB/card` 2-card** on 26B-A4B).
  - **Dual-MI25 verified (`g9-gemma4-test --synthetic`, 0 VGPR spills):** **4/4 PASS (`EXIT: 0`)** — `scratch_alias` bit-exact, `q51_pk16` vs `g9_sdot4` **`cos=0.999946` (`1.000000` at `GEMM=0`), `kld=0.000000`, `top1=206/206`**, `G9_KV=q8_0` (`cos=0.999938`, `kld=0.000000`) & `rotor4` (`576 B/tok`, `cos=0.991519`, `kld=0.000001`, bit-exact checkpoints), and `G9_RSPLIT=0,1` (`lm_shard=1/0` + combined `rsplit+rotor4+pk16+alias`, `topk_exact=1`); `test_gemma4_rsplit` **9,525/9,525 PASS** (ASan+UBSan).
- **Qwen4-35B-A3B Topology-Invariant HIP-Graphed `verify_tree` (`G9_Q4_TREE_GRAPH=1`), Graphed `DFlash2::body()` (`G9_Q4_DFL_GRAPH=1`) & `qwen4_tree_runner.h` (`src/models/qwen4-35b-a3b/{dflash2.{h,hip},qwen4_{dflash,graph,qsa}.inc,qwen4_tree_runner.h}`, `src/models/qwen3.8-27b/qwen35.{h,hip}`, `tools/g9-gen.cpp`, `tests/test_qwen4_tree.cpp`):**
  - Eliminated host launch overhead in Qwen4 Token-Tree verification via device-side `Q4TreeDevMeta` (`G9_Q4_TREE_GRAPH=1` default ON): 1 cached HIP graph per `(slot, n_nodes, is_sel)` replays across arbitrary tree topologies of width `W` (`0` VGPR spills on `qwen35.hip.o` & `q4_dflash2.hip.o`). Added graphed `DFlash2::body()` (`G9_Q4_DFL_GRAPH=1`) and shared `Q4HybridTreeBuilder` controller (`G9_Q4_HYBRID_TREE=1`).
  - **Dual-MI25 verified (`Qwen4-35B-A3B-UD-Q4_K_XL` + `mtp-1207-Q8_0`, `G9_RSPLIT=0,1`, 75 W cap, real C++17 prompt):** `MULTI_TOPO VERIFY_TREE` replayed **`24/24`** across 3 distinct 11-node topologies with **`0` diffs** (`35.58 ms/pass`); end-to-end **Graphed Hybrid MTP+Alt Tree reached `120.79 tok/s`** (**`+6.6%`** over `113.36 tok/s` linear MTP, **`1.53×`** over `78.94 tok/s` plain, **`+2.0%`** over `118.45 tok/s` ungraphed tree, `3.39 tok/pass`, `2` alt recoveries, `23` tree replays, **`0/96` bit-exact diffs**, identical hash `0bc521a488bd9000`); `test_qwen4_tree` **63,575/63,575 PASS** (ASan+UBSan).
- **NemoChonk-Nano-95B Device-Side Graphed Grouped-Verify (`G9_NEMO_VER_GRAPH=1`), Adaptive `HBM_DRAFT_K` (`G9_NEMO_HBM_ADAPT=1`) & Persistent Oracle Pool (`src/models/nemochonk/nemochonk.{h,hip}`, `tools/g9-nemo-spec-test.cpp`, `tests/test_nemo_warp.cpp`):**
  - Captured grouped MXFP4/HQ `verify_n` into fixed-upper-bound-grid HIP graphs (`G9_NEMO_VER_GRAPH=1` default ON when `DGraphs::enabled()`, uniform `blockIdx.y >= *d_ngrp` early-exit, `0` VGPR spills on `nemochonk.hip.o`). Added zero-sync EMA/cold-miss adaptive `NemoHbmAdapt` (`G9_NEMO_HBM_ADAPT=1`, `k_eff ∈ [2, 15]`), persistent zero-DMA `NemoOraclePool` slot reuse across bursts, and `draft_hybrid_burst` (`W <= 15`).
  - **Dual-MI25 verified (`NemoChonk-Nano-95B-UD-Q4_K_XL` + `mtp-Q8_0`, `G9_RSPLIT=0,1`, 75 W cap, peak 61 °C):** `G9_NEMO_VER_GRAPH=0 → 1` accelerated `W=16` stress **`112.99 → 105.67 ms/pass` (`+6.9%`, `12` replays, `0/180` bit-exact diffs)** and `MTP-3` **`18.30 → 20.34 tok/s` (`+11.1%`, `76` replays)**; **`G9_NEMO_HBM_ADAPT=0 → 1` jumped cold `HBM_MTP` `22.23 → 28.12 tok/s` (`+26.5%`, `avg_k` `5.82 → 2.95`, `44` graphed replays, `309` zero-DMA oracle reuses, `1,931` oracle hits, identical hash `bb3ddc6f20dece63`)**; `test_nemo_warp` **31/31 PASS (6 suites)** (ASan+UBSan).
- **Muse Glimmer 1.5 Single-MI25 DFlash-2 Unlock (`G9_DFL_HOST=1|auto` + Async Ping-Pong Prefetch) & 0-ULP Wide `gl_w4` (`G9_GL_W4_WIDE=1`) (`src/models/muse-glimmer/{glimmer.{h,hip},glimmer_vision_gpu.inc,dflash2.{h,hip},gl_w4.{h,hip}}`, `tests/test_glimmer_paged_prefetch.cpp`):**
  - Added zero-copy mapped host offload + 1/2-slot async HBM2 ping-pong DMA prefetch for DFlash-2 (`G9_DFL_HOST=1|auto`, `G9_DFL_HOST_PREFETCH=1`, saving `567–1,568 MiB` VRAM), default-ON 0-ULP bit-exact wide `gl_w4` scheduling (`G9_GL_W4_WIDE=1`), and prefill crossover/fused knobs (`G9_GL_PF_MIN`, `G9_GL_PF_FUSED`, `0` VGPR spills across `glimmer.hip.o`, `gl_dflash2.hip.o`, `gl_w4.hip.o`).
  - **Single- & Dual-MI25 verified (75 W cap):** **1× 16 GiB MI25 (`HIP_VISIBLE_DEVICES=0`, `G9_VRAM_TIGHT=1`, `G9_GL_KV=rotor4`, `G9_DFL_HOST=1`)** ran **`Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (`14.92 GB`, `0/52` target host layers!) + 5-layer DFlash-2 (`1,568.4 MiB` saved, 2-slot async HBM2 prefetch, `546 MiB` VRAM still free)** at **`24.31 tok/s` (`2.38×` over `10.20 tok/s` plain, `6.79 tok/pass`, `0/96` bit-exact diffs, identical hash `1c33901a0793394d`)** on a real C++17 prompt! **2× MI25 `test_glimmer_state`** **PASSED (`0` failures)** (`0/24` decode, `0/220` verify graph, `0/54` verify-vs-decode diffs across `W=1..16`, `+2.2%` free 0-ULP `W=16` speedup from `G9_GL_W4_WIDE=1`); `test_glimmer_paged_prefetch` **2,800/2,800 PASS** (ASan+UBSan).
- **Server-Wide Speculation, Grammar Jump-Forward & Paged-KV Unification (`tools/{g9-server.cpp,g9-server-glimmer.inc,g9-server-solo.inc,g9-grammar-spec.h}`, `tests/test_server_wave26.cpp`):**
  - Unified `G9_GRAMMAR_JUMP=1` / `G9_GRAMMAR_FILTER=1` (skipping DFlash-2/MTP/HBM2 draft passes on deterministic forced spans `>= 2` and pruning disallowed tree branches) across all 5 `g9-server` engines (Qwen4, Glimmer single+multi-slot, Gemma 4, NemoChonk, Cascade-3).
  - Wired opt-in `G9_Q4_TREE=1` (`G9_Q4_HYBRID_TREE=1`) live into Qwen4 `Engine`, wired `G9_GL_KV_PAGED=1` CoW prefix reuse + `--base-cache` 64-aligned checkpoint synergy into `GlimmerSlots`, added `SoloEngine` serving Nemotron-Cascade-3 (`verify_n` + `NgramStack`/`LookupIndex`/`G9_REPO_INDEX` + `--kv rotor4` + `G9_RSPLIT`/`G9_SPLIT`), wired `G9_NEMO_HBM_MTP=1` into `NemoEngine`, and exported 5 lock-free Wave 26 Prometheus `/metrics` counters (`ruby_grammar_jump_tokens_total`, `ruby_grammar_filter_trimmed_total`, `ruby_tree_verify_cycles_total`, `ruby_tree_alt_recoveries_total`, `ruby_paged_kv_prefix_tokens_total`); `test_server_wave26` **1,226/1,226 PASS** (ASan+UBSan) and clean Linux `g9-server.cpp.o` compile.

## Upstream `v2.2.5` Sync (`G0ldd1/ruby-gfx906@899f5b7` merged into `gfx900-mi25`)

- **Gemma 4 26B-A4B engine (`src/models/gemma4/*`, `tools/g9-{server,gen,kld,info,gemma4-test}.cpp`):**
  - Ported upstream Gemma 4 26B-A4B forward pass, vision `--mmproj` support, MTP head + adaptive `Gemma4Drafts`, and `<|channel>` / `<channel|>` thinking tags, replacing the single `gfx906` `__builtin_amdgcn_sdot4` call with `g9_sdot4` (`src/kernels/g9_dot.h`) for native `gfx900` compatibility.
- **Server `--base-cache` (`src/core/{base_cache.{h,cpp},ckpt.{h,cpp}}`, `tools/g9-server.cpp`, `tools/g9-base-test.cpp`):**
  - Integrated RAM/VRAM/disk base-prompt caching (`--base-cache`, `--base-dir`, `--base-disk`, `--base-card`, `--base-card-idle`, `--base-ram-idle`, `G9_BASE_*`) and background host checkpoint copies (`CheckpointStore::background()`, `keep` flag).
- **Inkling-2-Mini Speculation & Prefill (`src/models/inkling-2-mini/inkling.{h,hip}`, `src/models/flint/flint_spec.h`, `tools/g9-server.cpp`):**
  - Integrated `G9_INK_SPEC` context-copied draft verification (`Inkling::verify_seq` / `verify_keep`, stopping before image spans `#159`) and smaller short-chunk prefill blocks (`#161`).
- **Python CLI, Web Console, Router, Text & Grammar (`scripts/*`, `src/text/*`, `third_party/llama.cpp/*`):**
  - Merged `RUBY_BACKEND_KEY`, admission queue read fix, 8-card console fit (`#157`), CLI fixes, JSON schema number digit limits (`#124`), `#117` O6/O7 streaming parser & repack optimizations, and `#141` non-parser UTF-8 handling while preserving `gfx900`/MI25 GPU detection, `SingleResidentRouter`, `rotor4` KV, and all Wave 19–25 `gfx900` kernels.

## v0.24 (`gfx900` / Vega 10 — High-Quant VRAM Ceiling Wave: Qwen4 `UD-Q6_K_XL` 28.36 GiB 100% Resident in VRAM @ 1M Ctx & 128K In-VRAM (`120.1 tok/s`), Muse Glimmer 30B `UD-Q4_K_XL` 100% in VRAM on 1× 16 GiB MI25 (`0/52` Host Layers, `371K` Max Ctx) + Native `Q5_K`/`Q6_K`/`Q8_0` `gl_w4`, Qwen3.8-27B Sharded LM-Head (`-644 MiB` Card 0, `+12.8%` MTP Decode), Cascade-3 Host `token_embd` + `rotor4` KV (`-880 MiB`), and NemoChonk-95B `59.2%` HBM2 Experts @ 1M Ctx + Mixed-Quant HQ Tier)

- **Qwen4-35B-A3B Zero-Waste `G9_RSPLIT` & Zero-Spill High-Quant `k_ffm` (`src/models/qwen4-35b-a3b/{qwen4_vram_plan.h,qwen4_rsplit.inc,qwen4_qsa.inc,qwen4_host.inc,qwen4_graph.inc}`, `src/models/qwen3.8-27b/{qwen35.{h,hip},tsplit.inc}`, `tests/test_qwen4_vram_tight.cpp`):**
  - Added default-ON direct BF16 router loading (`G9_Q4_ROUTER_BF16=1`, `0.0 ULP` exact, `40.2` vs `80.0 MiB` FP32 + lazy copy), 50/50 sharded shared experts (`G9_RS_SHEXP=1`, `-64 MiB/card`, zero extra PCIe sync), all-quant `G9_RS_MTP` (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), 5-phase prefill scratch arena aliasing (`G9_Q4_SCRATCH_ALIAS=1`, `-394.9 MiB/card` @ `NB=1024`), skipped unused `scores_`/`xres_` and shrunk `mtpe_`/`cat_` (`1024 → 24` rows), opt-in/auto zero-copy pinned-host QSA pooled indexer keys (`G9_QSA_IP_HOST=1|auto`, `-374.1 MiB/card` @ 1M ctx), opt-in compact `G9_Q4_HC_COMPACT=1`, and **0-spill** `k_ffm<Q8_0,Q8_0>`, `k_ffm<Q6_K,Q8_0>`, `k_ffm<Q8_0,Q6_K>` (`84–125 VGPR`, `0 B` spill) + `k_ffn<Q6_K,Q8_0>` / `<Q8_0,Q6_K>`.
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** **`Qwen4-35B-A3B UD-Q6_K_XL` (`28.36 GiB`)** booted **100% resident in VRAM** with **`0/27` `--check-n` diffs (`max |diff| = 0`)**:
    - **`--ctx 131072` in-VRAM (`rotor4`, no `KV_HOST`, `mtp-1207-Q8_0`, `max --ctx 202,752`):** `16.7 / 17.2 GB` per card, **`120.1 tok/s`** (`3.39 tok/cycle`, 38 graphed passes, 0 plain).
    - **`--ctx 1048576` (1M ctx, `G9_KV_HOST=1 + G9_KV=rotor4`, `max --ctx 2.79M`):** `16.3 / 17.2 GB` per card with `mtp-1207-Q8_0` (`107.6 tok/s`, `G9_QSA_IP_HOST=auto` saved `374.1 MiB/card`) and `16.6 / 17.2 GB` with built-in `Q8_0` MTP (`105.5 tok/s`).
- **Muse Glimmer 1.5 30B Native High-Quant `gl_w4` (`Q5_K`/`Q6_K`/`Q8_0`) & Single-MI25 100%-VRAM Fit (`src/models/muse-glimmer/{gl_w4.{h,hip},glimmer.{h,hip}}`, `tests/test_glimmer_highquant.cpp`):**
  - Implemented **552 zero-spill** native packed-FP16 `Q5_K`, `Q6_K` (incl. odd-K `rem=1` `W_tail=53`), and `Q8_0` + fused SwiGLU kernels (`G9_GL_WHQ=1`, `max 72 VGPR`, `0 B` spill) sharing `GLW4_REC_H` for full `W=1..16` DFlash-2 / Token-Tree speed without `mv_q8` fallback.
  - Added lazy `Glimmer::blas_` (`-32 MiB/card`), unfused prefill gate+up `G9_GL_GEMM_NOFUSE=1` (`-253.5 MiB` 1-card / `-126.75 MiB/card` 2-card per slot), phase-aliased prefill scratch (`G9_GL_SCRATCH_ALIAS=1`, `-142.6 MiB` 1-card / `-67.7 MiB/card` 2-card), and auto-shrinking prefill chunk (`1024 → 512 → 256`).
  - **Single- & Dual-MI25 verified (75 W cap):** **1× 16 GiB MI25 `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (`14.92 GB`)** fit **100% in VRAM with `0/52` host layers** (`15.7 / 17.2 GB`, `max --ctx 371,712` `rotor4`, **`0/115` `--check-n` diffs**, **`10.2 tok/s`** plain decode vs `10.05 tok/s` w/ 2 host layers in v0.23); **2× MI25 `test_glimmer_state`** **PASSED (`0` failures)** (`0/24` decode, `0/164` verify graph, `0/40` verify-vs-decode diffs); `test_glimmer_highquant` **251/251 PASS**.
- **Qwen3.8-27B Sharded `output.weight` (`G9_TS_LM=1`) & Streaming `pk16_relayout` (`src/core/tsplit_cut.h`, `src/kernels/mv_gfx900.{h,hip}`, `src/models/qwen3.8-27b/{tsplit.inc,qwen35.{h,hip},graph27.inc}`, `tests/test_ts_lm_shard.cpp`):**
  - Sharded `output.weight` 50/50 across `G9_TSPLIT` ranks (`G9_TS_LM=1` default, `-644.14 MiB` on Card 0 for `Q8_0` / `-674 MiB` on `UD-Q6_K`) with HIP-graph-safe `k_ts_lm_gather` (`18 VGPR`, `0 B` spill), capped `pk16_relayout` temp buffer to `<= 16 MiB` streaming chunks (`-54 MiB` peak load spike), raised `MV9_K` (`8192 → 17408`), and enabled auto `k_mv9_pk16` for dense `Q8_0` MTP (`test_ts_lm_shard` **2,503/2,503 PASS**).
  - **Dual-MI25 verified (`Qwen3.8-27B UD-Q6_K`, `G9_TSPLIT=0,1`, `G9_27B_GRAPH=1`, `G9_KV=rotor4`):** Balanced VRAM **`12.1 / 12.0 GB`** (was `12.7 / 11.4 GB`), raised max ctx **`422,912 → 492,544` (`+69.6K`)**, matched logit hash **`cb15daa8bd892e67` bit-for-bit** (`0/27` `--check-n` diffs), and accelerated `--mtp auto` decode **`21.1 → 23.8 tok/s` (`+12.8%`)**.
- **Unified Auto-Tight VRAM Planner, Accurate `fit.cpp`, `rocBLAS` Workspace Cap & Live `G9_VRAM_AUDIT=1` (`src/core/{exp_cache_plan.h,fit.{h,cpp},device.{h,hip}}`, `src/kernels/gemm.{h,hip}`, `tests/test_vram_tight_fit.cpp`):**
  - Added `G9_VRAM_TIGHT=1|auto|0` composing 1-slot transient `Gemm`, `G9_GEMM_WORKSPACE_MB=8` (`rocblas_set_workspace` cap; live audit verified `peak_scratch=8.0 MiB`), unfused FFN prefill, tight `SPARE`/`MISC` (`256/192 MiB`), adaptive chunk shrinking, and `G9_VRAM_AUDIT=1`; removed phantom `512`/`256 MiB` prefill attention reserves when FA2/QSA is active (`test_vram_tight_fit` **56/56 PASS**, `g9-loader-test` **79/79 PASS**).
- **Nemotron-Cascade-3 Host `token_embd`, Native `rotor4`/`q8_0` KV & Tight Reserves (`src/models/nemotron-cascade3/cascade.{h,hip}`, `tests/test_cascade3_plan.cpp`):**
  - Added zero-copy pinned-host `token_embd.weight` (`G9_CASCADE_HOST_EMBD=1`, `-231` to `-357 MiB` on Stage 0), zero-spill `save_kv_lowbit` / `attention_lowbit` (`44 VGPR`, `0 B` spill) for `G9_KV=rotor4` (`3.56×` smaller) and `q8_0`, host-pinned `state_bak` (`G9_CASCADE_HOST_BAK=1`), and tight chunk/reserve (`64` / `160 MiB`, `test_cascade3_plan` **5,056/5,056 PASS**).
  - **Dual-MI25 verified (`cascade-3-Q4_K_M.gguf`, `G9_SPLIT=0,1`, `--ctx 131072`):** Reclaimed **`880 MiB`** (`+645 MiB` Card 0 + `+235 MiB` Card 1), passed **`cascade3_spec_suite=PASS`** (`state_equal=1`, `0/32` graph diffs, `0/190` verify diffs, `0/87` post-commit diffs), and ran **`74.13 tok/s` plain / `112.50 tok/s` spec** (vs `70.16` / `112.01 tok/s` `f16` baseline).
- **NemoChonk-Nano-95B `59.2%` HBM2 Experts @ 1M Ctx & Two-Zone Mixed-Quant Hot-Expert Tier (`src/models/nemochonk/{nemo_hq_tier.h,nemochonk.{h,hip}}`, `tests/test_nemo_hq_tier.cpp`):**
  - Added direct BF16 router (`G9_NEMO_ROUTER_BF16=1`, `-87 MiB/card`), `G9_NEMO_PF_SLIM=2` (`256 MiB` MI25-safe margin, `U=128`, `release_scratch()`), sharded `ffn_latent_{down,up}` (`G9_NEMO_SHARD_LAT=1`), fractional `blk.40` MTP HBM2 cap (`G9_NEMO_MTP_HBM_FRAC`/`EXPS`), and zero-spill Two-Zone Mixed-Quant HBM2 Hot-Expert Tier (`G9_NEMO_HQ_HBM=<overlay.gguf>`, `Q5_K`/`Q6_K`/`Q8_0` pinned Zone 0 + dynamic MXFP4 Zone 1; `46` Wave 25 kernels, `max 93 VGPR`, `0 B` spill; `test_nemo_hq_tier` **1,585,941/1,585,941 PASS**).
  - **Dual-MI25 verified (`--ctx 1048576`):** Lifted 1M-ctx HBM2 trunk expert residency from **`283/512 (55.3%) → 300/512 (58.6%)`** (`MTP_HBM=64`, **`0/47` bit-exact stress logit diffs**) and **`303/512 (59.2%)`** (`MTP_GTT=1`, **`76.8 tok/s` `2.34×` MTP+lookup**, `0/48` plain + `0/96` spec diffs, **PASS**).

## v0.23 (`gfx900` / Vega 10 — Outside-the-Box Wave: Qwen4 Hybrid-SSM + QSA Token-Tree Speculation (`0` Diffs), Grammar Jump-Forward & Guided Speculation, Glimmer 1× 16 GiB MI25 Zero-Stall Async Ping-Pong Host Prefetch (`+31.7%`) + Live GPU Paged CoW KV (`4×` Prefix Share) + PEARL Overlapped DFlash-2, NemoChonk Bit-Exact Grouped `verify_n` (`+11.3%` MTP-3) + Compound HBM2-MTP3 (`+43.6%` Cold), and Nemotron-Cascade-3 Dual-MI25 + Graphs + `148.7 tok/s` Lookup Spec)

- **Qwen4-35B-A3B Hybrid-SSM (GDN) + QSA Token-Tree Speculative Verification (`src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/models/qwen4-35b-a3b/qwen4_{qsa,dflash,host}.inc`, `tools/g9-gen.cpp`, `tests/test_qwen4_tree.cpp`):**
  - Implemented lossless DFS-preorder sparse token-tree verification (`Q4TreeSpec`, up to `16` nodes / `≤ 3` fork points guaranteed via smallest-subtree-first DFS) across all 36 Gated DeltaNet recurrent layers (`k_gdn_tree` + `k_gdn_commit_tree` using a ~3–4 MiB transient LIFO fork stack reused across layers, `0` VGPR spills, `0` permanent VRAM when off) and 12 QSA attention layers (`k_attn_split_*_tree`, `k_attn_sel_*_tree`, `k_q4_kv_compact`, `k_ple_conv_tree` across `f16`, `q8_0`, `rotor4`, `G9_KV_HOST=1`, and `G9_QSA_IP_Q8=1`).
  - Added `Qwen35::verify_tree()`, `Qwen35::commit_tree()`, `Qwen35::dfl_draft_tree()`, `g9-gen --check-tree`, and opt-in `G9_Q4_TREE=1` (`G9_Q4_TREE_W`, `G9_Q4_TREE_K`).
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** `test_qwen4_tree` **3,475/3,475 PASS** (ASan+UBSan clean); live 11-node multi-branch tree parity passed **`0/11` verify diffs & `0/8` post-commit diffs (`max_abs = 0`)** on both `f16` KV and `G9_KV=rotor4 + G9_KV_HOST=1`; hybrid 2-branch MTP + top-2 alternative tree reached **`84.97 tok/s`** (`2.53 tok/pass`, `5` alternative-branch recoveries, **`0/96` diffs** vs plain `80.26 tok/s`).
- **Grammar Jump-Forward (Forced-Span Collapse) & Grammar-Guided Speculative Drafting (`src/text/{grammar_spec.h,text.h,text.cpp}`, `tools/g9-grammar-spec.h`, `tools/g9-server.cpp`, `tests/test_grammar_spec.cpp`):**
  - Added pure-C++17 GBNF pushdown stepper (`GrammarStepper`), deterministic forced-span jump-forward (`G9_GRAMMAR_JUMP=1`, `G9_GRAMMAR_JUMP_MAX=12`), grammar-filtered draft truncation (`G9_GRAMMAR_FILTER=1`), finite choice branch extraction (`G9_GRAMMAR_BRANCH=1`), and `Sampler` hooks verified against live `llama_grammar` (`all_unique` strictly guarded against BPE-split divergence; multi-token forced spans go through lossless `verify_n`).
  - Wired into `tools/g9-server.cpp` across Qwen4 and NemoChonk, re-enabling speculative decoding on NemoChonk under strict non-lazy grammars (`response_format`, `tool_choice: required`) when `G9_GRAMMAR_JUMP=1` or `G9_GRAMMAR_FILTER=1`.
  - **Verified (`toaster` & host):** `test_grammar_spec` **161/161 PASS** (ASan+UBSan clean), **`2.49–3.27 µs/query`** JSON schema / **`3.30–4.66 µs/query`** XML tool-call GBNF latency.
- **Muse Glimmer 1.5 Zero-Stall Async Ping-Pong Host-Layer Streaming (1× 16 GiB MI25) & Live GPU Paged CoW Global KV (`src/models/muse-glimmer/glimmer.{h,hip}`, `tests/test_glimmer_paged_prefetch.cpp`):**
  - Added default-ON **`G9_GL_HOST_PREFETCH=1`** on `gfx900` (`G9_GL_HOST_PREFETCH_SLOTS=1|2|auto`, `G9_GL_HOST_PREFETCH_LEAD=N|auto`, no-op when `host_layers == 0`): contiguous per-layer host FFN packing + 1/2-slot HBM2 ping-pong async DMA on `copy_st_` overlapped behind HBM2 layers `0..49`.
  - Wired **`KvBlockArena`** live into all 13 Glimmer global attention layers (**`G9_GL_KV_PAGED=1`**, `G9_GL_KV_PAGES=N|auto`) across `f16`, `q8_0`, `f16-q8_0`, and `rotor4` (`bool PAGED` zero-overhead template paths, `k_gl_copy_kv_page` 4 VGPRs / 0 spills, `k_gl_lb_store_paged` 0 spills, `paged_fork_slot`, `paged_match_prefix`, `paged_commit_tokens`).
  - **Single- & Dual-MI25 verified (75 W cap):** `test_glimmer_paged_prefetch` **2,533/2,533 PASS** (ASan+UBSan clean); **1× 16 GiB MI25 (`G9_GL_HOST_LAYERS=auto` + `G9_GL_HOST_PREFETCH=1`, 2 slots)** jumped plain decode **`7.63 → 10.05 tok/s` (`+31.7%`, `-31.6 ms/tok` = full 2-layer PCIe stall hidden!)** and **`W=16` verify `190.37 → 161.94 ms/pass` (`+17.6%`, `98.8 tok/s` ceiling)** with bit-identical hash `4f2179e9b655a020`; **2× MI25 `G9_GL_KV_PAGED=1`** passed `test_glimmer_state` **`0` failures** on both `f16` and `rotor4` (`0/24` decode, `0/328` verify graph, `0/81` verify-vs-decode diffs) and forked 4 concurrent slots sharing a 320-token prefix in **`444.1 µs`** (`used=5` vs `logical=20` pages = `4×` VRAM savings, **`0` CoW divergence diffs**, `320/320` prefix match in **`364.9 µs`**).
- **NemoChonk-95B Bit-Exact Expert-Grouped `verify_n` & Compound HBM2-Only MTP-3 Self-Speculation (`src/models/nemochonk/nemochonk.{h,hip}`, `tools/g9-nemo-spec-test.cpp`, `tools/g9-server.cpp`, `tests/test_nemo_warp.cpp`):**
  - Added default-ON **`G9_NEMO_VER_GRP=1`** on `gfx900`: zero-atomic deterministic expert-grouped MXFP4 verify (`k_nemo_moe_group_ver` + `k_nemo_mxfp4_up_ver_grp` [22–57 VGPR, 0 spills] + wave-matched `k_nemo_mxfp4_down_ver_grp<8/4>` [52–57 VGPR, 0 spills]) preserving exact `slot=0..ku-1` reduction order.
  - Added opt-in **`G9_NEMO_HBM_MTP=1`** (`G9_NEMO_HBM_MTP_STRIDE=3`, wired into `g9-server.cpp`): runs `blk.40` HBM2-only MTP-3 inside the HBM2-only self-draft burst with batched 2–4 column HBM2 trunk passes (`verify_hbm_draft_batch`) and batch Oracle Prefetch.
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap, peak 64 °C):** `test_nemo_warp` **21/21 PASS** (ASan+UBSan clean); `G9_NEMO_VER_GRP=1` passed **`0/41` verify diffs (`max_abs = 0`)** with **`1.75×–2.28×`** expert-group compression, cutting `W=16` verify **`153.38 → 143.48 ms/pass` (`+6.9%`)** and boosting cold MTP-3 **`38.66 → 43.01 tok/s` (`+11.3%`)**; **compound `G9_NEMO_HBM_MTP=1 + VER_GRP=1` (`K=8`)** hit **`44.99 tok/s` (`+43.6%` over plain `31.33`, `+16.4%` over baseline MTP-3, `6.40 tok/pass`, `480/480` oracle slots bound → `860` hits, `0/64` token diffs)**.
- **Muse Glimmer 1.5 Low-LDS `W=9..16` Micro-GEMM (`G9_GL_W4_TILE16`) & PEARL Overlapped DFlash-2 (`src/models/muse-glimmer/{gl_w4.h,gl_w4.hip,dflash2.h,dflash2.hip}`, `tools/g9-server-glimmer.inc`, `tests/test_glimmer_tile_pearl.cpp`):**
  - Added opt-in **`G9_DFL_PEARL=1`** (`G9_DFL_PEARL_THRESH=0.70`, `G9_DFL_ASYNC_FEED=1`): dual-rank non-blocking PEARL stream (`pearl_st_`) overlapping DFlash-2 tap ingestion (`pre_ingest_rank`) and adaptive speculative next-block pre-drafting (`PearlController` + `pre_draft_start`) behind target verify/commit.
  - Added opt-in **`G9_GL_W4_TILE16=1`** (`k_gl_w4_tile16`/`_glu`, `50–55 VGPR`, `8 KiB LDS`, `0` spills on `PARTS=2`; kept opt-in `0` as `G9_GL_W4_FAST16=1` remains faster at `92.24 ms` vs `106.36 ms` on `W=16` @ 75 W cap, identical top-1 hashes).
  - **Dual-MI25 verified (`G9_TSPLIT=0,1`, 75 W cap, peak 42 °C):** `test_glimmer_tile_pearl` **589/589 PASS** (ASan+UBSan clean); live paired A/B **`G9_DFL_PEARL=1` vs `0`** improved dual-card DFlash-2 **`61.53 → 63.72 tok/s` (`+3.6%`, `6.40 → 6.74 tok/pass`, `19` overlapped ingest hits, identical hash `f4ac4febd0444327`, `0/128` diffs)**.
- **Nemotron-Cascade-3 30B-A3B Dual-MI25 Pipeline Split, HIP Decode Graphs & Lossless `verify_n` Speculation (`src/models/nemotron-cascade3/cascade.{h,hip}`, `tools/g9-cascade3-test.cpp`, `tests/test_cascade3_plan.cpp`):**
  - Added balanced `1..8`-card pipeline split (`G9_SPLIT=0,1`, plus `G9_CASCADE_AUTO_SPLIT=1` auto-splitting 22.83 GiB `cascade-3-Q4_K_M.gguf` across 2× 16 GiB MI25s: `12.7 / 17.1 GB` stage 0 + `12.1 / 17.1 GB` stage 1 in `3.3 s`), `CommN` cross-card stage transport, per-card HIP decode graphs (`G9_CASCADE_GRAPH=1` default ON), and bit-exact multi-column `verify_n` + `commit_verify` (`K = 1..16`, `verify_argmax_kernel` 5 VGPR / 0 spills).
  - **Dual-MI25 verified (75 W cap, peak 44 °C):** `test_cascade3_plan` **3,105/3,105 PASS** (ASan+UBSan clean); live `verify_n(K=1..16)` passed **`0/67` diffs (`max_abs = 0`)** on `G9_CASCADE_GRAPH=0`, `G9_CASCADE_GRAPH=1` (`234` replays), and zero-flag auto-split; **`76.37 tok/s` plain decode → `148.68 tok/s` (`2.02×` speedup, `0/64` diffs)** under `W=8` lookup speculation.

## v0.22 (`gfx900` / Vega 10 — VRAM Model & Context Capacity Wave: 1M Context Across All Flagship Models, NemoChonk 5.08 GiB/Card Reclaim (`31.2% → 55.3%` HBM2 Experts @ 1M Ctx), Muse Glimmer 30B on Single 16 GiB MI25 + Lazy Vision (`+1.21 GiB`) + SWA `q8_0`, Qwen4 `G9_KV=rotor4` (`3.56×` Smaller, 1M Ctx `UD-Q5_K_XL` in 6.3 GB RAM), Transient `Gemm` Scratch & CoW `KvBlockArena`)

- **NemoChonk-95B Shared Host-RAM Sparse-MQA KV, Int8 Indexer Keys & Slim Prefill (`src/models/nemochonk/nemochonk.{h,hip}`, `src/core/fit.cpp`, `tests/test_nemo_kv_cap.cpp`):**
  - Added opt-in **`G9_NEMO_KV_HOST=1`** (rank-0 shared zero-copy mapped pinned host-RAM Sparse-MQA K/V — `0.9 MiB/card` HBM2 FP16 window vs `2,592 MiB/card` `rotor4` or `9,216 MiB/card` `f16` at 1M ctx, and 1× host RAM across 2 cards), **`G9_NEMO_IK_Q8=1`** (136 B/row symmetric int8 indexer keys with 4 per-32-dim FP16 scales = `1.88×` smaller, `>99.5%` top-2048 recall), **`G9_NEMO_IK_HOST=1`** (`0.0 MiB/card` HBM2 indexer keys), and **`G9_NEMO_PF_SLIM=1`** (phase-aliased prefill arena + `384 MiB` margin reclaiming `305.1 MiB/card`).
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** At **`--ctx 1048576` (1M context)**, reclaims **`5.08 GiB/card` of HBM2** (using only `3.73 GiB` shared host RAM across 2 cards), lifting HBM2 expert residency from **`160/512 (31.2%) → 283/512 (55.3%)` (+123 experts/layer!)**. `g9-nemo-spec-test --ctx 1048576` passed **`0/48` plain, `0/47` stress logit (bit-exact!), and `0/96` lookup/MTP diffs** at **`75.7 tok/s`**; `>3.2K` Sparse-MQA prompt ran at `42.9 tok/s` (`347 tok/s` prefill); official `g9-kld` **PASS** (`Median KLD 0.000742`, `Same top p 98.235%`).
- **Muse Glimmer 1.5 Lazy Streaming Vision Tower, SWA `q8_0` KV & Single-Card 16 GiB Host-Layer Offload (`src/models/muse-glimmer/{glimmer.h,glimmer.hip,glimmer_vision_gpu.inc}`, `src/core/fit.cpp`, `tests/test_glimmer_vram_cap.cpp`):**
  - Added opt-in **`G9_GL_VISION_LAZY=1`** (0 MiB idle VRAM streaming ViT-G/14 vision encoder freeing **`~1.21 GiB` on Card 0**), **`G9_GL_SWA_KV=q8_0`** (`1.88×` smaller K/V rings across all 39 SWA layers for `--slots 4..8` serving), and **`G9_GL_HOST_LAYERS=N|auto`** (zero-copy mapped pinned GTT offload for trailing FFN layers, `213.9 MiB/layer` saved on 1× MI25).
  - **Dual- & Single-MI25 verified:** 2-card `f16` KV + DFlash-2 + Vision context jumped **`768K → 980K` (`+27.6%`)**; 4-slot `rotor4` jumped **`659K → 864K/slot` (`3.46M` total, `+31.1%`)**; `G9_GL_SWA_KV=q8_0` passed `--check-n` **`0/53` diffs** and official `g9-kld` **PASS** (`Median KLD 0.000023`, `Same top p 99.804%` w/ `f16` global; `0.000661`, `98.431%` w/ `rotor4` global); **`G9_GL_HOST_LAYERS=auto` ran Muse Glimmer 1.5 30B live on a SINGLE 16 GiB MI25** (`15.4 / 17.2 GB` VRAM, only 2/52 FFN layers in GTT, `47K` max ctx); default `test_glimmer_state` **PASSED (`0` failures)**; `test_glimmer_vram_cap` **2,137/2,137 PASS**.
- **Qwen4-35B-A3B `G9_KV=rotor4` (1-Card, `G9_RSPLIT=0,1`, `G9_KV_HOST=1`), Int8 QSA Indexer Pool & Smart `G9_KV_SLOTS` (`src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/models/qwen4-35b-a3b/qwen4_{qsa,qsread,host,slots_qsa,batch}.inc`, `src/core/fit.cpp`, `tests/test_qwen4_rotor4.cpp`):**
  - Enabled **`G9_KV=rotor4`** (`144 B/head`, **`3.56×` smaller than `f16`**, **`1.88×` smaller than `q8_0`**, with `4`-sink + `64`-recent / `128`-ring FP16 window) on Qwen4 across 1-card, `G9_RSPLIT=0,1`, and `G9_KV_HOST=1`, plus **`G9_QSA_IP_Q8=1`** (`136 B/block` int8 QSA pooled indexer keys, `1.88×` smaller, `>99.5%` top-512 recall) and **`G9_KV_SLOTS=auto` / floor `2048`**.
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** `UD-Q4_K_XL` in-VRAM (no `KV_HOST`) fits up to **`~500K` ctx** (`--check-n` **`0/4,395` diffs across `>3K` QSA sparse tokens**); **`UD-Q5_K_XL` + MTP ON** jumped from `493K → 1.92M–3.30M` max ctx and ran live at **`--ctx 1048576` (1M ctx) at `122.1–131.2 tok/s`** using only **`6.3 GB` host RAM** (vs `22 GB` `f16`), passing `--check-n` **`0/4,474` diffs**; `g9-kld` beat `q8_0` (`Mean KLD 0.017702` vs `0.019866`, `Same top p 95.882%` vs `94.706%`, matching `f16` baseline `0.017178`, with 100% bit-exact in-VRAM == host-KV parity).
- **Transient / 1-Slot `Gemm` Prefill Workspace, Shared Multi-Slot CoW `KvBlockArena` & Unified `VramCapCfg` Planner (`src/kernels/gemm.{h,hip}`, `src/core/{kv_arena.h,exp_cache_plan.h,fit.cpp}`, `tests/test_kv_arena.cpp`):**
  - Added opt-in **`G9_GEMM_TRANSIENT=1`** (`Gemm::release_scratch()` / `end_prefill()` reclaiming `~400–1,000+ MiB/card` of idle prefill scratch after `prefill()` across Qwen4, Glimmer, and Qwen3.8-27B) and **`G9_GEMM_1SLOT=1`** (halving peak prefill weight-dequant scratch by `~250–450 MiB/card`).
  - Added header-only C++17 `src/core/kv_arena.h` (`KvBlockArena` with 64-token pages, hash-indexed CoW prefix deduplication across slots, O(1) fork/rollback/LRU eviction) and `VramCapCfg` in `src/core/exp_cache_plan.h` (`test_kv_arena` **ALL PASS** including ASan+UBSan and 50K randomized stress ops).

## v0.21 (`gfx900` / Vega 10 — Mold-Breaker Wave: Glimmer Token-Tree Speculation + Hybrid Lookup & `FAST16`, Packed-FP16 `mv9` (+43% Q8_0 / +6.2% Qwen4 W=16), `IQ3_XXS`/`IQ2_S` LDS-LUT (up to 3.08×), NemoChonk HBM2-Only MTP-3 (+7.1%) & Self-Speculation/Oracle Prefetch, Whole-Repo `G9_REPO_INDEX`)

- **Muse Glimmer 1.5 Token-Tree Speculative Verification, Hybrid DFlash/Lookup Trees, Dual-Card Fused-GLU DFlash-2 & Wide `gl_w4` (`src/models/muse-glimmer/{glimmer.h,glimmer.hip,glimmer_graph.inc,dflash2.h,dflash2.hip,gl_w4.h,gl_w4.hip}`, `tools/g9-server-glimmer.inc`, `tests/test_glimmer_tree.cpp`):**
  - Added HIP-graph-safe 16-node token-tree speculative verification (`G9_GL_TREE=1` default on `gfx900`, `G9_GL_HYBRID_TREE=1` injecting deferred `LookupIndex`/`NgramStack` Branch B, `G9_GL_TREE_W`, `G9_GL_TREE_K`, `G9_GL_HYBRID_LK_N`): tree RoPE (`pos0 + depth[col]`), 16-bit ancestor attention masks in `k_gl_attn_v2_tree`/`k_gl_attn_lb_tree`, optimal greedy lattice tree extraction from DFlash-2's already-computed logits (zero extra draft pass), and exact multi-card KV/SWA/low-bit/tap compaction (`commit_tree`).
  - Upgraded dual-card DFlash-2 (`G9_DFL_TSPLIT=1` alias for `G9_DFL_TS`) with fused `gl_w4_mv_glu_f16` FFN (eliminating 5 `k_glu_f4` launches & `g_`/`u_` HBM2 round-trips/draft) and rank-0 `selector_hidden` overlap with rank-1 top-K P2P copy.
  - Added opt-in wide-verify optimization `G9_GL_W4_FAST16=1` (`FLUSH_SB=2` + `S=4, PARTS=2` up to `nrg <= 256` + `S=4` `k_gl_w4_f16_glu` at `W=12..16`, kept opt-in `0` to preserve 0-ULP bit-exact `test_glimmer_state`).
  - **Dual-MI25 verified (`G9_TSPLIT=0,1`, 75 W cap, peak 58 °C):** `test_glimmer_tree` **5,886/5,886 PASS**, `test_dflash2` **142/142 PASS**, `test_glimmer_state --only graphs:70,draft:70 --widths 1,4,8,12,16` **PASSED (0 failures, `0/40` verify-vs-decode bit diffs)**; dual-card DFlash-2 cut draft latency **-35.7% (`19.71 → 12.68 ms/pass`, `97.27 → 106.59 tok/s` = +9.6%)**; `G9_GL_W4_FAST16=1` sped up `W=16` verify **+9.0% (`102.46 → 93.97 ms`)**; **Token-Tree `W=16 K=3` + `FAST16=1` reached `118.33 tok/s` (`6.20×` plain decode, `12.23 tok/pass` vs `9.94` linear = `+23.0%` tokens/pass, `+11.0%` over 2-card linear DFlash-2, `0/160` token diffs, identical hash `53016c0ffed8d9a9`)**.
- **Double-Rate Packed-FP16 `mv_gfx900` (`G9_MV9_PK16`) + Qwen4 Cooperative Fusion, Async P2P Overlap & Opt-In MoE Tail Pruning (`src/kernels/mv_gfx900.{h,hip}`, `src/models/qwen4-35b-a3b/qwen4_{rsplit,host,r5}.inc`, `src/models/qwen3.8-27b/rs_p2p.inc`):**
  - Added opt-in double-rate `v_pk_fma_f16` `k_mv9_pk16<NT, PARTS>` + `k_mv9_y_h2` for `Q8_0` wide matvecs (`NT=6..24`, `0` VGPR spills, `0` scratch, kept opt-in `0` to preserve strict FP32 `--check-n` bit-exactness).
  - Added opt-in `G9_Q4_FUSE_RFFM` (1-card 64-block cooperative `k_ffm_1c` / 2-card parallel R5 router), `G9_RS_P2P_OVERLAP` (async P2P/shared-expert stream overlap), and `G9_Q4_MOE_PRUNE` (tail routed expert pruning past top-2).
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** `G9_MV9_PK16=1` accelerated standalone `Q8_0` matvecs by **+8.8% (`nt=6`) → +17.9% (`nt=8`) → +34.1% (`nt=12`) → +42.9% (`nt=16`) → +35.3% (`nt=24`)** at matching NMSE (`2.89e-5` vs `2.86e-5`), and sped up end-to-end 48-layer Qwen4-35B-A3B **`verify W=8` +6.0% (`24.23 → 22.85 ms`)** and **`verify W=16` +6.2% (`31.13 → 29.32 ms`, `514.0 → 545.7 tok/s` ceiling, `0` diffs)**; `G9_Q4_MOE_PRUNE=0.05` matched baseline greedy output bit-for-bit (`hash b4b74fa3473d2e23`).
- **NemoChonk-95B Default-ON HBM2-Only `blk.40` MTP-3 (`G9_NEMO_MTP_HBM=1`), HBM2-Only Self-Speculation, Oracle Prefetch & Tail Pruning (`src/models/nemochonk/nemochonk.{h,hip}`, `src/core/exp_cache{,_plan}.{h,hip}`, `tools/g9-nemo-spec-test.cpp`):**
  - Defaulted zero-VRAM HBM2-only `blk.40` MTP-3 drafting (`G9_NEMO_MTP_HBM=1` on `gfx900`, `0` spills across all kernels): **+7.1% faster cold MTP-3 (`35.89 → 38.43 tok/s`, `-16.6%` draft ms, `0/96` bit-exact diffs)** and **+1.9%** warm MTP-3.
  - Added opt-in `G9_NEMO_HBM_DRAFT=1` (`G9_NEMO_HBM_DRAFT_K`, `G9_NEMO_HBM_TOPK`) + async `copy_st` **Oracle Prefetch** (`G9_NEMO_ORACLE_PREFETCH`, `G9_NEMO_ORACLE_SLOTS`) + `G9_NEMO_PRUNE_THRESH` dynamic MoE tail pruning: **+15.9% cold plain decode (`27.44 → 31.78 tok/s`, `5.33/6.0` acceptance, `verify_n` at `126 tok/s`, `0/96` diffs)**, **+12.7% standalone cold plain** via `G9_NEMO_PRUNE_THRESH=0.08` (`27.44 → 30.92 tok/s`), and `test_exp_cache_elastic` **all ok** on live GPU.
- **Native `gfx900` LDS-LUT Packed-FP16 `IQ3_XXS`/`IQ2_S` Matvecs, Reusable Token-Tree Spec Core & Whole-Repo Zero-VRAM Index (`src/kernels/mv_iq_lds.{h,hip}`, `src/kernels/mv.hip`, `src/core/{tree_spec.h,repo_index.h,ngram_pool.h}`, `tools/g9-server.cpp`, `CMakeLists.txt`, `tests/test_{tree_spec,repo_index}.cpp`):**
  - Added `mv_iq_lds.{h,hip}` (`G9_MV_IQ_LDS=1`, opt-in with verified MI25 win-only crossover `nt >= 4 && N >= 4096`; `=2` forces all `nt`): preloads exact-FP16 `half2` grid LUTs + `0x80008000` sign masks into LDS and executes `v_pk_fma_f16` — **MI25 verified:** `IQ3_XXS 11008×4096` **`1.33×` (`nt=4`) / `3.08×` (`nt=8`, `0.570 → 0.185 ms`)**, `IQ2_S 11008×4096` **`1.61×` (`nt=4`, `0.237 → 0.147 ms`) / `1.87×` (`nt=8`)**, NMSE `2.85e-5`.
  - Added pure-C++17 `src/core/tree_spec.h` (optimal sparse tree DP/greedy builder, hybrid branch merger, exact SpecInfer lossless greedy/sampled tree verifier; `test_tree_spec`: **464,946/464,946 PASS**) and zero-VRAM whole-repo `src/core/repo_index.h` (`G9_REPO_INDEX=<dir>`, wired across all 4 `g9-server` engines via `NgramStack`; `test_repo_index`: **46/46 PASS**, **`405 ns/lookup`** on a 1M-token / 12 MiB corpus; `test_ngram_stack`: **327,187/327,187 PASS**).

## v0.20 (`gfx900` / Vega 10 — HBM2/L2 Turbocharge: Glimmer Fused `gate+up+silu→w4y`, 0-Spill Qwen4 `k_ffn` + Fused `q8_1`, Qwen3.8-27B `rotor4` KV, NemoChonk +14.5% Markov Lookahead + AVX-512 `CpuExpTier`, and L2-Bypass NT + Small-`N` Split-K Matvecs)

- **Muse Glimmer 1.5 fused `gate+up+SwiGLU → w4y` & nontemporal `gl_w4` (`src/models/muse-glimmer/{gl_w4.h,gl_w4.hip,glimmer.hip,tsplit.inc}`):**
  - Added single-launch `k_gl_w4_f16_glu` (`G9_GL_W4_GLU=1` on `gfx900`): reads `w4y_` once for matching `gate`+`up` 64-row slices, applies exact `silu(g)*u` in registers, and packs `__half2` records directly into pre-allocated `fg_` for `ffn_down` (0 extra VRAM, eliminates 104 launches & ~17–265 MB/pass HBM2 R/W turnaround).
  - Added nontemporal L2-bypass weight loads (`G9_GL_W4_NT=1`) across `k_gl_w4_f16`/`k_gl_w4_f16_glu`, extended `G9_GL_COMB_W4Y=1` direct `w4y` packing to mixed-quant layers, and added load-ahead preloads in `k_gl_ts_mix_row4`.
  - **Dual-MI25 verified (`G9_TSPLIT=0,1`, 75 W cap):** `--check-n` **`0/176` diffs (`max |diff| = 0`)**, `test_glimmer_state` **PASSED (0 failures)**, paired A/B (`GLU=1 NT=1` vs `0, 0`): **+18.6% short prefill (`88.9 → 105.4 tok/s`)**, **+2.0% decode (`19.8 → 20.1 tok/s`)**, **0 output diffs**.
- **Qwen4 0-spill `k_ffn`, fused `q8_1` emission, L2-bypass NT loads & Qwen3.8-27B `G9_KV=rotor4` (`src/models/qwen4-35b-a3b/qwen4_{rsplit,rsgdn,r5,r6,host}.inc`, `src/models/qwen3.8-27b/qwen35.{h,hip}`):**
  - Eliminated `k_ffn`'s `304 B` VGPR scratch spill across all 6 `(TG, TD)` instantiations (`128 VGPR / 304 B spill` → **`104 VGPR / 0 B spill`**) via on-the-fly BF16 router unpack, two-half `Q6_K`/`Q4_K`/`Q5_K` streaming, and `readfirstlane` SGPR hoisting.
  - Fused bit-exact `q8_1` emission (`G9_Q4_FUSE_Q8=1` on `gfx900`) into `k_q4_r6_hc`, `k_rsg_head`, `k_attn_combine`, `k_rmsnorm`, and `ffn_dense` (`k_ffn_pack8`), plus `g9_nt_load` streaming weight loads across `k_ffn`, `k_ffm`, `k_rsg_head`, and `k_q4_router_r5`.
  - Wired opt-in `G9_KV=rotor4` (`kv_rotor.{h,hip}`, `144 B/row = 3.56×` vs FP16 + FP16 sink/recent window) into Qwen3.8-27B (1-card & `G9_TSPLIT`) with crisp fail-fast on unsupported Qwen4 QSA/host-KV.
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** `--check-n` **`0/5` diffs** on both `G9_RS_FFM=0` (0-spill `k_ffn`) and default `k_ffm`, `dgraph_check`: **4 keys, 1,256 launches, 29,266 arg checks — 0 differ**, paired A/B (`FUSE_Q8=1` + split-K vs `0` + `SMALL_P=1`): **+2.1% decode (`81.0 → 82.7 tok/s`)**, **0 output diffs**.
- **NemoChonk +14.5% Markov lookahead, runtime-dispatched AVX-512 `CpuExpTier`, NT MXFP4 & ~235 fused `q8_1` launches (`src/core/exp_offload_cpu.{h,cpp}`, `src/models/nemochonk/nemochonk.{h,hip}`):**
  - Added runtime-dispatched **AVX-512F/BW/VL** MXFP4 kernel (`RUBY_PORTABLE=ON` safe; `10.59 GB/s` 1-col on Xeon W-2125 vs `9.32 GB/s` AVX2 and `0.90 GB/s` scalar) and wired concurrent GPU-HBM2 + Host CPU-DDR4 cold-expert execution (`G9_CPU_TIER=1`, opt-in default `0` for high-core/DDR5 hosts; `14.23 GB/s` verified end-to-end with identical output text on 4-core Xeon W-2125).
  - Wired online cross-layer Markov lookahead (`ExpTransitionPredictor`, `G9_EXP_LOOKAHEAD=1` default on for NemoChonk, 0 VRAM, 100% HIP-graphed): **+14.5% faster cold decode (`23.5 → 26.9 tok/s`, `60.94% → 63.43%` HBM2 hit rate, `95/95` graph replays)** on dual MI25 (75 W cap).
  - Added nontemporal MXFP4 weight loads (`k_nemo_mxfp4_*`, 0 spills) and fused bit-exact `nemo_q8_store32` into `k_nemo_hc_read`, `k_nemo_relu_sqr_clamp`, `k_nemo_xchg_rmsnorm`, and `k_nemo_rmsnorm_n` (~235 fewer `quantize_q8_1` launches/token).
- **Core `gfx900` matvecs: L2-bypass `g9_nt_load`, small-`N` split-K & fused `q8_1` primitives (`src/kernels/{mv.h,mv.hip,mv_gfx900.hip,mv_row.inc,mv_fast.inc}`):**
  - Added shared `g9_nt_load` (`__builtin_nontemporal_load` emitting `slc`/`glc` on `gfx900`, `-DG9_NO_NT_LOAD` toggle) across `mv_gfx900.hip`, `mv_row.inc`, `mv_fast.inc`, and `mv.hip` so streaming weights never evict hot activations/KV/SSM states from Vega 10's 4 MiB L2 cache.
  - Extended `k_mv9` and `k_pk16` split-K to `PARTS ∈ {1, 2, 4, 8}` (`G9_MV9_SMALL_P`, `G9_MV_PK16_P`, independent of `nt` for 100% bit-identity; `k_mv9`: 82 VGPRs, 0 spills), hitting **`309.2 GB/s`** on small-`N` `5120×1024` `Q8_0` and **`384.9 GB/s`** on `Q5_K` at 75 W cap (`g9-mvtest` **48/48 PASS**).
  - Added bit-exact DPP `q8_1_write32`, `rmsnorm_q8_1`, and `silu_mul_q8_1` primitives in `mv.{h,hip}`.

## v0.19 (`gfx900` / Vega 10 — NemoChonk 2.18× FP16 Prefill & Async ExpCache, Qwen4 1.86× Batched `verify_batch` & `decode_batch` Graphs, Packed-16 `mv_row`/`mv_fast`/`k_ffn`, Qwen3.8-27B Default Graphs + FA2, Glimmer `TB=3`/Fork Checkpoints & 13-TU Parallel `gemm` Split)

- **NemoChonk-Nano-95B 2.16–2.18× prefill overhaul, VRAM reclaim & async DMA `ExpCache` swaps (`src/models/nemochonk/nemochonk.{h,hip}`):**
  - Replaced CPU-synced prefill MoE grouping and cross-card host drains with on-device grouping (`k_nemo_moe_group`, `G9_NEMO_MOE_DEV=1`), on-device cold GTT staging (`k_nemo_pf_stage_cold`, `G9_NEMO_PF_STAGE_GTT=1`), lock-free GPU cross-card exchanges (`k_nemo_hc_write_xchg_n`, `k_nemo_rmsnorm_xchg_n`, `G9_NEMO_PF_DEV_XCHG=1`, `G9_NEMO_PF_X16=1`), 192-block V-tiled GDP prefill (`k_nemo_gdp_prep_pf`/`k_nemo_gdp_pf_chunk`/`k_nemo_gdp_norm_pf`, `G9_NEMO_GDP_PF=1`), tiled `v_pk_fma_f16` FA2 dense + multi-head sparse/verify MQA (`k_nemo_mqa_fa2_dense`/`k_nemo_mqa_sparse_v2`/`k_nemo_mqa_verify_v2`, `G9_NEMO_MQA_V2=1`, 0 VGPR spills), end-to-end FP16 GEMMs (`G9_NEMO_PF_F16=1`), and `n_ubatch=512`.
  - Reclaimed ~103 MiB/card of unused FP32 prefill scratch when `pf_f16_` is active and wired Track 5's two-phase non-blocking async DMA swap stream (`G9_EXP_ASYNC=1`, dedicated `copy_st` + HBM2 staging + event handshake, ≤1 swap/layer/wave).
  - **Dual-MI25 verified (`toaster`, `2× MI25 gfx900`, ROCm 6.3.4, 75 W cap):** `pp=512` **`234.11 → 510.42 tok/s` (2.18×)**, `pp=2048` **`244.72 → 529.20 tok/s` (2.16×)**; `G9_EXP_ASYNC=1` cut parity swap stall **4.86× (`44.44 → 9.14 ms`)** and improved decode `27.53 → 27.21 ms` (`36.32 → 36.76 tok/s`); `verify16_vs_decode: 0/16 diffs (max_abs=0)`, `prefill80_vs_decode: kl=0.006219, same_top=1`.
- **Qwen4-35B-A3B batched `decode_batch` HIP graphs, multi-slot `verify_batch`, BF16 router & split `pf_yield` (`src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/models/qwen4-35b-a3b/qwen4_{host,graph,batch,r5,r6,slots}.inc`, `tools/g9-server.cpp`):**
  - Added HIP decode graphs for `decode_batch` (`B=2..8`, `G9_Q4_BATCH_GRAPH=1` default on `gfx900`, zero-frozen-arg `g_q4_bstep` kernels), multi-slot batched speculative verification `Qwen35::verify_batch` + `G9_Q4_BATCH_SPEC=1` (1..8 slots up to 24 columns), exactness-checked BF16-packed router (`G9_R5_ROUTER=1`, `G9_R5_BF16=1`, 74 VGPRs, 0 spills), DPP/`g9_lsync()`/`g9_code_pf` across router & HC mixers, and lock-free coordinated multi-card `pf_yield` (chunk & mid-chunk `G9_SPLIT_MID_YIELD=1`, hang-free cancel on `G9_RSPLIT`/`G9_TSPLIT`).
  - **Dual-MI25 verified (`G9_RSPLIT=0,1`, 75 W cap):** `decode_batch4_vs_solo: 0/4 diffs` (`21.20 ms` / `188.71 agg tok/s`, 0 plain passes), `verify_batch4x4_vs_solo: 0/16 diffs` (**1.86×** faster than 4× solo `fwd4`: `85.54 → 45.93 ms`), `dgraph_check`: **28 keys, 9,716 launches, 231,346 arg checks — 0 differ, 0 copies/events inside graphs**.
- **Packed 16-bit `gfx900` matvecs & `k_ffn` / `k_rsg_head` (`src/kernels/{g9_dot.h,mv_fast.inc,mv_row.inc}`, `src/models/qwen4-35b-a3b/qwen4_{rsplit,rsgdn}.inc`):**
  - Replaced `g9_sdot4` emulation with packed 16-bit `v_pk_mad_u16`/`v_sad_u16` + SALU sign extension across `mv_fast.inc`, `mv_row.inc` (19 quant types, occupancy-guarded), and Qwen4 `k_ffn`, plus vectorized loads + pure-DPP `g9_sum16`/`g9_sum32`/`g9_max32`/`g9_sum64` + `g9_lsync()` in `k_rsg_head` (51 VGPRs, 0 spills).
  - **MI25 verified (75 W cap):** `g9-mvtest` **48/48 PASS** (`Q5_K` `row` **387 GB/s = 2.49×**, `Q6_K` `row` **345 GB/s = 1.94×** at `nt=1`, **159.6 GB/s = 3.38×** at `nt=4`); Qwen4 `G9_RS_FFM=0` **`0/16` diffs (`max_abs=0`)**.
- **Async/Lookahead `ExpCache`, OpenMP/AVX2 CPU miss tier & layer-major prefill planner (`src/core/{exp_cache.{h,hip},exp_cache_plan.h,exp_offload_cpu.{h,cpp}}`, `tools/g9-exp-offload-test.cpp`):**
  - Added two-phase non-blocking `copy_st_` DMA swap overlap (`G9_EXP_ASYNC=1`), online cross-layer Markov transition predictor (`ExpTransitionPredictor` + `ExpLookahead`, `G9_EXP_LOOKAHEAD=1`, `+29–33 pp` hit rate), runtime-dispatched AVX2/FMA + portable OpenMP CPU miss executor (`CpuExpTier`, `G9_CPU_TIER=1`, 8-column verify union, zero-sync all-hit fast path), and `ExpLayerMajorPlan` (8.0× prefill DMA reduction). `g9-exp-offload-test` & `test_exp_cache_elastic` **all ok** on dual MI25.
- **Muse Glimmer 1.5 & Qwen3.8-27B graphs (`src/models/muse-glimmer/{glimmer.hip,gl_w4.hip}`, `src/models/qwen3.8-27b/graph27.inc`, `src/core/ckpt.{h,cpp}`, `tools/g9-server-glimmer.inc`):**
  - Added `TB=3` 3-column dispatch for `nt ∈ {3,5,6,9}` in `k_gl_attn_v2`/`k_gl_attn_lb`, `ODD` specialization in `k_gl_w4_f16`, shared-LDS `k_gl_comb`, load-ahead `k_gl_mix_row4`, DPP/`g9_lsync()`, and automatic shared-prefix fork checkpoints (`G9_GL_CKPT_FORK=1`). `g9-checkpoint-test`, `test_dflash2` (142/142), and `test_glimmer_state` (`G9_TSPLIT=0,1`) **PASS**.
  - Bucketed Qwen3.8-27B `graph27.inc` `nch` to powers of 2 (`8..256`) and defaulted `G9_27B_GRAPH=1` on `gfx900`: **+4.5% `dec1` (`78.06 → 74.71 ms`)**, **+6.5% `fwd4` (`96.14 → 90.25 ms`)**, `0/16` diffs, `dgraph_check`: **2 keys, 2,039 launches, 291,577 arg checks — 0 differ**.
- **Prefill GEMM/FA2 defaults & 13-TU parallel `gemm` build split (`src/kernels/gemm*`, `CMakeLists.txt`, `tools/g9-dqtest.cpp`):**
  - Defaulted `G9_PF_FA2=1` (with `g9_lsync()` LDS barriers; **+4.1–4.4%** Qwen3.8-27B prefill) and `G9_GEMM_SKINNY=1` (with packed-FP16 `k_skinny_tile_f16`, 98 VGPRs, 0 spills, `g9-iq-skinny-test` PASS) on `gfx900`; added opt-in `G9_GEMM_FUSED` (`gemm_f16_fused.inc`, `g9-dqtest --fused` **388/388 PASS**; kept opt-in `0` as Tensile wins on large dense `M=512..2048`).
  - Split `gemm.hip` into 13 parallel `.hip` TUs (`gemm.hip`, `gemm_f16_fused.hip`, `gemm_mmqk_pk.hip`, `gemm_i8.hip`, `gemm_skinny.hip` + 8 per-quant `gemm_skinny_*.hip`), cutting cold `gemm` compile time on 8 cores from **`295 s` → `68 s` (4.34× faster)**.

## v0.18 (`gfx900` / Vega 10 — Upstream `v2.2.4` Parity, Glimmer DFlash-2 / 8-Bit KV / Prefix Share, Qwen4 `q4_ipo`, Cascade-3, Skinny Prefill & No-P2P Hardening)

- Upstream `v2.2.3`/`v2.2.4` P0 parity (`#18`, `#19`, `#20`, `#24`, `#25`, `#92`, `#112`, `#113`, `#114`), dual-card no-P2P/stock-VBIOS hardening, Muse Glimmer faster variable-`tb` DFlash-2 (`-28..34%` draft latency) + `f16-q8_0`/`q8_0` KV + cross-slot prefix sharing (`#107`/`#108`), Qwen4 piece-major QSA (`q4_ipo`) & default `G9_MOE_GLUE=1`, Nemotron-Cascade-3 (`#111`) + `g9-q2route`, `G9_GEMM_SKINNY` port, and `#117` `O3`/`O6`/`O7`.

## v0.17 (`gfx900` / Vega 10 — Qwen4 Q5_K_XL & Penalty-MTP, NemoChonk Radix Top-K / GTT Staging / Checkpoints, Glimmer Multi-Slot Speculation, Inkling 2.13× Prefill & OpenAI Responses API)

- **Qwen4-35B-A3B `UD-Q5_K_XL` row-split `Q6_K` experts, `G9_PEN_MTP`, `G9_R13_GDN` & guards (`src/models/qwen4-35b-a3b/qwen4_rsplit.inc`, `src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/text/text.{h,cpp}`, `tools/g9-server.cpp`):**
  - Added rolled zero-spill `Q6_K` gate/up experts (`k_ffm<Q6,Q6>` 25.5–30.8 KB, 128 VGPRs, 0 spills, 1.47M block dots exact; all 301 existing `qwen35.hip` kernels machine-code identical), unlocking `Qwen4-35B-A3B UD-Q5_K_XL` on `G9_RSPLIT=0,1` (**`161.6 tok/s`**, `15.5 / 17.2 GB` VRAM/card, **`0/15` `--check-n` diffs**, identical hash `60e6721447a64ccc`).
  - Added `G9_PEN_MTP=1` (default on) with row-split `Qwen35::gather_rows` (`k_gather`, 0.4 KB, 6 VGPRs) and incremental penalty-safe `Sampler` (`checkpoint`/`rollback`, also fixing thinking-budget desync): keeps MTP active under `repeat_penalty`, negative `presence_penalty`, and `frequency_penalty` — **+60–67% decode** (`94.0/90.9/91.2 → 145.6–152.7 tok/s` server, `86.0–87.5 → 136.4–142.7 tok/s` client e2e, **`0` diffs** across all 3 penalty modes).
  - Ported opt-in `G9_R13_GDN` (1.9 KB / 29 VGPRs, 0 spills), wired `NgramStack` into dense Qwen3.8-27B/Qwen3.5, made `G9_KV=rotor4` fail fast on Qwen instead of silently falling back to `f16`, and added tensor-split `prefill_embd` client-disconnect cancellation.
- **NemoChonk-Nano-95B radix top-K, cold-GTT verify staging, P2P-auto `CommN` & prompt checkpoints (`src/models/nemochonk/nemochonk.{h,hip}`, `src/core/comm_n.h`, `tools/g9-server.cpp`, `tools/g9-nemo-spec-test.cpp`):**
  - Replaced the 34-pass Sparse-MQA indexer top-K with a 6-pass 8-bit radix threshold search (`G9_NEMO_TOPK_RADIX=1`, 39 VGPRs, 0 spills): **+6.6% decode (`42.3 → 45.1 tok/s`)** and **+2.7% prefill (`259.9 → 266.8 tok/s`)** at 5,090 tokens (`0/833` kernel diffs, `0/63` `verify_n` logit diffs).
  - Added graph-safe device-side cold-GTT verify staging (`k_nemo_stage_cold`, `G9_NEMO_STAGE_GTT=1`, 30 VGPRs, 0 host syncs), fixed token-counted `maybe_promote`, and defaulted `G9_NEMO_COMM` to auto when `CommN::all_p2p()` holds: staged `9,657` GTT experts saving **`12,492` PCIe expert reads/card**, pushing cold lookup **`98.1 → 103.4 tok/s`** (`+5.5%`) and **MTP-3 + lookup to `146.4–148.1 tok/s` (`3.61×` plain, `0/127` bit-exact logit diffs)**.
  - Added prompt checkpoints (`--sys-checkpoint`, `--edit-checkpoint`) and multi-card per-rank `--chat-resume` (`ConvArchive`) covering GDP state, FP16 KV window, and MTP state: **`0` diffs** across all 24 `--test-ckpt` scenarios (`f16` & `rotor4`), restoring `1,505` tokens from host RAM in **`5.6 ms`** and cutting divergent-tail prefill **`6.15 s → 0.14 s` (44× faster)**.
- **Muse Glimmer 1.5 multi-slot speculation, compact DFlash-2 head & fit fix (`src/models/muse-glimmer/*`, `tools/g9-server-glimmer.inc`, `src/core/fit.cpp`, `tests/test_glimmer_state.cpp`):**
  - Extended `Glimmer::verify_batch` / `commit_batch` up to 16 columns across concurrent slots (`G9_GL_BATCH_SPEC=1`), wired `GlDflCtl::pick_for_load` (`G9_DFL_LOAD_SCALE`) and `G9_GL_SLOT_SPEC=1` so lone writers keep drafting (`292.9 tok/s` lookup) during sibling prefill, and added compact 8-row DFlash-2 `lm_head` (`G9_DFL_COMPACT_HEAD=1`, `7.62 → 6.93 ms`/draft).
  - **Dual-MI25 verified:** 4-slot concurrent shared-decode ABBA **`98.4 → 125.0 agg tok/s` (+27.1%**, `10.41 → 8.19 s`, **`0` diffs** across all 4 slots); `test_glimmer_state --only slots,draft` **PASSED (0 failures)** for both `f16` and `rotor4`; multi-width `--check-n` + `G9_LOGIT_HASH=1` **`0/1,374` diffs** (`hash 10c249bf28b31511`).
  - Fixed card-0 DFlash-2 drafter fit overcharge in `fit.cpp`: 1-slot max ctx rises **`~812K → 969,728` (+157K tokens)**.
- **Inkling 2 Mini (`IQ3_S`) 2.13× prefill & packed 16-bit low-bit expert MMQ (`src/models/inkling-2-mini/inkling.{h,hip}`, `src/kernels/mmqk_pk.inc`):**
  - Routed Inkling dense prefill through FP16 `Gemm` (`G9_INK_GEMM_PF=1`, 94 MB VRAM-checked), extended packed 16-bit (`v_pk_mad_u16`/`v_sad_u16`) expert MMQ (`G9_MMQK_PK_IQ=1`, 11.9–13.4 KB vs ~100 KB, 0 spills) to `IQ3_S` (incl. `rem == 1`), `IQ3_XXS` (8 products/half), `IQ4_XS`, `IQ4_NL`, and `Q8_0`, and set `G9_INK_MOE_DEV=2` removing all per-layer host syncs.
  - **MI25 verified:** single-card `5,889`-token prefill ABBA **`83.7 → 178.4 tok/s` (`2.13×`, `70.35 → 33.01 s`, `12.9/17.2 GB` VRAM)**, `--check-pf` **PASS** (`mean KLD 0.004024`, `97.9%` same top-1), `G9_INK_MMQ_CHECK=1` max diff `2e-7–1e-4`.
- **OpenAI Responses API, `/v1/messages` `seed`, external Jinja templates, Clef-2 P0 & `ruby pull` fixes (`tools/g9-api.h`, `tools/g9-stream.h`, `tools/g9-server.cpp`, `tools/g9-gen.cpp`, `tools/g9-kld.cpp`, `tools/clef-*`, `scripts/ruby.py`, `models/manifest.json`, `tune/autotune.py`, `docs/{env,api,models}.md`):**
  - Added stateless `POST /v1/responses` & `/v1/responses/input_tokens` (Codex CLI & OpenAI SDKs, verified live on Qwen4, NemoChonk, and Glimmer), `/v1/messages` `seed` pass-through, and `--chat-template` / `--chat-template-file` / `--chat-template-kwargs` (`G9_CHAT_TEMPLATE*`, fail-fast on bad paths/templates).
  - Ported all 4 upstream Clef-2 P0 commits (128 fields / 256 options, `--host`, generic rejection logs; `g9-clef-test` PASS), fixed `ruby pull` / `ruby add` for `ghcr.io/vega-bench/ruby-gfx900:latest` + MI25 `G9_RSPLIT=0,1 G9_KV_HOST=1` 196K defaults + pinned `glimmer`/`nemochonk` entries (`models_test.py`: **130/130 PASS**), added `Arch::NEMOCHONK` to `g9-kld` + `G9_MTP_VERIFY_CHECK` (`hash 46867891d5cfbd27`), and expanded `tune/autotune.py` (`51/51 PASS`, `g9-api-test`: **284/284 PASS**, **0** kernel GPU faults).

## v0.16 (`gfx900` / Vega 10 — Multi-GPU 3×/4×/6×/8× MI25 Support)

- **HIP-graph-safe N-card collective engine (`src/core/comm_n.{h,hip}`, `tools/g9-comm-n-test.cpp`):**
  - Added 18 zero-spill `gfx900` kernels (`0` scratch, `0` SGPR/VGPR spills, 16–39 VGPRs): butterfly all-reduce for `N = 2, 4, 8`, canonical rank-order gather all-reduce for `N = 3, 5, 6, 7`, pipeline `send_f32`/`recv_f32`, HIP-graph `d_seq` base offsets, per-pair P2P/host-mailbox fallback, and virtual multi-rank host-sync mode (`G9_ALLOW_DUP_DEVS=1` / `G9_COMM_HOST_SYNC=1`) for testing 3–8 ranks on 2 physical cards.
  - **Dual-MI25 verified (`g9-comm-n-test` PASS):** `N = 2` GPU P2P modes 2/1/0 bit-exact + 50 HIP graph replays + 2³² sequence wrap + pipeline + timeout (`12 KiB` fp32 `7.50 µs`, fp16 `6.42 µs`; `4 MiB` fp16 `12.40 GB/s`), plus `N = 3, 4, 6, 8` host-sync PASS.
- **N-card parser, N-way weight slicing, KV-head replication & multi-peer `ExpCache` (`src/core/cards.h`, `src/core/model.{h,cpp}`, `src/core/tsplit_cut.h`, `src/core/exp_cache.{h,hip}`, `tests/test_ncard_slice.cpp`, `tests/test_exp_cache_elastic.cpp`):**
  - Generalized `G9_TSPLIT`, `G9_RSPLIT`, `G9_SPLIT=d0,d1,...,home[:c1,c2,...]`, and `--cards` replica groups (`0,1;2,3`) across 2–8 cards, with `Weights::load(..., n_parts)` and `TensorSlice::rep` KV-head replication when `n_head_kv < n_cards` (`test_ncard_slice`: **4,521/4,521 PASS**, ASan/UBSan clean).
  - Generalized `ExpCache` (`load_n`, `step_n`, `shrink_hbm_by_n`, `reclaim_hbm_n`) to 2–8 symmetric cards with a 100%-HBM2 zero-GTT fast path (`test_exp_cache_elastic`: **all ok** on live dual MI25s across 2/3/4/6/8-rank swaps, shrinks, reclaims, full-card refusal, zero-GTT, and tighter-card auto-fit).
- **N-card auto-fit planner & `g9-info` (`src/core/fit.{h,cpp}`, `tools/g9-info.cpp`):**
  - Plans 2–8 card tensor, row, and uneven/mixed-VRAM pipeline splits (`G9_SPLIT=0,1,2` auto-balances cuts across heterogeneous 16 GiB / 8 GiB cards; `g9-loader-test`: **67/67 PASS**).
  - Real-GGUF 16 GiB MI25 plans: 4× MI25 NemoChonk + MTP-3 + `rotor4` fits **512/512 (100%) experts in HBM2 with `0.00 GiB` GTT** up to **1M ctx** (`63.3%` HBM2); 3× MI25 Qwen3.8-27B (`G9_SPLIT=0,1,2`, auto-cuts `24,47`) fits **452K ctx**; 4× MI25 Qwen3.8-27B (`G9_TSPLIT`) fits **832K ctx**; 4× MI25 Muse Glimmer 1.5 fits **1M ctx** in **`7.36 / 16.00 GB`/card** (`rotor4`).
- **4×/8× MI25 NemoChonk (`src/models/nemochonk/nemochonk.{h,hip}`, `tools/g9-nemo-spec-test.cpp`):**
  - Runs on `N = 1, 2, 4, 8` cards via `CommN` with 100%-HBM2 zero-GTT fast path and N-way MTP-3 + vocab gather (`G9_NEMO_COMM=1` opts 2-card runs into `CommN`).
  - **Dual-MI25 verified:** 2-card GPU + HIP-graph `CommN` (`G9_NEMO_COMM=1 --need-bits`) **0/64 bit-exact logit diffs** (`KL 0`, `95.8 tok/s` MTP+lookup vs `89.1 tok/s` baseline); 4-card virtual-rank (`0,1,0,1`) + MTP-3 **PASS** (`0/63` verify stress bit-diffs, `0/128` lookup/MTP token diffs, KL `3.3e-6` vs 2-card ref).
- **4× MI25 Muse Glimmer 1.5 (`src/models/muse-glimmer/{glimmer.h,glimmer.hip,glimmer_graph.inc,tsplit.inc}`, `tools/g9-server-glimmer.inc`, `tests/test_glimmer_state.cpp`):**
  - Supports 4-card `G9_TSPLIT` via `CommN` with block-aligned uneven `19/19/20/20` FFN cuts (`gl_ff_cut` for `n_ff = 19968 = 78×256`), KV-head replication (`8` Q-heads/KV-head across `k_gl_attn_v2` and `rotor4`/`q8_0`, 0 new spills, all 2-card kernels machine-code identical), and home-card DFlash-2.
  - **Dual-MI25 verified (4-card virtual-rank `0,1,0,1`, both `f16` and `rotor4`):** all 12 `test_glimmer_state` suites (`mirror` `0/699` bit-diffs across ranks 1..3, `graphs:70,900` `0/162` verify bit-diffs, `slots` `0/74` batch bit-diffs, `prefill:1300,2400` `48/48` top-1, `ckpt:1500`, `archive`) **PASSED (0 failures)**.
- **Arbitrary 2–8 card `G9_SPLIT` pipeline & 4× Qwen3.8-27B `G9_TSPLIT` (`src/models/qwen3.8-27b/{qwen35.h,qwen35.hip,tsplit.inc}`):**
  - Generalized layer-pipeline split to 2–8 cards (including 3-card `G9_SPLIT=0,1,2` on Qwen3.8-27B and Qwen4-35B-A3B 4-stream residual) and 4-card `G9_TSPLIT` via `CommN` (all 301 existing GPU functions machine-code identical, TSan clean).
  - **Dual-MI25 verified:** 3-card `G9_SPLIT=0,1,0` matches 2-card `G9_SPLIT=1,0` **byte-for-byte** (`mtp=0` and `mtp=2`) and **`0/2490` `--check-n` diffs** on both Qwen3.8-27B and Qwen4-35B-A3B; 4-card `G9_TSPLIT=0,1,0,1` Qwen3.8-27B passes `--check-n` (**0/2490 diffs**) and `--check-pf` (1,848 pos, mean KLD `0.000339`, `99.4%` top-1).
- **Multi-card replica serving (`--cards '0,1;2,3'`) & docs (`tools/g9-server.cpp`, `tools/g9-gen.cpp`, `docs/multi-gpu.md`, `docs/env.md`, `docs/faq.md`):**
  - Serves multiple multi-card split replicas behind the existing router (`--cards '0,1;2,3'`), reports per-replica cards in `/slots` and `/v1/models` (`meta.replicas`), logs per-card VRAM across all GPUs, and documents 3/4/6/8-card MI25 configurations (`g9-api-test`: **107/107 PASS**).

## v0.15 (`gfx900` / Vega 10 — NemoChonk MTP-3, Stacked N-Gram Lookup, RotorQuant 4-Bit KV & Elastic ExpCache)

- **NemoChonk-Nano-95B native `blk.40` MTP-3 + HIP-graphed `verify_n` + GDP rollback (`src/models/nemochonk/nemochonk.{h,hip}`, `tools/g9-server.cpp`, `tools/g9-gen.cpp`, `src/core/mtp_head.{h,cpp}`):**
  - Added bit-exact multi-column `verify_n` (up to 16 columns, HIP-graphed), exact zero-weight-read GDP conv/SSM state snapshot & rollback (`commit_verify`), deterministic score-ordered Sparse-MQA top-K past 2048 tokens, and automatic sidecar pickup of `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`59.1 MiB` dense + `816 MiB` MXFP4 experts/card sharing `ExpCache`, reusing base `token_embd`/`output.weight`).
  - **Dual-MI25 verified parity & speed (`g9-nemo-spec-test` & `g9-server`, `G9_RSPLIT=0,1`):** **`0/127` bit-exact logit diffs** across random verify widths `1..16` (both `<2048` and `5,104`-token Sparse-MQA indexer path), **`0/256` token diffs**, **plain `40.6` → lookup `86.9` (`2.14×`) → MTP-3 `80.5` (`1.99×`) → MTP-3+lookup `114.8 tok/s` (`2.83×`)**, cold 5.1K prose **`35.0 → 46.7 tok/s` (`1.33×`)**, live `g9-server` `--mtp 0 == --mtp auto` bit-identical (`64.3 tok/s` cross-turn with `305/305` stacked lookup hits).
- **Stacked zero-VRAM host-RAM n-gram lookup (`src/core/ngram_pool.h`, `src/core/spec_ctl.h`) & DSpark-style load-aware speculation (`src/core/dfl_ctl.h`):**
  - Added shared `NgramModPool` (~16 MB rolling-hash pool with chaining) + dominance-gated `NgramMapK4v` (4-candidate `≥2×` dominance gate) stacked behind `LookupTrail` / `G9_LOOKUP_STRIP` (`G9_NGRAM_STACK=1`) and wired into `g9-server` for Qwen4, Muse Glimmer 1.5, and NemoChonk (`test_ngram_stack`: **327,187/327,187** pass, ASan/UBSan/TSan clean, `0.15 µs` lookup).
  - Added `DflCtl::pick_for_load` & `GlDflCtl::pick_for_load` (`G9_DFL_LOAD_SCALE`) for load-aware multi-slot verification width scaling.
- **Zero-spill `gfx900` RotorQuant/IsoQuant 4-bit & `q8_0` KV cache kernels (`src/kernels/kv_rotor.{h,hip}`, `tools/g9-kv-rotor-test.cpp`):**
  - 52 wave64 `gfx900` kernels (`0` scratch, `0` VGPR spills) implementing 4-stage 64-dim `SO(4)` isoclinic quaternion rotations + 4-bit (`ROTOR4`, **3.56× smaller than FP16**) and `Q8_0` (**1.88× smaller**) KV caches with FP16 attention-sink (`n_sink=8`) + recent-window ring (`n_recent=64`) retention.
  - **MI25 verified (`g9-kv-rotor-test`: 1,197/1,197 pass, `7.86e-7` vs fp64, 3.5–4.1× lower KL vs naive Q4):** `128K` single-KV-head decode attention speeds up **`2.09×` (`D=128`, `807.5 GB/s` f16-eq)** and **`2.14×` (`D=256`, `860.1 GB/s` f16-eq)**.
  - **Wired into NemoChonk (`G9_KV=q8_0|rotor4`, `--kv`) & Muse Glimmer 1.5 mixed-precision global KV (`G9_GL_KV=q8_0|rotor4`, keeping SWA rings FP16):**
    - NemoChonk 64K KV drops **`512 → 144.8 MiB/card`** (`0/127` bit-exact verify diffs under both `q8_0` and `rotor4`).
    - Muse Glimmer 1.5 global KV saves up to **`3.5 GiB/card` (`7.0 GiB` total) at 4 slots × 196K**, `--check-n` **`0/24` diffs** (`f16`/`q8_0`/`rotor4`), `test_glimmer_state` **`graphs`/`slots`/`prefill`/`ckpt`/`archive` all PASS** (`130.9 tok/s` at 4 slots, `48/48` prefill top-1 match), max 1-slot ctx scales **`1.17M → 4.15M`** in `fit.cpp`.
- **Elastic `ExpCache` + warm-start expert profiles + per-layer telemetry (`src/core/exp_cache.{h,hip}`, `src/core/exp_cache_plan.h`, `src/models/qwen3.8-27b/qwen35.hip`, `src/models/nemochonk/nemochonk.hip`):**
  - Added checksummed atomic warm-start expert profiles (`G9_EXP_PROFILE`), skew-weighted per-layer `n_hbm` allocation (`G9_EXP_PROFILE_WEIGHT`), `G9_EXP_STATS=2` per-layer hit-rate table, and 16–32 MiB graph-safe elastic HBM2 chunks (`G9_EXP_ELASTIC=1`, `shrink_hbm_by`/`reclaim_hbm`).
  - **Dual-MI25 verified:** `test_exp_cache_elastic` **PASS** on live MI25; Qwen4 forced elastic shrink (`112 MiB/card` moved to GTT in `11.3 ms`) produced **bit-identical 64-bit logit hash `31a9ee8727e6c275`** (`0/6` diffs); NemoChonk 64K warm-start profile jumped plain decode **`32.1 → 58.3 tok/s` (+81.6%, 100.00% HBM2 hits, 0 swaps)** with bit-identical output.
- **Upstream `ruby-gfx906 v2.2.2` P0 fixes & `gfx900` ABBA auto-tuner (`tune/autotune.py`, `docs/dev/upstream-v2.2.2-audit.md`):**
  - Ported router auth/body-bound validation (`55dfd45`, `28ae6a4`), full-argument interactive approval prompt (`0f5abab`), `G9_LOGIT_HASH=1` (`3ef283c`, `88f1d49`), and `CMAKE_HIP_ARCHITECTURES` precedence.
  - Added thermal-guarded ABBA auto-tuner `tune/autotune.py` (`tests/test_autotune.py`: **51/51 pass**) and full `docs/env.md` reference for all v0.15 controls.

## v0.14 (`gfx900` / Vega 10 — NemoChonk-Nano-95B & HBM2/GTT ExpCache)

- **NemoChonk-Nano-95B-A7B-Preview dual-MI25 engine (`arch "nemochonk"`, `G9_RSPLIT=0,1`):**
  - Runs the 95.2B-parameter / 6.7B-active MXFP4 MoE model (`53.4 GB` GGUF) on dual 16 GiB MI25s (`2.47 GB` tensor-split trunk + `~57%` HBM2-resident MXFP4 experts + zero-copy mapped non-coherent GTT overflow, `~10 s` load, `55–60°C`).
  - **Zero-scratch `gfx900` MXFP4 `pk_vperm` (`v_pk_fma_f16`) kernels (`0 B/lane` scratch across all 36 kernels):** eliminated `80 B/lane` decode and `144 B/lane` grouped prefill scratch spills (`k_nemo_mxfp4_up_act` 55→31 VGPR / 4→8 waves/SIMD with balanced 32-weight block scheduling; `k_nemo_mxfp4_down_w` 55→39 VGPR / 8-wave / 4→6 waves/SIMD; `k_nemo_mxfp4_up_grp` 64→52 VGPR / 3→4 waves/SIMD; `k_nemo_mxfp4_down_grp` 65→57 VGPR / 3→4 waves/SIMD, LDS halved).
  - **Prefill pipeline & sparse-MQA speedup (dual MI25):** fused cross-card exchange adds directly into `k_nemo_hc_write_n`/`k_nemo_rmsnorm_n`, rotated 3 prefill exchange slots, batched long-context (`>2048`) Lightning Indexer scoring/top-K up to 16 tokens/launch, and chunked `Gemm` `all_logits` — **`pp 512` `246.0 → 284.3 tok/s` (+15.6%)**, **`pp 2048` `268.8 → 304.2 tok/s` (+13.2%)**, **`pp 3418` `281.2 → 353.1 tok/s` (+25.6%)**, **`pp 4096` `263.2 → 332.6 tok/s` (+26.4%)**, ABBA decode **`34.65 → 35.85 tok/s` (+3.5%)**, `--check-pf` PASS (`mean KLD 0.005082`, `94.1%` top-1).
  - **NemoChonk serving, chat, grammars, fit & hardening:**
    - Full Mistral v15 (`[SYSTEM_PROMPT]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`/`[ARGS]`, `[MODEL_SETTINGS]`) support in `src/text/text.cpp`, `tools/g9-api.h`, `tools/g9-stream.h`, and `NemoEngine` (`tools/g9-server.cpp`): handles `ministral3` typed content/thinking blocks (restoring multi-turn history and prefix reuse), `enable_thinking: false` → `"reasoning_effort": "none"`, strict-grammar `[THINK]` support (`response_format` + `tool_choice: required`), post-tool-result text answers, `G9_THINK_ROOM` / `thinking.budget_tokens`, `G9_WARMUP`, non-streaming client disconnect cancellation, and cross-card timeout recovery on `reset()`.
    - Added `fit_nemo_est` / `fit_nemo_cards` / `fit_nemo_experts` / `fit_nemo_ctx` in `src/core/fit.cpp`, `g9-info --fit` & `--layouts` support, and `g9-nemochonk-chat-test` (**114/114 pass**).
- **Bundled HBM2/GTT zero-copy MoE `ExpCache` (`src/core/exp_cache.hip`, `Qwen4-35B-A3B` & `NemoChonk`):**
  - Graph-compatible fixed-address HBM2 expert pointer tables with dynamic decaying-LFU promotion (`G9_EXP_CACHE`, `G9_EXP_CACHE_PCT`, `G9_EXP_CACHE_GB`, `G9_EXP_PROMOTE`, `G9_EXP_MAX_SWAPS`, `G9_EXP_STATS`), **0 diff bytes** vs baseline on dual-MI25 Qwen4 `UD-Q4_K_XL` at 50% HBM2 residency (`13.6 → 8.2 GB` VRAM/card).
  - Fixed `card_shared` swap race with Qwen4's concurrent reader thread, added `g9_pinned_room()` pre-checks and 64 MiB chunked staging, reserved VRAM checkpoints in auto-fit, clamped dual-card `n_hbm` to the tighter card's free memory, enabled promotion on `decode_batch`/`commit_col`, guarded merged `ffn_gate_up_exps` and `G9_MOE_LOOP`/`G9_MOE_CHECK`, and made `G9_EXP_CACHE=0` override `_PCT`/`_GB`.

## v0.13-wave13 (`gfx900` / Vega 10 — Muse Glimmer 1.5)

- **Muse Glimmer 1.5 DFlash-2 adaptive speculation & lookup (`G9_GL_DFL_ADAPT=1`):**
  - Added `GlDflCtl` adaptive verify width controller (`src/core/dfl_ctl.h`) choosing discrete HIP-graph-friendly widths `{4, 6, 8, 12, 16}` from drafter confidence and measured timings: **+27.6–32.9%** cold code (`78.8 / 82.0 → 104.7 tok/s`), **+41.9%** cold chat (`49.4 → 70.1 tok/s`), **+50–55%** server chat (`38 → 57–59 tok/s` greedy/seeded), **0/75 diffs** across all greedy, seeded, streamed, and stop-sequence server parity checks.
  - Fixed `G9_LOOKUP_STRIP` bypass on numbered `Read → Write` prompts (now compares numbered and stripped matches, preferring stripped on ties) and reduced default `G9_GL_LOOKUP_N` from `23` to `15` (staying inside 16-column single-pass `GLW4_NT` with direct activation packing); scaled `G9_GL_LK_POOR` proportionally.
  - Overlapped asynchronous `draft_queue()` with host text emission (batched once per pass) and made `glimmer::StreamParser` incremental (eliminating O(n²) full-reply re-parses during streaming).
  - Expanded DFlash-2 context ring to `WIN + 1280` rows (preserving full 2047-token drafter context across 1024-token rewinds), switched ingest to 16-row FP16 chunks (`G9_DFL_ING=16`, `+0.8%` long prefill), fixed greedy stop-token over-commit, skipped drafter ingest on `logprobs` requests, and fixed `g9-gen --temp` sampled speculation.
- **Muse Glimmer 1.5 multi-slot serving (`--slots 2..8`):**
  - `Glimmer::decode_batch` (`k_gl_qk_batch`, `k_gl_attn_batch`, 0 spills, 58 VGPR): decodes up to 8 slots in one pass over the weights (**`132.8 tok/s`** at 4 slots = **3.20×** solo plain decode, **`0/74`** diffs including 32 past SWA wrap, `dgraph_check` **`0/219,240`** differing args).
  - `GlimmerSlots` in `g9-server`: interleaved prefill chunks (`G9_DECODE_SHARE`), full DFlash-2 + lookup when 1 slot is active, per-slot prefix reuse/checkpoints/`--chat-resume`, **`0/23`** reply diffs vs `--slots 1` (`97.4 tok/s` e2e 4-slot server throughput), and `g9-info --fit --slots 4` (fits **4 slots × 148K ctx** + DFlash-2 + GPU vision on dual 16 GiB MI25s).
- **Muse Glimmer 1.5 core kernels, long-context attention, prefill & correctness hazards:**
  - Packed-FP16 GQA & multi-token decode/verify attention (`k_gl_attn_v2`, `G9_GL_ATTN_V2=1`, zero spills): shares K/V across all 16 Q heads and `MR=1/2/4` verify tokens in LDS — dual MI25 ABBA: 1.4K plain `+1.7%` (`41.95 tok/s`) / `W=16` `+2.7%`, 30K `+3.2%` / `+7.2%`, **60K `+4.5%` / `+22.6%`** (`34.95 → 42.85 tok/s`, `-14.3%` pass time), `0/24` `--check-n` diffs, KLD `0.000524` (`48/48` top-1).
  - Zero-padded unaligned prefill tails (`nt % 4 != 0 → (nt + 3) & ~3`, `G9_GL_PF_PAD=1`): **`pp354` +43.1%** (`315.8 → 451.8 tok/s`), **`pp2402` +7.8%** (`488.7 → 526.6 tok/s`, prefill KLD `0.000430`, 48/48 top-1).
  - Double-buffered scalar activation loads in `k_gl_w4_f16` (`G9_GL_W4_DB=1`, zero VGPR spills): **`W=16` verify +6.1%** (`77.55 → 82.25 tok/s`), **`W=8` +3.2%**, draft latency `7.91 → 7.55 ms`, 100% bit-identical (`--check-n` 0/24 diffs, `dgraph_check` 0/43,412 differing args).
  - Pipelined 8-chunk loads in `k_gl_comb` (exact sum order preserved), explicit `fmaf` in `k_gl_attn` PV loop, thread-safe per-shape Tensile rejection table in `gemm.hip`, per-stream `W4PartPool` (fixing `G9_TSPLIT=a,a` race), unsigned subtraction on all P2P sequence spin waits in `tsplit.inc` & `dflash2.hip`, and `k_gl_w4_f16` layout guard.
- **Muse Glimmer 1.5 serving parity (grammars, thinking budgets, dual-card GPU vision, fit & CMake):**
  - **Native ATEM tool & JSON schema grammars (`G9_TOOL_GRAMMAR=1`, `response_format`) + thinking budgets (`thinking.budget_tokens`, `G9_THINK_ROOM`):** enforces valid tool calls (`auto`/`required`/named) and JSON schemas, rejects `response_format` + `tools` with HTTP 400, cleanly wraps reasoning at `budget_tokens`, and stays 100% lossless under DFlash-2 speculation (`test_glimmer_chat` 230/230, `test_glimmer_api` 79/79, live `g9-server` `spec=0 == spec=2` bit-identical).
  - **Fixed truncated tool-call bug:** `parse_atem(partial=false)` no longer synthesizes a closing `}` without `</atem:invoke>` (and guards partial names), so `StreamGuard::unfinished_call()` properly prevents cut-off `Write`/`Bash` calls from returning as runnable JSON.
  - **Fixed `G9_VISION_GPU` default-on on `gfx900`** (was silently defaulting to CPU in `g9-server-glimmer.inc`), accepted `auto` & `G9_VISION_MAX_TOKENS`, guarded `stbi` image dimensions before allocation, and unlocked cache reads during GPU encode.
  - **Dual-card window-split GPU ViT-G/14 vision (`G9_VISION_DUAL=1`) + GPU patch embedding + padded `ldS` + direct bf16→fp32 unpack:** `896×896` **`3.23 → 1.54 s`** (**2.10×** faster than Wave 12, **339× vs CPU**, only `24.2 ms` P2P KV exchange across 13 global layers, worst-row cosine `0.924 → 0.973`), `1280×720` **`2.93 → 1.53 s`** (**1.91×**, **289× vs CPU**), `640×480 video` **`1.28 → 0.74 s`** (**1.72×**).
  - Added `--mmproj` VRAM reservation (`1.21 GB` on home card) to `g9-server` fit and `g9-info --fit --mmproj`, fixed `fit.cpp` Glimmer OOM hint (no longer suggests Inkling quants), wired client disconnect checks (`r.gone`) into Glimmer queue/decode/vision encode, added proper CMake targets for `test_glimmer_state` and `test_glimmer_vision_gpu`, and enabled non-vacuous `verify = decode` past SWA wrap in `test_glimmer_state` (0/18 rows differ).

## v0.12-wave12 (`gfx900` / Vega 10)

- **Muse Glimmer 1.5 30B serving parity (`G9_TSPLIT=0,1` + DFlash-2):**
  - Sliding-window KV ring buffer (`2303` rows) for constant-memory local SWA layers across arbitrary context wraps (bit-identical to baseline; `421.1 tok/s` prefill past wrap).
  - Default-on HIP decode and DFlash-2 draft graphs (`G9_GL_GRAPH=1`, `G9_DFL_GRAPH=1`): **+2.5%** plain decode (`40.1 → 41.1 tok/s`), **+3.5%** DFlash-2 (`52.8 → 54.7 tok/s`), `dgraph_check` 0 differing args across 90,828 decode + 30,396 draft launches, 100% bit-identical.
  - Server prompt checkpoints (`--sys-checkpoint`, `--edit-checkpoint`) and `--chat-resume` archive restore past SWA wrap.
  - **GPU ViT-G/14 vision encoder (`G9_VISION_GPU=1`, default on):** **110–160× faster than CPU** (`256×256` `0.35 s` vs `41 s`, `896×896` `3.2 s` vs `521 s`, `1280×720` `2.9 s` vs `443 s`, `640×480` video `1.3 s` vs `66 s`, cosine `≥ 0.9994` vs CPU).
- **Qwen3.8-27B (`G9_TSPLIT=0,1`) `gfx900` kernel cross-pollination:**
  - Grouped FP16 prefill GEMM (`G9_GEMM_KCG=1` default) + `k_dqt_v4` tiled dequant: `pp2048` **+22–24%** (`251–261 → 315–324 tok/s`), `pp512` **+93–96%** (`153 → 295–300 tok/s`).
  - Zero-spill packed FP16 `v_pk_fma_f16` multi-column matvecs (`G9_MV_PK16`, auto-on when MTP is active): **+32–46% MTP decode** (`28.5 → 41.0–42.0 tok/s`, `--check-n` 0/61 diffs).
  - Symmetric P2P default (`G9_RS_P2P=2`, `+1.4%` plain decode), opt-in FlashAttention-2 long-context prefill (`G9_PF_FA2=1`, `+3.6%` at 7K depth), opt-in decode graphs (`G9_27B_GRAPH=1`).
- **Qwen4-35B-A3B (`G9_RSPLIT=0,1`) & multi-slot stability:**
  - Wave 10 symmetric P2P (`G9_RS_P2P=2`), 64-block GDN decode (`G9_RS_GDN_P4=1`), and spill-free prefill attention (`G9_PF_ATT=1`) (`+3.9%` MTP decode, `+2.9%` plain, `+2.2%` `pp8192`).
  - Verified multi-slot `G9_RSPLIT=0,1` bit-identical to solo replies up to **238–239 tok/s** (4 slots host-KV) and **220–228 tok/s** (4 slots `q8_0` KV + MTP).
  - Fixed `G9_R11_PACK=1` batched prefill reads on `gfx900` (0/644 diffs after fix).
  - Fixed `src/core/fit.cpp` row-split sizing to use `rs_config` (halved KV/GDN/host-KV per card), fixing false OOM rejection of 4-slot `G9_RSPLIT` + MTP + `G9_KV_HOST=1` (`15.9 GB` estimated vs `15.59 / 15.52 GB` actual).
  - Hardened `g9-gen` upfront `--pp`/`--ctx` validation, top-level Qwen35 exception handling, and dual-card drain destructors in `TsGroup`/`GlTsGroup`.
- **Build speed, multi-card `--fit`, and MI25 thermal guardrails:**
  - Split `src/kernels/mv.hip` into **51 parallel translation units** (`src/kernels/mv/*.hip`): cold `g9core` build drops from **66m 12s → 7m 50s** on 4 cores/8 threads with **3,101 / 3,101 reachable `gfx900` kernels verified machine-code identical**.
  - Multi-card `g9-info MODEL --fit gpu` supporting `G9_RSPLIT`, `G9_TSPLIT`, `G9_SPLIT`, `G9_KV_HOST`, and Muse Glimmer 1.5 + DFlash-2 (`g9-loader-test` 69/69 PASS).
  - Added `mi25-kit/mi25-thermal.sh` thermal watchdog (junction/HBM/edge abort + cap management), `mi25-kit/cap-sweep.sh` (200 W cap saves ~55 W peak for `-1.6%` prefill / `0%` decode loss), and `bench/verify/w12_gates.sh`.
  - Prebuilt GHCR Docker image (`ghcr.io/vega-bench/ruby-gfx900:latest`) and Linux `x86_64` ROCm 6.3.4 release tarballs via GitHub Actions.

## 2.2.1

- **Media security.** Ruby restricts FFmpeg and FFprobe input for uploads and files under `--video-dir`. Thanks to [Ranga-Prasath-22](https://github.com/ggml-org/llama.cpp/pull/35296) for the upstream buffer policy. Read the [security notice](docs/security-2.2.1.md). Video sent as a still image now returns HTTP 400 without leaving pipes or child processes behind.
- **Image caching.** Adding or removing an image preserves the shared text prefix. Thanks to Nequrim for [#54](https://github.com/G0ldd1/ruby-gfx906/issues/54) and AIndoria for [#56](https://github.com/G0ldd1/ruby-gfx906/pull/56).
- **Structured output.** Tool calls and `response_format` preserve exponent notation and long integers. Ruby bounds schema pattern compilation and rejects excessively nested Clef records.
- **Qwen4.** Thanks to aberthondeleo for [#53](https://github.com/G0ldd1/ruby-gfx906/pull/53). Added the [six-task benchmark](bench/bench6.py), optional reply space with `G9_CTX_ROOM` and [opt-in kernels](docs/env.md#optional-qwen4-kernels). Q6 fusion remains disabled. Avoid combining R5 and R6 on Q5.
- **Inkling.** AIndoria improved the residual mixer and attention bias reads and added cross-build logit checks in [#55](https://github.com/G0ldd1/ruby-gfx906/pull/55). All 102,429,696 values matched at eight slots across F16 and Q8 KV.
- **Two GPUs.** Corrected DFlash2 row-split documentation and added a [disconnect test](tests/row_abort.py) for iskyun’s [#57](https://github.com/G0ldd1/ruby-gfx906/issues/57). The reported hang with built-in MTP remains open.

## 2.2.0

**Inkling 2 Mini.** [@AIndoria](https://github.com/AIndoria) shared work across active chat slots in the router, expert projections and top-k selection ([#40](https://github.com/G0ldd1/ruby-gfx906/pull/40)). Greedy replies matched solo runs at 2, 3, 4 and 8 slots over 64 tokens per slot.

**Experimental models**

- **[Flint 40B](models/flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](models/clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

Ruby packs inputs for dense verification, writes small top-k results directly and combines the last row operations on Qwen4. Overall decode speeds stayed close to 2.1.3.

**Tool calls.** Ruby tokenizes the rendered history together to avoid splitting a tool name differently
when a client sends it back ([#48](https://github.com/G0ldd1/ruby-gfx906/issues/48), reported by @urani-dev).
The parser accepts spaces before a closing tool tag, by @aberthondeleo
([#43](https://github.com/G0ldd1/ruby-gfx906/pull/43)). Requests without `parallel_tool_calls` follow the
template. The Qwen tool grammar checks required and duplicate arguments for tools with up to eight arguments.

**Thinking.** @aberthondeleo added an optional thinking limit
([#44](https://github.com/G0ldd1/ruby-gfx906/pull/44)). Ruby also reads Anthropic's `thinking.budget_tokens`
when the limit is active. Qwen3.5 4B reserves room for structured JSON by default when thinking is on.
[Settings](docs/clients.md#thinking-budgets)

**Running several chats.** Qwen4 row split lets other slots run between prompt chunks. Qwen3.8-27B
uses depth 3 with `--mtp auto` and its built-in head. [Qwen3.5 9B and 4B](models/qwen3.5/README.md)
passed eight-slot tests at 8,192 tokens per slot with a 16 GiB software limit. Both passed image and video checks.

[2.2.0 measurements and limits](bench/2.2.0.md) · [Release notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.2.0)

## 2.1.3

Faster Qwen4 prompt reading and row split, better handling of long requests and retries, pinned uploads
and shared verification rows by @AIndoria, and live prefill gauges by @glock2how.
[Full 2.1.3 notes](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.1.3)

## 2.1.1

**One chat on two cards** (`G9_RSPLIT=0,1`, opt-in, Qwen4-35B-A3B): both cards work on every token, and one chat is now
faster on two cards than on one. Each matrix is cut by its output rows and the halves are exchanged whole, so the replies
are the one-card replies, byte for byte. Against one card: an 8K prompt read 22 % faster, edits written 23 %
faster and chat 11 %. See [docs/multi-gpu.md](docs/multi-gpu.md).

**The whole model on each card** (`--cards 0,1` / `G9_CARDS=0,1`, opt-in): requests run on separate cards behind one
server, so they do not slow each other down.

**One chat on one card, faster** (Qwen4 with MTP, same replies):
- `--mtp auto` drafts up to 4 tokens with the 12-07 head. The model checks them with fewer passes over the weights: the
  hyper-connection mixer and attention take one launch each, 5 and 6 columns of a matrix one launch, experts shared by
  several tokens are read once, and the GDN head is spread over more blocks (`G9_HC_FN`, `G9_ATTN_COLS`, `G9_MV_NC6`, `G9_GDN_COLS`).
- File edits and rewrites: when the reply repeats an earlier stretch of the chat, the next tokens there are the drafts (up to 7),
  wherever that measures faster than the MTP head's own drafts. `G9_LOOKUP=0`: off.
- **A DFlash2 drafter** (`--dflash FILE`, opt-in) works beside the MTP head. It was no faster overall than the MTP head in
  our tests, so it stays off unless you ask for it.

**Qwen3.8-27B, edits and rewrites faster** (with MTP, same replies): when the reply repeats an earlier stretch of the chat, the next
tokens there are the drafts, 3, 4 or 7 of them, by how often such copies broke off in this reply; and 5 to 8 tokens are checked in
fewer passes over the weights. One MI50, `--mtp 3`, against 2.1.0, alternated runs:
- UD-IQ3_XXS: edits 73.0 -> 83.1 tok/s, rewrites 73.4 -> 81.3, tool calls 74.3 -> 75.8.
- Q4_K_M: edits 60.9 -> 66.9, rewrites 61.0 -> 64.6, tool calls 61.7 -> 62.8, code 54.2 -> 54.9, chat unchanged (44.7 and 44.9).
- `G9_LOOKUP=0`, `G9_MV_WIDE=0` and `G9_MV_Q4KN=0` turn the parts off.

**First prompts, up to 6x faster** (Qwen4): when the n-gram table (11.5 GB on disk) is not in RAM, after a restart or on a
machine with little free memory, its rows were read one page fault at a time. Ruby now asks for a whole prompt's rows ahead.
One MI50, UD-Q4_K_XL, table out of RAM: an 8K-token prompt 33.8 -> 5.6 s, 28K tokens 55.0 -> 20.6 s, the same replies; about
as fast as with the table in RAM. `G9_PLE_AHEAD=0`: off.

**Prompts past 2K tokens, faster** (Qwen4, f16 KV, same replies): new attention kernels for reading. One MI50, against the
old ones on a development build, alternated runs: a 31K prompt 9 % faster, and the turns of 3 subagents at 45K context 14 to
15 % shorter than without them. `G9_QSA_RD=0`: off. Choosing which blocks to attend to is faster too: a 77K prompt with
`--kv-host` about 2 % faster (`G9_QSA_SC=0`: off).

**Long pauses: fixed for memory that fits the pinned pool.** When Linux moved pages of Ruby's host buffers, for example while
another program read large files, the GPU driver stopped all work until they were mapped again, at times for seconds. The
buffers are now pinned (`HSA_USERPTR_FOR_PAGED_MEM=1`: the old way). Steps over 0.25 s are logged with what they waited for
(`G9_SLOW_MS`).
- **Known limit:** all cards and programs share one pool of pinned memory, about half of the RAM. The part of a `--kv-host`
  cache that does not fit stays movable, and replies can still stop for seconds (the longest in our tests: 16.5 s). The log
  says when this applies; a smaller context or fewer slots avoids it.

**`--edit-checkpoint` on Inkling with several slots:** it had no effect there. An edited or replaced last message now reuses the
prompt up to the checkpoint in each slot, by [@AIndoria](https://github.com/AIndoria)
([#30](https://github.com/G0ldd1/ruby-gfx906/pull/30)).

**Fixed:** with 6 to 8 slots on short chats, batched attention wrote past its scratch buffer.

**Slots, building on 2.1.0's:** a reply goes on while another slot reads its prompt, with MTP. Before, every other slot waited
for the whole prompt and MTP stayed off while requests shared the card.
- One MI50, Qwen4-35B-A3B UD-Q4_K_XL, a long reply in one slot and an agent doing 12 short read/write turns in the
  other (`bench/agent_slots.py`), the 2.1.0 image against this one: the long reply 21 -> 104 tok/s with short chats in VRAM
  and 21 -> 85 with a 90K-token chat and `--kv-host`; both slots together 40 -> 122 and 41 -> 101; the reply's longest pause
  4.3 s -> 0.1 s and 12.2 s -> 0.1 s. The agent's turns get longer (2.5 -> 3.1 s and 3.1 -> 3.8 s): the reply no longer stops
  for them. With a 30K-token chat and three agents: the main chat 9 -> 68 tok/s, an agent's turn 8.1 -> 10.5 s.
  `G9_DECODE_SHARE` (default 0.5) sets the split.
- A short question sent while a 100K-token prompt is read: 96 s -> 0.5 s.
- Every reply equals the same request run alone, greedy and seeded. In 2.1 a later turn of a chat could differ after a
  turn that had shared the card.
- **Fixed:** with `--kv-host`, going back to a checkpoint after a long reply could read wrong KV rows and change the
  text.
- `G9_SLOT_SCHED=0` brings back 2.1's scheduling.

**Parts of that** (same replies; one MI50, development builds, each with against without it):
- A prompt is read beside decode, not in turns with it: a second set of buffers on the same weights, on its own stream
  and 40 of the 60 compute units while other slots write. `bench/agent_slots.py`: 98 -> 104 tok/s with short chats, 83 ->
  93 with three agents, 85 -> 95 with a 90K-token chat and `--kv-host`; the long reply's longest pause 0.2 s -> 0.05 s. It
  takes about 1.3 GB more VRAM; without room for it prompts are read in turns as before. `G9_OVERLAP=0`: off.
- Two replies at once share one MTP pass (a draft each, checked together): 197 -> 238 tok/s in total on short chats, 179
  -> 196 at 8K tokens. Four and eight slots are unchanged (293 and 349). `G9_MTP_BATCH=0`: off.
- That pass is now tried for longer before it is judged, so it is not dropped after a few unlucky drafts: two 512-token replies
  at once, six pairs of mixed prompts, 192 -> 207 tok/s in total in a first round and 170 -> 185 in a second (4 runs each,
  alternated). `G9_PAIR_TRY=0`: off.

This is a step, not the end: chats that share a card still slow each other down. The goal is a main chat and its subagents each
running as fast as alone, and that work goes on after this release (drafting with 3 or more chats, shorter waits when several
chats read prompts).

## 2.1

**v2.1.0:** several chats at once get faster and exact, seeds become reliable, and going back to a chat is instant.
- **Qwen4-35B-A3B slots:** the router, the GDN head, the hc mixer, the QSA block selection (also with host KV and a
  q8_0 KV cache) and the indexer cache writes run batched for all slots. One MI50, release image, 190 W: `SLOTS=4`
  about 285 tok/s total, `SLOTS=8` about 340; every reply equals the same request run alone.
- **Inkling 2 Mini slots** (`--slots N`, up to 8): per-slot state and one captured decode step a batch size; images
  work with slots. `SLOTS=4`: 156 tok/s total vs 79 for one chat. Inkling decode is also about 6 % faster (one launch
  for the q, gate, k and v matvecs, the argmax on the device, top-K on the device for sampled replies).
- **Seeded sampling** ([#24](https://github.com/G0ldd1/ruby-gfx906/issues/24)): a request with a `seed` gives the same
  text alone, alongside other requests, or with MTP on or off. A sampled token comes from a draw keyed on the seed
  and the token's place in the reply, and sampled MTP keeps a draft only when it is that same draw. The text for a
  given seed differs from 2.0.1's; temperature 0 is unchanged.
- **`--chat-resume MB`** (`G9_CHAT_RESUME_MB`, opt-in, Qwen): when a slot moves to another conversation, the one it
  leaves is kept in up to MB of host RAM (KV rows and recurrent state; the server logs the size of each, e.g. about
  1.4 GB for a 16K-token Qwen3.8-27B chat); going back to it restores it instead of reading it again. A 12K-token
  Qwen4 chat: 13.4 s -> 0.9 s to the first word. The switching request pays the copy; the oldest conversation goes
  first when the budget is full. Off with `--kv-host`, a layer or tensor split, and image prompts.
- **`--sys-checkpoint`** (`G9_SYS_CHECKPOINT`, opt-in, Qwen): a checkpoint where the system prompt and tools end, so a
  new conversation with the same ones reads only its own messages.
- **Qwen4 prefill:** experts read 4 tokens' activations behind one wait, and the GDN conv window slides over 8 tokens
  a block; both bit-exact. pp512 1718 -> 1808 tok/s.

## 2.0

**v2.0.1:** Qwen4-35B-A3B's MTP gets a speculation controller. With the MTP head built into the model file,
`MTP=auto` now drafts 1 or 2 tokens a step depending on how often recent drafts were accepted, and adds drafts copied
from the prompt when the reply repeats it (edits, tool calls, rewrites). The text is the same as plain decode. One
request through the server, one MI50: an edit 169 -> 209 tok/s. With g9-gen: tool calls 170 -> 188, code 164 -> 173,
proofreading 169 -> 218, chat 140 -> 144. With the separate 12-07 head file (`mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`), the
file's own settings run, unchanged from 2.0 (see [docs/mtp-head.md](docs/mtp-head.md)). Also:
- Qwen tool calls: a string argument holding a `</parameter>` line no longer splits the call.
- `--edit-checkpoint` (opt-in): a client that edits or replaces the last message of a long prompt no longer makes
  the server read the whole prompt again (a 19K-token Qwen4 prompt: 17.6 s -> 0.24 s). By
  [@AIndoria](https://github.com/AIndoria) ([#17](https://github.com/G0ldd1/ruby-gfx906/pull/17)).
- Still images on Inkling 2 Mini (`--mmproj`, `image_url`), by [@AIndoria](https://github.com/AIndoria)
  ([#21](https://github.com/G0ldd1/ruby-gfx906/pull/21)).
- Docs from [#22](https://github.com/G0ldd1/ruby-gfx906/issues/22), thanks to @TFas: MTP with shared slots, the
  server-wide sampling defaults, and PCIe 3.0 x8 does not hold the layer split back.

## 1.1

**v1.1.8:** the Docker image now ships the per-model tune tables (`tune/`); every earlier image ran without them.
Reported, with the fix, by [@wlatic](https://github.com/wlatic) ([#13](https://github.com/G0ldd1/ruby-gfx906/issues/13)).

**v1.1.7:** Inkling replies no longer end in a literal `<|end_message|>` (v1.1.4 to v1.1.6); fix by
[@AIndoria](https://github.com/AIndoria).

**v1.1.6 (tool calls):** with tools in a request, a Qwen tool call can now only be written well formed and with a
tool that exists (a grammar on the sampler, `G9_TOOL_GRAMMAR`); thinking that merely mentions `<tool_call>` no
longer breaks the reply, and a call that cannot be read to its end is never handed to the client to run.

**v1.1.5:** Qwen4-35B-A3B reads [images](docs/qwen4-vision.md) (`--mmproj`; `G9_VISION_GPU=1` encodes them on
the GPU), thanks to @kamuiun-source. Long chats no longer time out while the server reads the prompt, Qwen tool calls
accept Python `True` / `False`, and `GET /` answers like `/health` (for llama-swap); thanks to @andyelka-creator for
the last two.

**v1.1.4 (fix):** a chat could stop right after the thinking when the model wrote a broken tool call: the reply was
lost without an error. It now arrives as text and is logged. Qwen tool-call parameters are accepted in any order, and
the first request after the server starts is no longer slower.

**v1.1.3 (fix):** a streamed reply with tool calls could stop partway with `Invalid diff: now finding less tool
calls!`, which ended a coding agent's turn. v1.1.3 fixes it.

**v1.1.2 (fix):** with thinking on (the default), the server put Qwen4's whole reply in the reasoning and its tool
calls never arrived as tool calls, so coding agents such as Qwen Code stopped. v1.1.2 fixes it. It also adds
`GET /metrics` (Prometheus, llama-server's metric names) and long context through the server: `-e G9_KV_HOST=1`
keeps Qwen4's KV cache in host RAM, tested to about 800K tokens. Other models are unchanged.

**v1.1.1 (fix):** v1.1 stopped with an error once a Qwen4 conversation passed 2051 tokens. v1.1.1 adds Qwen4's
sparse attention (QSA block selection, as in llama.cpp), so long prompts and chats work; 6 more Qwen4 quants are
tested; and `g9-gen --kv-host` keeps the KV cache in host RAM for up to 1M tokens of context. Speed below 2051
tokens and every other model are unchanged.
