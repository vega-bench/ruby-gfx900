# Upstream Contribution Plan (`G0ldd1/ruby-gfx906` — `v2.2.5`+)

Plan for our contributions to `G0ldd1/ruby-gfx906` following the **`v2.2.4`** release (`26383db`, 2026-12-28) and `@G0ldd1`'s **`v2.2.5`** roadmap in **Issue `#124`**.

---

## Recap: what landed in `v2.2.4`

All four of our Wave 1 PRs shipped in `v2.2.4`:
- `#105` — `mv.hip` 53-unit split (8× faster cold builds)
- `#106` — `G9_VISION_DUAL=1` (two-card GPU ViT-G/14 vision)
- `#120` — Muse Glimmer tool & JSON schema grammars + client thinking budgets (with `#102` multi-slot support)
- `#121` — `k_gl_attn_v2` packed fp16 long-context attention (`G9_GL_ATTN_V2=1`, off by default, including `@randomdreft`'s `forward_multi` commit `81990c0`)

All `#117` reproduced/engine bugs (`G1–G4`, `R1–R7`, `H1–H4`, `E01–E19`, `P1`) and shared optimisations `O1`, `O2`, `O5`, `O8` also shipped in `v2.2.4`.

---

## Operating rules & active overlaps (`#124`, `#24`)

1. **Tracks `@G0ldd1` explicitly reserved for `@brabsmit` in `#124`:**
   - **NemoChonk on two cards** (`G9_RSPLIT=0,1`, from `#112`)
   - **Running experts from system RAM** (our elastic HBM2/GTT `exp_cache` + `@glock2how`'s SpillMoe, `#116` / `#112`; note `@G0ldd1` also published a prototype `g9::ExpertOffload` on `upstream/flash-next`)
   - **Muse Glimmer's long-context attention** (decode/verify `k_gl_attn_v2` continuing from `#121` with `@randomdreft`; **prompt-side** long-context attention explicitly yielded to `@zk35-de` in `#124` on 2026-12-30, and `k_gl_attn_v2` 3/5/6/9-col block-of-3 decode PR also cleared for `@zk35-de` in `#124#issuecomment-8223239487`)
2. **Soft freeze — check with `@G0ldd1` before touching:**
   - `src/models/nemochonk` and `src/models/nemotron-cascade3` until `2.2.5` is released (`@G0ldd1`'s prompt speedups + the better parts of `@akashskypatel`'s `#126` are already integrated in `2.2.5`).
3. **Do not duplicate active `v2.2.5` / post-`2.2.5` work (updated 2026-12-31):**
   - `@G0ldd1` (`#124` Section 3): memory planner breakdown & shared memory calculation (`O4`), `ruby configure` splits/host KV/TQ4/LoRA, saved profile diff vs defaults, Web UI Performance & Diagnostics pages, clearer API errors, smaller loading buffers. Also published `upstream/flash-next` (`adfb263`, Qwen3.8-Flash-Next preview) and expanded the "Bring your own engine" plugin point to all chat models in `2.2.5`. Declined `#149` (no more `llama.cpp` ports into Ruby).
   - `@iskyun`: `#125` (Qwen3.8-27B on two cards, `RUBY_BACKEND_KEY=1`, `ruby add --args`) — pulled into `2.2.5` branch; reproduced & verified `G9_TS_KB > 1024` P2P fix on Dec 30.
   - `@urani-dev`: `#122` (`G9_RS_FFN6=1`) & `#123` (`G9_WARM=10000`) — pulled into `2.2.5` branch. Draft PR **`#131`** (`G9_GL_PF_TS16=1`, `G9_GL_TS_OVERLAP=n` — fp16 overlapped prefill sums on Glimmer `G9_TSPLIT`, +17–25 % prefill on 2×16 GB MI50, KLD PASS, in `2.2.5`).
   - `@zk35-de`: single-card Muse Glimmer speedup series — **`#132`** (`k_gl_w4` loads two activation records, +6–14 % decode, in `2.2.5`), Draft **`#134`** (stacked on `#132`: 4 waves/block for 6–16 cols, +4–8 % more decode, in `2.2.5`), **`#135`** (`gemm.hip` Q4_K/Q5_K prompt GEMMs on Q8_0 v4 + 1 min/32 weights, +11–17 % prefill), Draft **`#136`** (stacked on `#135`: `gfx906` asm integer sub-scales + 16 outlier cols, +11–39 % more prefill), **`#137`** (fuse `k_gl_w4` record packing into `q8_1` kernels, `G9_GL_REC`, +1–2 % 1-card), **`#138`** (long-context prompt attention in `attn_pf_h`: 64-row transpose padding + `k_gl_softmax_t`, +4–32 % prefill), **`#139`** (DFlash-2 speedups, in `2.2.5`), **`#142`** (`G9_PF_MIN=64`, in `2.2.5`), **`#143`** (`G9_GL_CKPT_BG`), **`#150`** (`G9_GL_CKPT_FORK` shared-prefix fork checkpoints, in `2.2.5`), **`#151`** (`k_gl_mix_row`/`k_gl_comb` prefetch & LDS weights, in `2.2.5`), and **`#152`** (`k_gl_attn_v2` 3/5/6/9-col block-of-3, in `2.2.5`).
   - `@randomdreft`: Glimmer `G9_TSPLIT` opt-in series — opened Draft **`#153`** (`G9_GL_W4_DISP=1` porting our pre-2.2 streaming `k_gl_w4` + `W4PartPool` + 32-col dispatch switches, pulled into `2.2.5` test branch; `@zk35-de` confirmed +6–22 % bit-identical on 1×MI50 from the kernel itself), plus upcoming split graphs / fused all-reduce+norm / direct record writers, and 3–4 card `G9_SPLIT` rebased onto `upstream/flash-next` (4×32 GB MI50 test planned Jan 1, Discussion `#86`).
   - `@slvragon`: native **Gemma 4 26B-A4B** engine + MTP (**`#144`** + register fix pulled into `2.2.5` branch, **`#145`** vision mmproj, **`#146`** adaptive MTP draft depth — post-`2.2.5`), **Nemotron Cascade-3** speedups (**`#147`** attention + `chunk=512` + `scan_rows` + accuracy fix, **`#148`** `SuffixIndex` 8-tok prompt-ngram drafting — pulled into `2.2.5` test branch), web console drafts (**`#154`**–**`#156`**), and 5 Python router/tool bug fixes (**`#157`**).
   - `@akashskypatel`: `#126` (long-chat parts + `1efee29` NemoChonk attention pulled into `2.2.5`), `#127` (`ccache` Docker builds, pulled into `2.2.5`), Draft **`#133`** (Fold-KV v4.4 `--kv fold` tiered sparse/4-bit Lloyd-Max + INT8 radar KV across all 5 backends, full max-context sweep running) + `#147` accuracy fix (pulled into `2.2.5`). (`#149` `llama.cpp` port batch declined by `@G0ldd1`.)
   - `@pescheck-bram`: contributor gate script (`#118`).
4. **Hardware provenance & default-off policy:**
   - Always state MI25 (`gfx900`) hardware provenance on every measurement.
   - Any new kernel or layout switch not yet verified on MI50 (`gfx906`) goes up **off by default**.
   - Do not rebase open PRs unless `@G0ldd1` asks.

---

## Wave 1 — Completed (`2026-12-29`, merged into upstream `2.2.5` branch)

### 1. `#128` (`G9_GL_TS_LM=1`) & `#129` (`G9_DFL_TS=1`) — Pulled into `@G0ldd1`'s `2.2.5` branch

- **Status (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` verified both `#128` (`pr/glimmer-ts-lm-head`) and `#129` (`pr/glimmer-dflash-ts`) on his two MI50s (identical replies whole vs split) and pulled both into his `2.2.5` branch under `@brabsmit`, off by default. He will close both PRs when `2.2.5` is released; no PR edits needed.
- **Independent 2×16 GB MI50 verification (`@urani-dev`, 2026-12-30):**
  - `#128` (`G9_GL_TS_LM=1`): **+6.6 % to +8.8 % decode** across short/long prompts with and without DFlash-2, byte-identical, VRAM balanced (`9.85/8.50 → 9.18/9.18 GB`), 17/17 unit tests pass, no crash on symmetric no-P2P cards.
  - `#129` (`G9_DFL_TS=1`): **+2.1 % decode** on top of `#128` (`38.7 → 39.5 tok/s`, draft latency `12.4 → 10.1 ms`, −19 %), another `0.8 GB` off card 0 (`10.28 / 10.08 GB`), byte-identical, 7/7 pass. Confirmed the >2,048-token hang on PR head `bd1ddc5` (fixed by `@G0ldd1` in `2.2.5`); also caught that `G9_DFL_TS=1` alone didn't print the fallback log because `tools/g9-gen.cpp:152` and `tools/g9-server-glimmer.inc:201` only populate `tg.peer` when `tsplit() && lm_split()` (explained in `pull/129#issuecomment-8219120182`, minor follow-up for post-`2.2.5`).
- **Two fixes `@G0ldd1` added in `2.2.5` (and backport status in `gfx900-mi25`):**
  1. **Asymmetric-P2P segfault (`G9_GL_TS_LM=1` with single-card drafter, plus DFlash-2 copies):** Direct cross-GPU copies fault on ROCm when only one card can reach the other's VRAM. `@G0ldd1` routed those copies through system RAM unless both cards can reach each other (plus a two-card test). **Backported to `gfx900-mi25`** (`g9::can_p2p` + pinned host-staging fallback in `glimmer.hip` `lm_head_raw` and `dflash2.hip` `ingest`/`draft_queue`).
  2. **Long-prompt (>2,048 tokens) hang in `#129` (`G9_DFL_TS=1`):** `pr/glimmer-dflash-ts` left `set_tap_enabled` inline on rank 0, so rank 1 still tried to ingest skipped early prefill chunks and waited forever. `@G0ldd1` fanned it out to both cards (covered by his two-card test); `gfx900-mi25` already had `ts_run` fan-out in `Glimmer::set_tap_enabled`.

### 2. `#124` check-in & physical 16 GB sweep — Planner fixes #1–#4 in `2.2.5`

- **Status (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` landed fixes **#1–#4** from our 2×16 GiB MI25 sweep directly in `2.2.5` (both planner and server check):
  - **#1** split-layout checkpoints stay off VRAM;
  - **#2** row-split estimate halves every matrix the engine halves;
  - **#3** `ruby configure` plans Muse Glimmer with `q8_0`, multi-slot, `mmproj`, `G9_TSPLIT`, and `G9_GL_TS_LM` (matching `g9-info`, noting DFlash-2 isn't counted yet);
  - **#4** separate `G9_PLE` accepted per engine rules;
  - **#5** tight 16 GB boundary kept intentionally as safety margin.
- No PR needed for `scripts/ruby_kit/`.

---

## Wave 2 — Sequenced PR tracks for `v2.2.5+`

### 3. `k_gl_attn_v2` follow-up (`#121`) — MI50 verification complete (2026-12-30)

- `@randomdreft` ran his 2×32 GB MI50 verification a day early (`pull/121` comment, 2026-12-30):
  - **Self-checks:** `--check-n` (0/24 diff), `--check-multi 4` (0/180 diff, max diff 0), `--check-pf` (695 pos, mean KLD `0.00055`, same top `98.7 %`), `--check-copy` (11,771 tokens, max diff 0).
  - **`g9-kld` vs llama.cpp:** `4×512` mean KLD `0.00206` vs `0.00209` off (PPL `6.378 / 6.379`), `1×12,288` mean KLD `0.00185` (PPL `3.682 / 3.682`, same top `98.2 %`).
  - **Speed (v2 off → on):** +6 % single chat @ 56K (`64.3 → 68.3 tok/s`), +7 % 4 chats @ 56K (`104.6 → 111.4`), short prose −3 % (`52.8 → 51.2`).
- **Decision (`issues/124#issuecomment-8219120130`, `pull/121#issuecomment-8219120138`):** Keep `G9_GL_ATTN_V2` opt-in for now; yielded long-context **prompt** attention to `@zk35-de`. Optional future follow-up: extending `k_gl_attn_v2` to `#108` `f16-q8_0` / `q8_0` KV if useful after `#133` Fold-KV settles.

### 4. Two-card NemoChonk (`G9_RSPLIT=0,1`) — green-lit once `2.2.5` ships

- **Confirmed (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` wants it; his prompt changes are finished and go public with `2.2.5`, and he will ping us when `2.2.5` is out so we start directly on `2.2.5`.
- **Readiness audit & rebase checklist (2026-12-30):**
  - **Upstream `v2.2.4`/`v2.2.5` layout:** pImpl `NemoChonk::Impl` (`nemochonk.{h,hip}`, `nemochonk_config.{h,cpp}`, `nemochonk_mtp.{h,hip}`), server contract `read()` / `resume()` / `state_regions()` (`tools/g9-server-solo.inc`), MTP `verify()` / `settle()` / `pair_logits()`, and `NemoChonk::fit()` / `find_draft()`.
  - **Fork (`gfx900-mi25`) verified baseline:** KLD-verified two-card trunk tensor-split + expert FFN half-split (`4096 → 2048/card`, `bench/verification/v017-nemochonk.txt`: `f16` decode mean KLD `0.001394`, same top `98.235 %`, PPL `5.0888` vs `5.0791`) plus bounded staging (`src/models/nemochonk/nemo_stage_budget.h`, `NEMO_STAGE_RESERVE`, `#20`).
  - **Port onto `2.2.5` (in-scope for upstream PR):**
    1. Two-card `G9_RSPLIT=0,1` sharding inside `NemoChonk::Impl` (attention Q/K/V/O heads, GDN projections/states, dense/shared FFN, routed expert FFN `4096 → 2048/card`) with single-card untouched when unset.
    2. Bidirectional-P2P check (`g9::can_p2p`) + mapped/pinned host-RAM fallback (matching `@G0ldd1`'s `2.2.5` `#128`/`#129` fix) so asymmetric or no-P2P pairs never fault.
    3. Preserve `g9-server-solo.inc` API (`read`/`resume`/`state_regions`), MTP `verify`/`settle`/`pair_logits`, and two-card `NemoChonk::fit()` reporting.
    4. Bounded staging headroom guard (`nemo_stage_budget.h`) when host-spilled experts are active.
    5. Verification gate: 1-card unchanged, 2-card KLD vs llama.cpp, `verify` vs `decode` bit-identity, and `G9_RS_P2P=0` host-staged test.
  - **Keep fork-only (out of upstream PR):** `CommN` 4–8 card all-reduce, `pk_vperm` / `gfx900`-only MXFP4 kernels, `kv_rotor`, and fork-specific `ExpState` (defer expert offload to Track 5 `#116` convergence).

### 5. Unified system-RAM MoE expert offloader (`exp_cache` + SpillMoe + `ExpertOffload`) — early January

- Coordinate with `@glock2how` once he returns from vacation (~2027-01-03) and `@G0ldd1` on `#116` (no new comments since Dec 28).
- **Architecture comparison & convergence design (2026-12-30):**
  - **`upstream/flash-next` (`g9::ExpertOffload`, `src/core/offload.{h,hip}`, `adfb263`):** Model-independent `OffloadSpec` (`name(il, j)`, `host_layer(il)`, `merged`, `prefill`, `max_cols`, `max_rows`), remapped-ID VRAM cache (`xc_remap`, keeping standard `W.d + e * mat_bytes` kernels untouched), async copy stream (`G9_EXP_ASYNC`, `xc_pend_`), double-buffered prefill staging (`xs_begin`/`xs_end`, `xs_dec`/`xs_dec_done`), and CPU miss tier (`G9_CPU_TIER`, `ct_begin`/`ct_end`). Currently single-card (`dev_ = hipGetDevice`), fixed post-init VRAM budget, and no cross-run profile persistence.
  - **Our `gfx900-mi25` (`g9::ExpCache`, `src/core/exp_cache.{h,hip}`, `exp_cache_plan.h`):** Fixed-address HBM2 pointer tables (`DevMat::exps`) keeping HIP decode graphs 100% valid across swaps and resizes, multi-card lockstep (`load_n` / `step_n` / `shrink_hbm_by_n` / `reclaim_hbm_n`, rank 0 drives peers so cards never diverge), persistent cross-run routing profile (`G9_EXP_PROFILE`, weighted per-layer HBM2 allocation), and elastic HBM2 slab reclaim (`G9_EXP_ELASTIC=1`, trading cold expert chunks against growing KV cache).
  - **`@glock2how`'s SpillMoe:** Host-resident expert tier and spill policies for tight-VRAM 1–2 card setups.
  - **Proposed convergence on `ExpertOffload` (avoid duplicating `offload.hip` vs `exp_cache.hip`):**
    1. Use `g9::ExpertOffload` + `OffloadSpec` as the shared core interface across Qwen4, NemoChonk, Cascade-3, and Flash-Next.
    2. Add optional **2-card lockstep** (`peer` coordinator in `xc_init`/`xc_rebalance`) so `G9_RSPLIT=0,1` cards stay symmetric and size against the fullest card + shared pinned pool.
    3. Add **persistent `G9_EXP_PROFILE`** (atomic score save/load + weighted per-layer slot counts `XCache::C` in `xc_init`).
    4. Keep **HIP decode graphs valid across swaps** by updating the fixed-address `xc_map_` device buffer (and on-device `xc_remap` lookup) in-place between steps rather than re-capturing graphs.
    5. Add opt-in **elastic chunked slabs (`G9_EXP_ELASTIC=1`)** behind `XCache::slab` so long-context KV growth can reclaim cold expert slots cleanly on 16 GiB cards.

### 6. Upstream PR audit for `ruby-gfx900` (`#131`–`#157`, audited 2026-12-31)

| PR | Author | Status | Summary | `gfx900` (MI25) Sync Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`#131`** | `@urani-dev` | Draft (in `2.2.5`) | `G9_GL_PF_TS16` + `G9_GL_TS_OVERLAP` — fp16 prefill sums with bidirectional host-RAM overlap on `G9_TSPLIT` (+17–25 % prefill on no-P2P 2×16 GB MI50) | **Ported opt-in (`G9_GL_TS_OVERLAP`, default `0`):** Fork already runs `pf_f16` + fused `k_gl_ts_mix_h` fp16 all-reduce by default. Adapted chunked bidirectional host-RAM overlap to `k_gl_ts_mix_h_ovl` and ABBA-tested on `2×MI25` (`toaster`, Gen3 x16, 75 W): bit-identical (`0/233` mirror diffs, exact `pp4096` hash `0085c3690fbd11fe`), flat at `pchunk=1024` (`23,316 → 23,300 ms`, `175.8 → 176.0 tok/s`) and +3.3 % slower at `pchunk=512` (`21,884 → 22,610 ms`) because fp16 exchange is only ~2 % of prefill on Gen3 x16. Kept opt-in (`0`) for narrow no-P2P links (Gen3/Gen4 x4). |
| **`#132`** | `@zk35-de` | Open (in `2.2.5`) | `k_gl_w4` loads 2 activation records at once (`v_dot4` path, `NT >= 4`, +6–14 % decode) | **Already covered on `gfx900`:** Fork's default `k_gl_w4_f16` already ships `G9_GL_W4_DB=1` (`gl_cols_f16<2>`). Optional parity port for `k_gl_w4` fallback only. |
| **`#133`** | `@akashskypatel` | Draft | Fold-KV v4.4 (`--kv fold`) tiered sparse/3-4-bit Lloyd-Max + INT8 radar KV across all 5 backends (+3,849 LOC) | **Monitor:** Uses `__gfx906__` `v_dot4_i32_i8` (`fold_sdot4`) for radar scoring and is pending max-context sweep. Wait until finalized upstream; if merged, evaluate `g9_sdot4`/fp16 radar vs fork's `kv_rotor`. |
| **`#134`** | `@zk35-de` | Draft (in `2.2.5`) | `k_gl_w4` 4 waves/block (2 partial sums/wave) for 6–16 cols (`G9_GL_W4_WAVES`, bit-identical, +4–8 % over `#132`) | **Measured & rejected on `k_gl_w4_f16` (`gfx900`):** Prototyped and ABBA-tested `G9_GL_W4_WAVES=4` on `2×MI25` (`toaster`, 75 W): bit-identical (`0/84` verify-vs-decode diffs, identical hashes across `nt=1,6,8,12,16` & DFlash-2), but flat-to-slower (`nt=6`: −0.5 %, `nt=8`: +1.9 %, `nt=12`: −1.3 %, **`nt=16`: `98.76 → 105.41 ms`, +6.7 % slower**, `DRAFT nw=8`: +4.4 % slower) because `red[16][8*64]` = 32 KiB LDS drops 4-wave occupancy from 4 to 2 waves/EU. Reverted from `gl_w4.hip`. |
| **`#135`** | `@zk35-de` | Open | `gemm.hip` Q4_K/Q5_K prompt GEMMs on Q8_0 v4 (`k_mmq_sg`/`k_mmq_pf`) + 1 min/32 weights (+11–17 % prefill) | **Skip for `gfx900` default:** Targets `G9_GEMM_I8=1` (`v_dot4`); `gfx900` defaults to `G9_GEMM_I8=0` (`v_pk_fma_f16` + rocBLAS). |
| **`#136`** | `@zk35-de` | Draft | `gemm.hip` integer sub-scales + 16 outlier cols (`mmq_sg_asm.py`, `mmq_sgs_asm.inc`, +4,237 LOC, 1×MI50) | **Skip (`gfx906`-only asm):** Hand-tuned `gfx906` `v_dot4` assembly for single-card `G9_GEMM_I8=1`; does not apply on `gfx900`. |
| **`#137`** | `@zk35-de` | Open | Fuse `k_gl_w4` record packing into `q8_1` kernels (`G9_GL_REC`, +1–2 % 1-card) | **Already surpassed on `gfx900`:** Fork's `w4y_direct` (`glw4::store_f4_h` / `store_lane_h`) already fuses half2 record packing directly into norm, `k_gl_ts_mix_row4`, `k_gl_comb`, `k_gl_silu_w4y`, and `dflash2` on both 1-card and 2-card `G9_TSPLIT`. |
| **`#138`** | `@zk35-de` | Open | `attn_pf_h` long-context prompt attention: 64-row transpose padding (`G9_GL_TRPAD`) + fused transposed softmax (`k_gl_softmax_t`, `G9_GL_PF_SMT`, +4–32 % prefill) | **Surpassed on default `gfx900`, low-risk fallback:** Fork's default `k_gl_flash_attn` (`G9_GL_ATTN_FA=1`, `v_pk_fma_f16`) avoids `as_`/`ap_` materialization and transpose altogether for `G ∈ {16,8,4,2}`. Worth syncing only for the `G9_GL_ATTN_FA=0` rocBLAS fallback. |
| **`#139`** | `@zk35-de` | Open (in `2.2.5` test branch) | Faster Muse Glimmer DFlash-2 drafter (`k_topk1` 2-scan bound filter, variable block rows + `k_attn<8>`, 20-pass `Worth` pause, adaptive draft length `G9_GL_DRAFT_LEN`; +14–17 % decode on 1× MI50). `@G0ldd1` hand-merged `#139` onto `#129` (`k_topk1` keeps split-vocab offset). | **Ported & verified on 2× MI25 (`G9_TSPLIT=0,1`, both `G9_DFL_TS=1` and `0`, `G9_GL_GRAPH=1`, `job-20261230-173329-ae3fbc`):** Adapted 2-scan `k_topk1` with split-vocab `v_off`, variable `tb` (`G9_DFL_VAR_TB=1`) across all 5 layers (`k_attn<8/16>`, `k_f16_v4<8,8/16>`, `k_dfl_ts_conv0_h`/`1_h`, `Graphs` keyed by `(tb, nh)`), plus `GlDraftLen` snapped to `GlDflCtl::W` and `GlDraftWorth` (`test_draftlen` pass). Bit-identical across all 6 arms (`w15`, `GEN_free`, `GEN_struct`); cuts draft latency **−28 % to −34 %** at `w3..w7` and **−16 %** at `w11` on `G9_DFL_TS=1` (`11.84 → 8.50 ms`, `12.16 → 7.99 ms`, `12.37 → 9.00 ms`, `14.17 → 11.93 ms`) and **−25 % to −33 %** on `G9_DFL_TS=0`. |
| **`#142`** | `@zk35-de` | Open (in `2.2.5` test branch) | Raise 1-card Muse Glimmer decode-path short-follow-up threshold from 24 → 64 tokens (`G9_PF_MIN`, skips prompt GEMM floor; 2× faster on 26–49 tok follow-ups; 2-card stays at 24). | **Evaluate after `2.2.5`:** Fork already ships `G9_GEMM_SKINNY=1` (`d14d710`) with an MI25 crossover table for small-token prefill; compare `G9_PF_MIN=64` vs `G9_GEMM_SKINNY=1` on `gfx900` before adopting. |
| **`#143`** | `@zk35-de` | Open | Background host-RAM checkpoint copy for 1-slot/1-card Muse Glimmer (`G9_GL_CKPT_BG`, ~30 ms off short-turn latency, costs 142 MB VRAM while copying). | **Low priority for 2×16 GB MI25:** Guarded to 1-slot/1-card only (off on `G9_TSPLIT` and tight VRAM `<1 GB` free). Easy low-risk sync if merged upstream. |
| **`#144`** | `@slvragon` | Draft (post-`2.2.5`; register fix in `2.2.5`) | Native **Gemma 4 26B-A4B** engine + MTP head (`src/models/gemma4/`, 1×32 GB MI50, 216.4 tok/s decode with MTP, 1,933 tok/s pp8192). `@G0ldd1` welcomed it for post-`2.2.5` rebase. | **Not directly testable on 16 GB MI25 (`gfx900`) yet:** Engine is single-card 32 GB only (`UD-Q4_K_XL` ~17–18 GB weights + head + 223 MB ring + f16 KV ≈ 25 GB @ 262K ctx, no multi-card split) and calls `gfx906`-only `__builtin_amdgcn_sdot4` directly (`gemma4.hip:629`). Re-evaluate for `gfx900` port / 2-card split after `#144` rebases onto `2.2.5` and lands upstream. |
| **`#145` / `#146`** | `@slvragon` | Drafts (stacked on `#144`) | Gemma 4 `mmproj` vision (`#145`, 2.1 s → 0.9 s) and adaptive MTP draft depth (`#146`). | **Defer with `#144`:** Evaluate alongside Gemma 4 once `#144` lands post-`2.2.5`. |
| **`#147`** | `@slvragon` (+ `@akashskypatel` fix) | Draft (in `2.2.5` test branch) | Nemotron Cascade-3 faster prompts & long-chat decode: lane-per-key `attention_keys` + `attention_sum` (`G9_CASCADE_KEYS=0` off), `chunk` 128 → 512, `G9_CASCADE_GEMM` on by default ≥16 tok, register-resident Mamba `scan_rows` (494-tok prefill ~2× faster on 1×MI50). | **High-value sync candidate for `gfx900`:** Pure HIP/register attention and Mamba scan without `gfx906`-only asm; port once `2.2.5` tags (or backport onto our `cascade.hip` port `25281b2`). |
| **`#148`** | `@slvragon` | Draft (in `2.2.5` test branch) | Nemotron Cascade-3 `SuffixIndex` prompt-ngram drafting checked 8 tokens/pass in a decode graph with Mamba state rollback (+~48 MB scratch, stays 212 MB in `2.2.5`). | **Good sync candidate:** Model-level speedup for repetitive/agent outputs with zero overhead when no ngram matches; port with `#147` after `2.2.5`. |
| **`#149`** | `@akashskypatel` | Open (**declined by `@G0ldd1`**) | Batch port of 7 `llama.cpp` HIP/KV/ROCm optimizations. | **Skip:** Declined upstream (`#124#issuecomment-8249802236`: no more `llama.cpp` ports into Ruby). |
| **`#150`** | `@zk35-de` | Open (in `2.2.5` test branch) | Muse Glimmer server automatic fork checkpoint (`G9_GL_CKPT_FORK`, 132 LOC): saves a 512-aligned checkpoint where two chats sharing a system prompt diverge (cuts 3rd+ chat prompt read 10×). | **Good low-risk sync candidate:** Pure server/checkpoint logic (`ckpt.{h,cpp}`, `g9-server-glimmer.inc`); applies cleanly to `gfx900`. |
| **`#151`** | `@zk35-de` | Open (in `2.2.5` test branch) | `k_gl_mix_row` multi-block load-ahead + `k_gl_comb` shared-LDS chunk weights & 8-chunk loads + DPP `q8_1` reductions (bit-identical, +5–7 % 1-card plain decode). | **Partially covered / audit for 1-card:** Fork already has 8-chunk pipelined `k_gl_comb` (`d1b85d8`) and fused `k_gl_ts_mix_row4` on 2 cards. Check `k_gl_comb` shared-LDS chunk weights + `k_gl_mix_row` multi-block prefetch for 1-card / non-fused paths (verify DPP lanes on `gfx900`). |
| **`#152`** | `@zk35-de` | Open (in `2.2.5` test branch) | `k_gl_attn_v2` uses 3-column blocks for `nt ∈ {3, 5, 6, 9}` (4 LOC, bit-identical, +~1 % with DFlash-2). | **Easy zero-risk port:** Fork's `gl_with_block` (`src/models/muse-glimmer/glimmer.hip:2607`) currently only dispatches `TB ∈ {1, 2, 4}` for `G=16`; adding `TB=3` for `{3,5,6,9}` is trivial and bit-identical. |
| **`#153`** | `@randomdreft` | Draft (in `2.2.5` test branch) | `k_gl_w4o` + `G9_GL_W4_DISP=1` (off by default): ports our pre-2.2 streaming 4-wave `k_gl_w4` + `W4PartPool` + `G9_GL_W4_P2` / `PF` / `WIDE=32` switches (`@zk35-de` measured +6–22 % bit-identical on 1×MI50 from the kernel itself). | **Already in fork (`09c6b07`, `c013e63`):** Derived from our Dec 25 `gfx900` tree (and `gfx900` defaults to `k_gl_w4_f16`). No sync needed. |
| **`#154`–`#156`** | `@slvragon` | Drafts (post-`2.2.5`) | Web console UX: mobile layout & light/dark toggle (`#154`), 5-language i18n (`#155`), Playground thinking level & send button (`#156`). | **Optional UI sync:** Pure `scripts/ruby_kit/web/` + `console.py`; sync if merged upstream. |
| **`#157`** | `@slvragon` | Draft | Five Python bug fixes (`ruby_router.py`, `ruby_ops.py`, `ruby.py`, `ruby_kit/`): GET diagnostics bypass `RUBY_ADMISSION_QUEUE` slot wait, `ruby doctor --fix` clears `mtp_file`, `ruby profile import`, etc. (155 LOC + tests). | **Worth syncing:** Test-backed Python bug fixes that apply identically on `gfx900`. |

### 7. `#117` shared optimisations & open PRs (opened `2026-12-30`, accepted onto `2.2.5` test branch)

Implemented on `gfx900-mi25` and opened on `G0ldd1/ruby-gfx906` from clean branches rebased onto `upstream/main` (`v2.2.4` `26383db`):
- **PR `#140` (`pr/qsa-audit-multigpu`, `5c1b957`):** Per-device `QsaAudit` scratch (`src/models/qwen4/qsa_audit.h`) fixing multi-GPU `G9_QSA_AUDIT=1` cross-device memory access. **Accepted as-is onto `@G0ldd1`'s `2.2.5` test branch** (`pull/141#issuecomment-8232959656`, 2026-12-30; CPU checks pass, GPU run next, no rebase needed).
- **PR `#141` (`pr/issue117-o3-o6-o7`, `9d39d9f`):**
  - **`O3`** — Reuse sampler candidate/scratch buffers (`src/text/text.cpp`).
  - **`O6`** — Avoid repeated streaming parser work (`tools/g9-stream.h` unchanged-partial skip + cached lenient fallback, `tools/g9-server.cpp` empty-parser fast path, plus `tools/g9-stream-test.cpp` regression test).
  - **`O7`** — Skip redundant packing writes (`src/core/repack.cpp` `v4_pack` inline tail zeroing — `@G0ldd1` verified byte-exact on 1,728 random matrices) and unused INT8 GEMM scratch (`src/kernels/gemm.hip`).
  - **Accepted onto `@G0ldd1`'s `2.2.5` test branch** with two small fixes on top (**backported to `gfx900-mi25`**): (1) empty-parser fast path now falls back to `common_chat_parse` on cut-off or invalid UTF-8 (`parse_content_or_chat` + differential test in `g9-stream-test.cpp`); (2) `Sampler::cand_` always holds at least 1 `llama_token_data` entry (`cand_buf` clamps `max(n, 1)`) so its pointer is never null.
*(Skip `O4` unless `@G0ldd1` asks — it directly overlaps `#124` Section 3 "One shared memory calculation for the planner and the engine".)*

---

## Keep fork-only in `ruby-gfx900` (do NOT PR upstream right now)

| Feature | Reason |
| :--- | :--- |
| **`gfx900` / Vega 10 kernel ports** (`mv_gfx900.hip`, `g9_sdot4`, `v_pk_mad_i16`) | Upstream targets `gfx906`. |
| **3–8 card `CommN` & replica groups** | `#24` limits upstream to ≤2 cards. |
| **`kv_rotor` (4-bit rotated KV)** | Upstream uses `--kv tq4` (`gfx906` `v_dot4`) and Glimmer `f16-q8_0`/`q8_0` (`#108`). |
| **`tune/autotune.py`** | Keep fork-only unless upstream wants it alongside `ruby bench` / `ruby profile`. |
| **`bench/gl-draft-ctl` (`GlDflCtl`)** | Hold unless `@randomdreft`'s MI50 4-arm comparison shows >2% geomean gain over `#101`. |

---

## Next-step checklist

- [x] Post **Draft 1** reply to `@urani-dev` in Discussion `#59` (coordinate `G9_GL_TS_LM` + `G9_DFL_TS`).
- [x] Post **Draft 2** check-in comment on Issue `#124` ("Coming in 2.2.5").
- [x] Push `pr/glimmer-ts-lm-head` and open PR `#128` (`G9_GL_TS_LM=1`, off by default) → **merged into upstream `2.2.5` branch**.
- [x] Push `pr/glimmer-dflash-ts` (`bd1ddc5`, `G9_DFL_TS=1`, off by default) and open Draft PR `#129` stacked on `#128` → **merged into upstream `2.2.5` branch**.
- [x] Run `v2.2.4` `ruby plan` 16 GB MI25 validation + post-`#92` Inkling IQ3_S check (`#124`, `#24`) → **planner fixes #1–#4 merged into upstream `2.2.5` branch**.
- [x] Backport `@G0ldd1`'s bidirectional-P2P + host-staging fallback to `gfx900-mi25` (`src/core/device.h`, `glimmer.hip`, `dflash2.hip`).
- [x] Record `@randomdreft`'s `#121` MI50 + 12K `g9-kld` results, yield Glimmer long-context **prompt** attention and `k_gl_attn_v2` 3/5/6/9-col decode passes to `@zk35-de` (`#124`), and acknowledge `@urani-dev`'s `#128`/`#129` MI50 pass (`#129`).
- [x] Audit upstream PRs `#131`–`#138` for `gfx900` compatibility (`#131` host overlap & `#134` 4-wave `k_gl_w4_f16` identified as top adapt candidates).
- [x] Verify rebased `gfx900-mi25` (`9511a5f` + `#22`–`#24`) on `2×MI25` (`toaster`): `g9-device-test` 27/27, `g9-comm-n-test` 39/39, `test_glimmer_state` (`mirror`/`draft`/`ckpt`/`rewind` + `G9_DFL_TS=0`) all 0 failures under `G9_TSPLIT=0,1 G9_RS_P2P=0` `[tensor-split, host-staged]`.
- [x] Prototype & ABBA-benchmark `#134` (`k_gl_w4_f16` 4 waves/block: bit-identical but +6.7 % slower at `nt=16` due to 32 KiB LDS occupancy → reverted) and `#131` (`G9_GL_TS_OVERLAP` in `k_gl_ts_mix_h`: bit-identical, flat on Gen3 x16 → kept opt-in default `0` for narrow no-P2P links).
- [x] Opened upstream PRs `#140` (`pr/qsa-audit-multigpu`, `5c1b957`) and `#141` (`pr/issue117-o3-o6-o7`, `9d39d9f`) on `G0ldd1/ruby-gfx906` and posted check-in comment on `#124` → **both accepted onto `@G0ldd1`'s `2.2.5` test branch** (`#141` UTF-8 & non-null sampler buffer fixes backported to `gfx900-mi25`).
- [x] Complete `v2.2.5` Wave 2 readiness audit for two-card NemoChonk (`G9_RSPLIT=0,1`), `#116` MoE expert-offload convergence (`ExpertOffload` + `ExpCache` + SpillMoe), and `#142`–`#157` (`Gemma 4`, Cascade-3 `#147`/`#148`, Glimmer `#150`–`#153`, console/tools `#154`–`#157`).
- [x] Replied to `@randomdreft` on `#124` (`issuecomment-8253283988`, 2026-12-31) detailing the Dec 25 tree vs `v2.2.4` two-card Glimmer diffs (`prefill_chunk=1024` / `GTS_FLOATS=1<<22`, `G9_GL_GRAPH` + `k_gl_attn_v2`, pipelined `k_gl_comb`, `G9_GL_TS_F16`, and fork-only DFlash-2 graphs / fused fp16 P2P+conv / direct `w4y`).
- [ ] Port quick `gfx900` wins from `#152` (`k_gl_attn_v2` 3-col block), `#150` (`G9_GL_CKPT_FORK`), `#157` (Python router/doctor fixes), and evaluate `#147`/`#148` (Cascade-3) once `2.2.5` tags.
- [ ] Start two-card NemoChonk (`G9_RSPLIT=0,1`) PR once `2.2.5` is tagged/released (plus minor `tg.peer.dev1` fallback-log fix for `G9_DFL_TS=1` if still needed).
- [ ] Coordinate on `#116` (`SpillMoe` / `exp_cache` / `flash-next`'s `g9::ExpertOffload`) once `@glock2how` returns (~2027-01-03).
