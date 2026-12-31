# Upstream `v2.2.5`: drafts & posted record

Coordination comments and PR descriptions for `G0ldd1/ruby-gfx906` following `v2.2.4` (`26383db`, 2026-12-28), Issue `#124`, and Discussion `#59`.
- **Posted 2026-12-29:** PR `#128` (`pr/glimmer-ts-lm-head`), Draft PR `#129` (`pr/glimmer-dflash-ts`, stacked on `#128`), Discussion `#59` reply (`discussioncomment-20871220`), Issue `#124` check-in (`issuecomment-8185689808`) & 16 GB validation sweep.
- **Outcome (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` pulled both `#128` and `#129` (off by default, verified identical replies on 2×MI50) plus planner fixes #1–#4 into his `2.2.5` branch, caught & fixed an asymmetric-P2P segfault and a >2,048-token `#129` `set_tap_enabled` hang, and green-lit two-card NemoChonk right after `2.2.5` ships.
- **Posted 2026-12-30:** Issue `#124` coordination replies (`issuecomment-8219120130` yielding Glimmer long-context prompt attention to `@zk35-de`, `issuecomment-8223239487` clearing `k_gl_attn_v2` 3/5/6/9-col block-of-3 decode PR for `@zk35-de`), PR `#121` thank-you to `@randomdreft` (`issuecomment-8219120138`), PR `#129` thank-you & `tg.peer` log note to `@urani-dev` (`issuecomment-8219120182`).
- **Posted 2026-12-31:** Issue `#124` reply to `@randomdreft` (`issuecomment-8253283988`) detailing the Dec 25 tree (`c7d39de`) vs `v2.2.4` two-card Glimmer diffs explaining the 56K prefill, verify-pass, and DFlash-2 gaps.

---

## Draft 1: reply to `@urani-dev` in Discussion `#59`

<!-- BEGIN 1 -->

@urani-dev Thanks so much for building and benchmarking `gfx900-mi25` on your two 16 GB MI50s — seeing plain decode jump `36.0 → 51.2 tok/s` (+42 %) and DFlash-2 `84.3 → 107.4 tok/s` (+27 %) on a 40-request agent replay (and +8 % byte-identical from the `lm_head` split alone!) is awesome validation.

Yes, I'd love to send both upstream in two clean, opt-in PRs on top of `v2.2.4` — and I'd gladly take you up on testing them on your two 16 GB MI50s:

1. **`G9_GL_TS_LM=1` (split `output.weight` across both cards, off by default):** I just prepared a clean branch off `v2.2.4` (`pr/glimmer-ts-lm-head`, covering `decode` / `forward_n` / `forward_multi` / `prefill(..., all_logits)` / `argmax_rows` / `topk_rows` / `lm_head_raw` / `fit_glimmer_est` & `fit_glimmer_ctx`, bit-identical logits/argmax/top-k, and freeing ~378 MB on card 0). Happy to open that PR right away so you can verify it on your 2×16 GB MI50s (or compare against your patch if you hit any edge case I missed!).
2. **`G9_DFL_TS=1` (two-card DFlash-2 drafter, off by default):** Stacked on top of `G9_GL_TS_LM`, adapted cleanly to `v2.2.4`'s `G9_DFL_COMPACT` and multi-slot `forward_multi` taps without carrying our fork's `gfx900`-specific `w4y_direct` kernels.

(On why replies differed between `2.2.3` and `gfx900-mi25` on `1837675`: my fork had `k_gl_attn_v2` on by default plus fused `w4y_direct` / `k_gl_w4_f16` rounding differences — whereas `G9_GL_TS_LM` by itself is bit-identical, just like you saw!)

<!-- END 1 -->

---

## Draft 2: check-in comment on Issue `#124` ("Coming in 2.2.5")

<!-- BEGIN 2 -->

Congrats on shipping `2.2.4` — thanks for pulling `#105`, `#106`, `#120`, and `#121` (with @randomdreft's `forward_multi` commit) in so cleanly!

Checking in on coordination for `2.2.5`:

1. **Reserved tracks (`NemoChonk two-card`, `system-RAM expert cache / SpillMoe`, `k_gl_attn_v2`):**
   - Holding all changes to `src/models/nemochonk` until you've finished comparing your `2.2.5` prompt speedup branch against `#126`. Let me know whenever it's clear to start the two-card `G9_RSPLIT=0,1` PR on top.
   - For system-RAM expert offloading, I'll coordinate with @glock2how once he's back from vacation so SpillMoe (`#116`) and our elastic HBM2/GTT `exp_cache` converge into one clean shared offloader.
   - For `k_gl_attn_v2` (`#121`), waiting on @randomdreft's Dec 31 two-MI50 `g9-kld` (4×512 + 12K) and speed run before proposing any follow-up.
2. **Muse Glimmer two-card `G9_GL_TS_LM=1` (and follow-up `G9_DFL_TS=1`):**
   - Following up on @urani-dev's two-16 GB-MI50 results in `#59` (he isolated our split `lm_head` on 2.2.3 and measured +8 % plain decode with byte-identical replies, and offered to test both on his 2×16 GB MI50s), I've prepared a small, off-by-default PR for `G9_GL_TS_LM=1` on top of `v2.2.4` (splits `output.weight` across both cards, frees half of it on card 0, bit-identical). Does that clash with anything in your `2.2.5` branch, and would you like it now or after `2.2.5`?
3. **Physical 16 GB testing (*Where you can help*):**
   - Happy to run `v2.2.4` `ruby plan` memory checks against actual VRAM usage on my physical 16 GB MI25s (`gfx900`, single-card and two-card splits, clearly marked as `gfx900`) and report any discrepancies here, along with post-`#92` Inkling 2 Mini IQ3_S speed numbers for `#24`.

<!-- END 2 -->

---

## Draft 3: PR description for `pr/glimmer-ts-lm-head` (`G9_GL_TS_LM=1`, off by default)

**Title:** `glimmer: split output.weight across two cards on G9_TSPLIT (G9_GL_TS_LM=1, off by default)`  
**Base:** `main` (`v2.2.4`, `26383db`) · **Head:** `pr/glimmer-ts-lm-head` (`7cb8799`)

<!-- BEGIN 3 -->

Adds an opt-in switch **`G9_GL_TS_LM=1` (off by default)** for Muse Glimmer two-card tensor split (`G9_TSPLIT=a,b`) that splits `output.weight` evenly across both cards instead of holding the full output head on card 0.

### Why
- **Speed:** Halves `lm_head` matvec work per decode / verify / batched pass. In Discussion `#59`, @urani-dev isolated this change on two 16 GB MI50s (`gfx906`, `v2.2.3`) and measured **+8 % plain decode** (`39.8 / 39.9 → 43.2 / 42.8 tok/s`) with **byte-identical replies**.
- **16 GB card VRAM balance:** Moves half of `output.weight` (~378 MB at Q8_0) and half of the `logits_` buffer off card 0 onto card 1, raising the maximum `--ctx` on tight 2×16 GB cards.
- **Bit-identical outputs:** Each rank computes its own half of the vocabulary (`[0, V/2)` and `[V/2, V)`), and `argmax_rows` / `topk_rows` merge both halves with the exact same tie-breaking rule (lower token id wins).

### What changed
- **`src/models/muse-glimmer/glimmer_ts.h`:** Adds `glimmer_ts_lm_on()` (`G9_GL_TS_LM=1`, off by default); slices `output.weight` along dim 1 when enabled and `n_vocab` is even; keeps tied `token_embd.weight` and odd-vocab models on rank 0.
- **`src/models/muse-glimmer/glimmer.h`, `src/models/muse-glimmer/glimmer.hip`:**
  - `G9_GL_TS_LM=0` (default): untouched code path.
  - `G9_GL_TS_LM=1` with `G9_TSPLIT=a,b`: allocates `nb_ × (n_vocab / 2)` logits on each rank; updates `k_gl_argmax` and `k_gl_topk` with `v_off` (plus rank-local max values for `argmax_rows`); merges both ranks in `argmax_rows` (up to `BMAX = 64` for `forward_multi`) and `topk_rows`; stages rank 1 host copies in `row_to_host` and `pass_head(..., host)` so the two cards never DMA concurrently into overlapping 4 KiB pages; updates `lm_head_raw` to run both halves asynchronously into rank 1's `lmraw_` staging buffer (never clobbering rank 1's `logits_`) and `hipMemcpy2DAsync` rank 1's columns back so single-card DFlash-2 works transparently.
- **`src/core/fit.cpp`:** Updates `fit_glimmer_est` and `fit_glimmer_ctx` (`wide` multi-slot logit rows) so card 0 and card 1 VRAM estimates reflect split `output.weight` and `logits_` when `G9_GL_TS_LM=1`.
- **`docs/muse-glimmer.md`:** Documents `G9_GL_TS_LM` (default `0`).
- **`tests/test_glimmer_ts_lm.cpp`, `CMakeLists.txt`:** CPU unit test for `glimmer_ts_lm_on`, `glimmer_ts_slice`, `glimmer_skip` (including odd-vocab and tied fallback), and split argmax / top-K tie-breaking + NaN merge.

### Verification (ROCm 6.3.4 `gfx906` compile + CPU unit tests)
- **Real ROCm 6.3.4 `gfx906` build (`/opt/rocm/llvm/bin/clang++ --offload-arch=gfx906 -Wall -Wextra`):** `src/models/muse-glimmer/glimmer.hip.o` (1.2 MB) and `src/core/fit.cpp.o` (92 KB) compiled cleanly with 0 errors and 0 new warnings.
- **CPU unit tests (ROCm 6.3.4 `clang++`):**
  - `test_glimmer_ts_lm`: **17 / 17 PASS** (default off, `G9_GL_TS_LM=0/1`, `glimmer_ts_slice`, `glimmer_skip`, tied/odd-vocab fallbacks, split argmax & top-K tie-breaking + NaN merge)
  - `test_draftlen`, `test_turn`, `test_share`: **all PASS**
- **Hardware note:** This `v2.2.4` PR branch has not been run on physical MI50 (`gfx906`) hardware yet (staying off by default until verified on two MI50s; @urani-dev already confirmed +8 % byte-identical plain decode from the same `output.weight` split on two 16 GB MI50s in `#59`, and the same split logic has been running on physical 2×16 GB MI25 `gfx900` cards in our fork).

<!-- END 3 -->

---

## Draft 4: PR description for stacked `pr/glimmer-dflash-ts` (`G9_DFL_TS=1`, off by default, stacked on `#128`)

**Title:** `glimmer: two-card DFlash-2 drafter on G9_TSPLIT (G9_DFL_TS=1, off by default)`  
**Base:** `main` (stacked on `#128`, `7cb8799`) · **Head:** `pr/glimmer-dflash-ts` (`bd1ddc5`) · **Mark as Draft** until `#128` lands / MI50-measured

<!-- BEGIN 4 -->

Stacked on top of `#128` (`G9_GL_TS_LM=1`). Adds an opt-in switch **`G9_DFL_TS=1` (off by default)** that tensor-splits the Muse Glimmer DFlash-2 drafter across both cards of `G9_TSPLIT=a,b` (requires `G9_GL_TS_LM=1`; if set without `G9_GL_TS_LM=1`, logs a note and falls back cleanly to card 0).

### Why
- **Speed on two cards:** Splits all 5 DFlash-2 layers (Q4_K projections, attention heads `NH/2` & `NKV/2`, FFN `F/2`, BF16 `conv_proj` K-dimension, `fc.weight` K-dimension, and each rank's half of `output.weight` + `k_topk1`/`k_topk2`) across both cards in parallel, transferring only `nr × 16` top-K candidates from card 1 to card 0 for `k_topk_merge` + `k_lattice`.
- **16 GB card VRAM balance:** Moves ~half of the DFlash-2 weights, scratch buffers, and per-slot context rings off card 0 onto card 1, giving tight 2×16 GB cards significantly more room for `--ctx` and `--slots`.
- **Compatible with `v2.2.4` features:** Preserves `#110` (`G9_DFL_COMPACT` compact `tb = nr + 1` body & `nr` head), `#102` (`forward_multi` batched multi-slot tap ingestion without cross-card tap copies), `#107` (`G9_GL_PREFIX_SHARE` dual-ring `copy_ctx`), and `#90` (checkpoints & `ConvArchive` of both `ring` and `ring1`).

### What changed
- **`src/models/muse-glimmer/glimmer.{h,hip}`:** Exposes `peer_device()`, `v_loc_rank()`, `v_off_rank()`, `ts_sum_ext()`, `ts_exec()`, `lm_head_local_rank()`, `set_tap_both()`, `set_on_tap_rank()`, and `tap_buffer_rank()`. When `tap_both_` is enabled, card 1 captures taps from its identical mirrored residual stream locally (zero PCIe copy for taps) and runs `ingest_rank` concurrently inside `ts_run`.
- **`src/models/muse-glimmer/dflash2.{h,hip}`:**
  - Adds `DFlash2Peer`, dual-rank `DFlash2Ctx` (`ring` + `ring1`, 4-field `Bounds`), `DFlash2Drafter::split_on()` (default `0`), `split_bytes()`, `alloc_ctx()`, `copy_ctx()`, and `ingest_rank()`.
  - Parameterizes `k_glu`, `k_qk`, `k_store`, `k_attn`, `k_merge`, `k_bf16_v4` (`x_off`/`x_ld`), and `k_topk1` (`v_off`); adds `k_taps_q8` (slicing `[0, TW/2)` / `[TW/2, TW)`) and `k_topk_merge` (32-thread exact two-rank merge into `TOP = 16`).
  - Handles both published BF16 drafters (K-split `conv_proj` with `ts_sum`) and TQ1_0 repacks (unsplit `conv_proj` on both ranks without extra `ts_sum`).
  - `G9_DFL_TS=0` (default): untouched single-card drafter path.
- **`src/core/fit.cpp`:** Accounts for split drafter weights, scratch, and per-slot rings (`DFlash2Drafter::split_bytes`) in `fit_glimmer_est` when `G9_DFL_TS=1` and `G9_GL_TS_LM=1`.
- **`tools/g9-server-glimmer.inc`, `tools/g9-gen.cpp`, `tests/test_glimmer_state.cpp`:** Wires `DFlash2Peer` hooks, dual-rank `alloc_ctx`/`copy_ctx` (for checkpoints, `ConvArchive`, and `G9_GL_PREFIX_SHARE`), and parallel `on_tap_rank` ingest.
- **`docs/muse-glimmer.md`, `tests/test_dflash2_ts.cpp`, `CMakeLists.txt`:** Documents `G9_DFL_TS` (default `0`) and adds CPU unit test for `split_on`, dual-rank `DFlash2Ctx` bounds/reset, and `k_topk_merge` tie-breaking + sentinel padding.

### Verification (ROCm 6.3.4 `gfx906` compile + CPU unit tests)
- **Real ROCm 6.3.4 `gfx906` build (`/opt/rocm/llvm/bin/clang++ --offload-arch=gfx906 -Wall -Wextra`):** All 6 modified translation units compiled cleanly with 0 errors and 0 new warnings:
  - `src/models/muse-glimmer/glimmer.hip.o` (1.2 MB)
  - `src/models/muse-glimmer/dflash2.hip.o` (408 KB)
  - `src/core/fit.cpp.o` (92 KB)
  - `tools/g9-gen.cpp.o` (287 KB)
  - `tools/g9-server.cpp.o` (4.6 MB)
  - `tests/test_glimmer_state.cpp.o` (93 KB)
- **CPU unit tests (ROCm 6.3.4 `clang++`):**
  - `test_glimmer_ts_lm`: **17 / 17 PASS**
  - `test_dflash2_ts`: **7 / 7 PASS**
  - `test_draftlen`, `test_turn`, `test_share`: **all PASS**
- **Hardware note:** Not yet benchmarked on physical MI50 (`gfx906`) hardware; keeping as Draft / off by default pending two-MI50 verification (e.g. @urani-dev's 2×16 GB MI50 test pass from `#59`).

<!-- END 4 -->

---

## 5. Issue #124 follow-up — Physical 16 GB card (`2×16 GiB MI25`) validation of `ruby configure` / `ruby plan` vs `fit.cpp` vs actual VRAM + tight-VRAM switching

**Target:** `https://github.com/G0ldd1/ruby-gfx906/issues/124`

<!-- BEGIN 5 -->
Ran a physical 16 GB validation sweep for the `A real 16 GB card` and `Switching models when memory is tight` items on our `2×16 GiB MI25 (gfx900)` box (`ROCm 6.3.4`, `amdgpu` Linux 7.0.0).

**Provenance / methodology:**
- Physical VRAM per card: **`15.984 GiB` (`17.163 GB`)** total, **`0.008 GiB`** idle (`hipMemGetInfo` idle free: `15.826 GiB`).
- `ruby configure --json --vram 16` / `--vram 16,16` and `ruby plan` ran directly from **stock upstream `v2.2.4` (`26383db`)**.
- Because stock `v2.2.4` refuses `gfx900` at runtime, engine `fit.cpp` + actual GPU allocation/prefill/decode measurements ran via a standalone `g9core` probe built from our `gfx900` port of `v2.2.4` (`sync/upstream-v2.2.4`, same `fit.cpp` formulas and buffer allocations as `v2.2.4`), sampling `/sys/class/drm/card*/device/mem_info_vram_used` every 50 ms plus `hipMemGetInfo`.
- Note on checkpoints: `ruby configure` models `g9-server` (`ckpt_vram_per_slot(1) = 4` on single-card Qwen/Inkling), while the 1-slot probe runs with `ckpt = 0` (like `g9-gen`); the exact checkpoint deltas are called out below so planner vs `fit.cpp` vs actual hardware stay apples-to-apples.

### 1. Stock `v2.2.4` `ruby configure` vs `fit.cpp` vs actual DRM peak (GiB)

| Case (cards / layout / KV / ctx) | `ruby configure` (`v2.2.4`) | `fit.cpp` (`need` / `max_ctx`) | Actual DRM peak (`hip` used) | Notes |
|---|---:|---:|---:|---|
| **1×16** Inkling-2-Mini IQ3_S (`f16` 8K) | PASS `13.93` (`max 69K`) | `12.67` (`111K`) | `12.34` (`12.23`) | Weights/KV match `0.000 GiB`; `+1.264 GiB` = `4×0.316` server ckpts; `+0.33 GiB` runtime headroom |
| **1×16** Inkling-2-Mini IQ3_S (`f16` 32K) | PASS `14.68` (`max 69K`) | `13.42` (`111K`) | `13.09` (`12.98`) | Clean fit; `0.33 GiB` below `fit.cpp` |
| **1×16** Inkling-2-Mini IQ3_S (`q8_0` 64K) | PASS `14.01` (`max 176K`) | `13.33` (`219K`) | `13.15` (`13.04`) | `+0.680 GiB` = `4×0.170` server ckpts; `0.18 GiB` below `fit.cpp` |
| **1×16** Qwen4-35B-A3B IQ3_XXS (`f16` 8K, no MTP) | PASS `15.58` (`max 18K`) | `15.32` (`30K`) | `14.63` (`14.60`) | Clean fit; `+0.256 GiB` = `4×0.064` server ckpts; `0.69 GiB` below `fit.cpp` |
| **1×16** Qwen4-35B-A3B IQ3_XXS (`q8_0` 32K, no MTP) | **FAIL `15.82`** (`max 31744`) | `15.57` (`52K`) | **PASS `14.91`** (`14.88`) | **False refusal by `0.009 GiB`** (`15.823 > 15.814`); real card has `1.07 GiB` free (`~0.81 GiB` free even with 4 server ckpts) |
| **1×16** Qwen4-35B-A3B IQ3_XXS (`q8_0` 64K, no MTP) | FAIL `16.26` (`max 31744`) | `16.00` (`52K`) | Refused by `fit.cpp` | Both refuse cleanly (`max 52224`) |
| **1×16** Glimmer-1.5-30B Q4_K_XL (`f16` 4K) | FAIL `16.10` (`max 0`) | `16.28` (`0`) | Refused by `fit.cpp` | Both refuse cleanly (`weights 14.9 GB`) |
| **2×16** Qwen4 Q5_K_XL `layer` (`q8_0` 16K, no MTP) | PASS `14.47 / 14.66` (`188K`) | `14.66 / 14.47` (`189K`) | `13.92 / 13.68` (`13.87 / 13.64`) | `configure` matches `fit.cpp` to `0.000 GiB` (card order flipped: `G9_SPLIT=1,0` vs `0,1`); `~0.75 GiB` safe margin |
| **2×16** Qwen4 Q4_K_XL `row` (`q8_0` 32K + MTP) | PASS `14.86 / 14.86` (`138K`) | `13.99 / 13.99` (`238K`) | *(see bug #2 below)* | **`+0.877 GiB`/card overestimate** (`-100K` `max_ctx`) |
| **2×16** Qwen4 Q4_K_XL `layer` over-limit (`f16` 262K) | FAIL `16.51 / 16.71` (`181K`) | `16.71 / 16.81` (`182K`) | Refused by `fit.cpp` | Both refuse cleanly (`max 181K / 182K`) |
| **2×16** Qwen3.8-27B Q6_K `tensor` (`f16` 32K) | PASS `13.72 / 12.47` (`100K`) | `13.42 / 12.16` (`110K`) | `12.22 / 10.96` (`12.18 / 10.92`) | **`+0.303 GiB`/card** extra in `configure` (see bug #1); `1.20 GiB` below `fit.cpp` |
| **2×16** Qwen3.8-27B Q6_K `tensor` (`q8_0` 64K) | PASS `13.79 / 12.53` (`189K`) | `13.49 / 12.23` (`208K`) | `12.26 / 11.00` (`12.22 / 10.96`) | Same `+0.303 GiB` ckpt delta; `1.23 GiB` below `fit.cpp` |
| **2×16** Glimmer Q4_K_XL + DFlash-2 (`G9_TSPLIT`, `f16` 32K) | **REFUSED** (`--layout tensor`) | `11.34 / 8.70` (base) | `10.16 / 7.46` (base) | Stock `v2.2.4` `configure` refuses Glimmer tensor split (see bug #3) |
| **2×16** Glimmer Q4_K_XL + DFlash-2 (`f16` 32K, #128+#129) | *(same)* | `10.16 / 9.89` (split) | `9.00 / 8.80` (split) | With `G9_GL_TS_LM=1` + `G9_DFL_TS=1`, card-0 drops `-1.16 GiB` (`2.70` → `0.20 GiB` imbalance) |
| **2×16** Glimmer Q4_K_XL + DFlash-2 (`q8_0` 64K, #128+#129) | **REFUSED** (`--kv q8_0`) | `10.17 / 9.90` | `9.05 / 8.85` | Stock `v2.2.4` `configure` refuses Glimmer `--kv q8_0` (see bug #3) |

**Good news first:** Across every single case where `ruby configure` said `fits=True`, **zero cases OOM'd** on real 16 GiB hardware — `configure` is consistently safe/conservative, and `layer` split math for Qwen4 matches `fit.cpp` to `0.000 GiB`.

### 2. Concrete bugs / gaps found in `scripts/ruby_kit/` on 16 GB cards

1. **Split layouts (`tensor` and `row`) double-charge VRAM checkpoints in `fit.py`:**
   - `fit.cpp:ckpt_split_host()` puts all checkpoints in host RAM (`ckpt = 0`) under `G9_SPLIT`, `G9_TSPLIT`, and `G9_RSPLIT`.
   - `scripts/ruby_kit/fit.py:503-504` (`split_plan`) passes `ckpt=0`, **but** `tensor_plans` (`fit.py:493`) and `row_plan` (`fit.py:518`) call `plan(...)`, which charges `ckpt = max(1, 4 // slots)` in VRAM. That adds `+0.303 GiB`/card on Qwen3.8-27B `tensor` split (`max_ctx` `100K` vs `110K`) and `+0.128 GiB`/card on Qwen4 `row` split.
2. **Qwen4 `row_plan` (`fit.py:511-522`) over-estimates by `+0.877 GiB`/card (`-100K` `max_ctx`):**
   - On `Qwen4-35B-A3B-UD-Q4_K_XL` (`2×16`, `q8_0` 32K + MTP), `configure` reports `14.86 GiB`/card (`max_ctx=138240`) vs `fit.cpp` `13.99 GiB`/card (`max_ctx=238592`): `row_plan` charges `4` VRAM checkpoints (`+0.128 GiB`), puts full MTP weights on **both** cards via `[rank] * 2` (`configure.py:306`, `+0.553 GiB`), and doesn't subtract the remaining split weights/buffers (`+0.196 GiB`).
3. **Three `configure.py` / `fit.py` gaps block Muse Glimmer on 2×16 GB:**
   - `configure.py:262` (`_glimmer()` leaves `kv_q8=False`): rejects `--kv q8_0` (`"This model needs f16 KV"`), even though `v2.2.4` shipped `G9_GL_KV=q8_0|rotor4` (`#108`) and it runs cleanly at `9.05 / 8.85 GiB` @ 64K.
   - `configure.py:271`: rejects `--mmproj` with `"Glimmer defaults to GPU vision. Preview the text-only fit with --no-vision."` — contradicts `docs/muse-glimmer.md` (`G9_VISION_GPU` defaults to `0`, CPU vision).
   - `configure.py:295`: rejects `--layout tensor` (`"Tensor fit planning is available for Qwen3.8-27B"`), so 2×16 GB Glimmer users can't plan `G9_TSPLIT=0,1` in `ruby configure`.
4. **Qwen4 separate `G9_PLE` (`#117 E12`) fails `ruby configure`:**
   - When `per_layer_token_embd` lives in a separate folder (`G9_PLE`), `ruby configure` errors with `...-00002-of-00002.gguf is missing: this model needs all its parts in one folder` instead of honoring `G9_PLE` like `g9-server` does.
5. **Tight 1×16 GiB boundary (`Qwen4 IQ3_XXS @ 32K q8_0`):**
   - Real card reports `15.984 GiB` (`15.826 GiB` HIP free), `configure` budget is `15.814 GiB`, and stacking `fit.cpp`'s `~0.66 GiB` buffer headroom + `4` VRAM checkpoints (`0.256 GiB`) + `RESERVE` (`0.186 GiB`) trips `15.823 > 15.814` (`fits=False, max_ctx=31744`) even though actual DRM peak is `14.91 GiB`. Surfacing a `G9_CKPT_VRAM=0` hint on tight 16 GB cards (saving `0.26 GiB` on Qwen4, `1.26 GiB` on Inkling f16) would also help users near the edge.

### 3. Tight-VRAM model switching & `amdgpu` reclaim timing (`2×16 GiB`)

Ran a back-to-back switching sequence (`Qwen3.8-27B Q6_K 2×16` → `Glimmer + DFlash-2 2×16` → `Inkling IQ3_S 1×16`), plus teardown timing across all 15+ runs:
- **Zero VRAM leaks:** every teardown returned DRM `mem_info_vram_used` cleanly to **`0.008 GiB` (8 MiB)** on both cards.
- **DRM reclaim time (`mem_info_vram_used < 0.10 GiB` after process exit):**
  - `14.9 GiB` (1×16 Qwen4 IQ3_XXS): **`1.25–1.26 s`**
  - `12.3–13.1 GiB` (1×16 Inkling IQ3_S): **`1.04–1.15 s`**
  - `12.2 / 11.0 GiB` (2×16 Qwen3.8-27B Q6_K): **`0.82–0.88 s`**
  - `13.9 / 13.7 GiB` (2×16 Qwen4 Q5_K_XL): **`0.72 s`**
  - `9.0 / 8.8 GiB` (2×16 Glimmer + DFlash-2): **`0.64–0.76 s`**
- This directly confirms `ruby_router._settle()`'s polling design on 16 GB cards: `amdgpu` needs **0.65–1.26 s** after process exit to hand back 9–15 GiB, so without waiting on `mem_info_vram_used` an immediate switch to a second 14–15 GiB model would race the reclaim window and trip `fit.cpp`.

Happy to submit a small PR for any of the `scripts/ruby_kit/` fixes (#1–#4 above) if you want them in `2.2.5`.
<!-- END 5 -->

---

## 6. Issue #24 optional update — Inkling 2 Mini IQ3_S & Qwen4 IQ3_XXS on physical 1×16 GiB (`MI25 / gfx900`)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/issues/24` (optional — post only if useful alongside `#124`)

<!-- BEGIN 6 -->
Physical 1×16 GiB datapoint (note: **`MI25 / gfx900`** capped at 75 W on our `gfx900` port of `v2.2.4`, so speed is not directly comparable to a 225–300 W `gfx906` MI50, sharing mainly for the real 16 GiB VRAM fit + sanity check):

- **`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`1×16 GiB`, `15.984 GiB` actual):**
  - Fits cleanly on a single 16 GiB card: `f16` 8K = `12.34 GiB` DRM peak, `f16` 32K = `13.09 GiB` (`fit.cpp` max `111,616`), `q8_0` 64K = `13.15 GiB` (`fit.cpp` max `219,136`).
  - Speed at 75 W (`gfx900`, where `G9_MMQ_K` doesn't dispatch `v_dot4` MMQ_K): `pp512` **`121.8 tok/s`**, `pp2048` **`131.3 tok/s`**, `tg64` **`36.8–38.1 tok/s`** (`G9_MMQ_K=1` vs `0` within noise on `gfx900`, as expected).
- **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`1×16 GiB`, no MTP):**
  - `f16` 8K = `14.63 GiB` DRM peak (`fit.cpp` max `30,720`); `q8_0` 32K = `14.91 GiB` DRM peak (`fit.cpp` max `52,224`, `1.07 GiB` actual free headroom).
  - Note: stock `v2.2.4` `ruby configure --vram 16` currently refuses `q8_0` 32K by `0.009 GiB` (`15.823 > 15.814 GiB`) due to stacking conservative fixed buffers + 4 VRAM checkpoints + reserve (details posted on `#124`).
<!-- END 6 -->

---

## 7. PR `#128` thank-you reply to `@G0ldd1` (posted 2026-12-29)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/pull/128`

<!-- BEGIN 7 -->
Thanks for testing both on your MI50s and catching those two bugs!

Good catch on asymmetric P2P — my MI25 pair is symmetric (`0->1` / `1->0` both off on this box), so the asymmetric fault path never triggered here. I've backported the bidirectional-P2P check + pinned host-RAM staging fallback to `lm_head_raw` and the DFlash-2 peer copies on our fork too. (And good catch on `set_tap_enabled` in `#129` — we'd missed carrying the `ts_run` fan-out over from our fork onto `v2.2.4`.)

Glad the 16 GB planner findings were useful and already folded into `2.2.5`. Sounds great on two-card NemoChonk — I'll wait for your ping once `2.2.5` is out and start cleanly on top of it.
<!-- END 7 -->

---

## 8. Issue `#124` coordination reply to `@zk35-de`, `@randomdreft`, and `@urani-dev` (posted 2026-12-30)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/issues/124#issuecomment-8219120130`

<!-- BEGIN 8 -->
@zk35-de Go right ahead on Muse Glimmer long-context **prompt** attention — `#121` (`k_gl_attn_v2`) is decode/verify only, and we aren't working on the prompt-attention side.

Also a quick thank you to:
- @randomdreft for running the `#121` two-MI50 checks, 12K `g9-kld`, and 56K speed pass a day early — agreed that keeping `G9_GL_ATTN_V2` opt-in makes sense while short prose is slightly slower and long contexts gain +6–7 %.
- @urani-dev for the thorough 2×16 GB MI50 measurements on `#128` (+6.6–8.8 % byte-identical) and `#129` (+2.1 % on top, −19 % draft ms, −0.8 GB on card 0).

Still standing by for `2.2.5` to ship before starting the two-card NemoChonk (`G9_RSPLIT=0,1`) PR, and waiting on @glock2how's return for `#116` (`SpillMoe` / `exp_cache`).
<!-- END 8 -->

---

## 9. PR `#121` thank-you reply to `@randomdreft` (posted 2026-12-30)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/pull/121#issuecomment-8219120138`

<!-- BEGIN 9 -->
Thanks for running the full two-MI50 verification and 12K `g9-kld` pass early, @randomdreft — great to see all four self-checks clean (`0` diffs on `--check-n`, `--check-multi 4`, and `--check-copy`) and `1×12,288` PPL matching llama.cpp (`3.682 / 3.682`, mean KLD `0.00185`).

Agreed that keeping `G9_GL_ATTN_V2` opt-in is the right default for now given the −3 % on short prose vs +6–7 % at 56K. I also let @zk35-de know in `#124` that the prompt-attention side is completely open if he wants to take it.
<!-- END 9 -->

---

## 10. PR `#129` thank-you reply & `tg.peer` log note to `@urani-dev` (posted 2026-12-30)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/pull/129#issuecomment-8219120182`

<!-- BEGIN 10 -->
Thanks for running the full 2×16 GB MI50 benchmark pass on both `#128` and `#129`, @urani-dev — great to see +6.6–8.8 % byte-identical decode from `#128` and another +2.1 % decode (−19 % draft latency, −0.8 GB off card 0) from `#129`.

Good catch on the missing fallback log when `G9_DFL_TS=1` is set without `G9_GL_TS_LM=1`: both `tools/g9-gen.cpp` (line 152) and `tools/g9-server-glimmer.inc` (line 201) guard populating `tg.peer` behind `if (tsplit() && lm_split())`, so `tgt_.peer.dev1` stayed `-1` and skipped the `fprintf` check in `dflash2.hip`! Since `@G0ldd1` already pulled `#129` into `2.2.5` (with the `set_tap_enabled` >2,048-token hang fix), we can leave that minor log note for a quick follow-up after `2.2.5` lands.
<!-- END 10 -->

---

## 11. Issue `#124` reply clearing `k_gl_attn_v2` for `@zk35-de` (posted 2026-12-30)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/issues/124#issuecomment-8223239487`

<!-- BEGIN 11 -->
@zk35-de Go right ahead — `k_gl_attn_v2` is completely free, I'm not modifying it right now. Looking forward to the 3/5/6/9-column block-of-3 PR!
<!-- END 11 -->

---

## 12. Issue `#124` reply to `@randomdreft` on Dec 25 tree vs `v2.2.4` two-card Glimmer diffs (posted 2026-12-31)

**Target:** `https://github.com/G0ldd1/ruby-gfx906/issues/124#issuecomment-8253283988`

<!-- BEGIN 12 -->
@randomdreft Diffed our Dec 25 tree (`c7d39de`) against `2.2.4` — here is what didn't make it into `#60` / `#61` (or `#128` / `#129`) that matches the three gaps you measured:

### 1. The 6 s on 56K prefill (`117.6 s` vs `123.6 s`)
- **`prefill_chunk = 1024` vs `512`** (`glimmer.h`, overridable via `G9_PCHUNK`) and **`GTS_FLOATS = 1 << 22` (16 MiB vs 8 MiB in `2.2.4` `tsplit.inc`)**.
  - At 56,385 tokens, `512` runs 111 chunks instead of 56. Every global layer's `attn_pf_h` re-reads all earlier K/V rows per chunk, so halving `prefill_chunk` nearly doubles global-layer KV read traffic over a 56K prompt and doubles launch/all-reduce count.
  - Also `512 × 6656 = 3.41M` floats exceeds `2.2.4`'s `2.10M`-float `GTS_FLOATS`, splitting every fp32 `ts_sum` into 2 launches.
- Quick test: try **`G9_PCHUNK=1024`** (and turning on `#131`'s `G9_GL_PF_TS16=1`, which halves no-P2P prefill all-reduce bytes in fp16).

### 2. The remaining verify-pass gap (`13.0 + 1.56/col` vs `13.7 + 1.68/col`)
- **HIP graphs + `G9_GL_ATTN_V2=1` together:** Stock `2.2.4` disables `G9_GL_GRAPH` whenever `G9_GL_ATTN_V2=1`, whereas our Dec 25 `glimmer_graph.inc` keeps `k_gl_attn_v2`, `k_gl_tap`, and `pass_head` inside the graph via `g_gl_step` (`DInt`). (With `G9_GL_ATTN_V2=0` on short chats where `nch == 1`, our tree also fuses `k_gl_comb` + gate + direct `w4y` into 4-head-tiled `k_gl_attn<16, true, 1>`, dropping 40 `k_gl_comb` launches/pass.)
- **Pipelined `k_gl_comb`** (8-chunk unrolled loads + scalar `(max, sum)` loads + direct `w4y` output) — looks very close to what @zk35-de just put in `#151`.
- *(Opt-in, off by default in both trees)*: `G9_GL_TS_F16=1` (`k_gl_ts_mix_row4<OUT_MODE, true>`) exchanges decode/verify partial rows in fp16, halving PCIe bytes on no-P2P pairs.

### 3. DFlash-2 (`5.2 ms` vs `8.5 ms`)
- `#129` (`G9_DFL_TS=1`) was kept minimal for `2.2.4` (K-split `fc.weight`, split 5 layers, split `lm_head`, without our fork-only kernels). On top of `#129`, our Dec 25 `dflash2.hip` also had:
  - **DFlash-2 HIP graphs (`G9_DFL_GRAPH=1`)** on both ranks
  - **Fused fp16 P2P + norm/conv kernels** (`k_dfl_ts_norm_f4`, `k_dfl_ts_conv0_h`, `k_dfl_ts_conv1_h`) instead of separate fp32 `ts_sum` + norm/conv launches
  - **Direct `w4y` + `lm_head_local_y`** inside the drafter, plus overlapped `draft_queue`
- Note that @zk35-de's `#139` (now in `2.2.5`) independently cut draft latency by **16–34%** on top of `#129` on our 2×MI25 pair, so `#129` + `#139` should already close a large part of that gap without needing all of those right away.
<!-- END 12 -->
