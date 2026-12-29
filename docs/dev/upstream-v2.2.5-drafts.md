# Upstream `v2.2.5`: drafts & posted record

Coordination comments and PR descriptions for `G0ldd1/ruby-gfx906` following `v2.2.4` (`26383db`, 2026-12-28), Issue `#124`, and Discussion `#59`.
- **Posted 2026-12-29:** PR `#128` (`pr/glimmer-ts-lm-head`), Discussion `#59` reply (`discussioncomment-20871220`), Issue `#124` check-in (`issuecomment-8185689808`).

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
