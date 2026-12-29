# Upstream Contribution Plan (G0ldd1/ruby-gfx906 — v2.2.4+)

> **Superseded (2026-12-29):** `v2.2.4` shipped (`26383db`) with `#105`, `#106`, `#120` (B1), and `#121` (B2) all merged. See [upstream-v2.2.5-contribution-plan.md](upstream-v2.2.5-contribution-plan.md) for the active `v2.2.5` plan.

Plan for our contributions to `G0ldd1/ruby-gfx906` following the `v2.2.3` release (`e4f59b6`, 2026-12-27) and `@G0ldd1`'s `v2.2.4` roadmap in **Issue #115**.

---

## Operating rules from upstream (#115, #88, #86)

1. **Do not rebase open PRs unless `@G0ldd1` asks** — he integrates commits himself under author attribution and puts fixes on top.
2. **Do not duplicate `@G0ldd1`'s in-progress `v2.2.4` work** (already built in his dev branch):
   - Built-in 7-page Web UI
   - `ruby library`, `ruby plan`, extended `ruby configure`
   - Workload presets & saved profiles
   - Extended `ruby top` & `ruby doctor` support bundle
   - Hot model switching, request prioritization, crash recovery
   - `/infill` (llama.vim), `/fim/completions` (Continue), strict JSON schema pre-stream rejection
   - `ruby --version`, `ruby update`, `ruby update --rollback`
3. **Do not duplicate active contributor PRs or discussions:**
   - `@randomdreft`: `#107` (Glimmer cross-slot prefix sharing `G9_GL_PREFIX_SHARE`).
   - `@akashskypatel`: `#108` (Glimmer quantized KV), `#109` (Glimmer HIP decode/verify graphs), `#110` (compact DFlash-2), `#111` (Cascade-3 30B-A3B), `#112` (NemoChonk single-card runtime + MTP + Jinja fix), `#113` (GGUF scanner + KLD/qual tests), `#114` (device cap guard, skinny GEMM, Q2_0, DFlashMuse).
   - `@aberthondeleo`: `#65` (launch args in VRAM / code prefetch — splitting into two PRs).
   - `@pescheck-bram`: `#119` / `#118` (18 Qwen4 speed commits: `gfx906` prompt/QSA/GDN kernels + `g9-server` follow-up latency `G9_ARCH_TAIL`, `G9_INPUT_QUICK`, `G9_SYS_CACHE`, `G9_TOK_CACHE`). Watch the arch-agnostic server & QSA/MoE-glue commits for future porting to `gfx900-mi25`.
   - `@urani-dev`: two upcoming 2.2.3-rebased PRs announced in `#86` (row-split `k_ffn5` scalar-load input vector +3.1% decode; event-counting layer-split keep-warm `#47`). Watch the row-split scalar-load idea for dual-MI25.
   - `@glock2how`: Discussion `#116` (SpillMoe hybrid GPU/CPU MoE offloader + native IQ kernels).
4. **Always state MI25 (`gfx900`) hardware provenance** on every measurement. Any new kernel not yet run on an MI50 (`gfx906`) goes up as a **Draft PR** and **off by default**.

---

## Wave 1 — Immediate actions (no overlap with #115 or #107–#114)

### 1. Maintain `#105` (`mv.hip` 53-unit split) and `#106` (two-card vision `G9_VISION_DUAL=1`)

- **Current state:** Both are open and explicitly tracked in `#115` Section 8 for `v2.2.4`.
- **Conflict check against `v2.2.3` (`e4f59b6`):**
  - `#105` has two small merge conflicts (`CMakeLists.txt`, `src/kernels/mv.hip`) from `v2.2.3`'s `mv_share` / `mv_kq` / `G9_IQ4_FUSE` additions. `@glock2how` already endorsed `#105` in the comments.
  - `#106` had its first commit (`97e4ec5` = exact bf16 weights, padded score rows, GPU patch embed) **already pulled into `v2.2.3` as `4a705a4`**. Only the second commit (`92708db`, `G9_VISION_DUAL=1`) remains, with minor conflicts in `glimmer_vision_gpu.inc` and `docs/muse-glimmer.md`.
- **Action:** Leave both branches untouched per `#115` ("no need to rebase unless I ask"), and post one short note on `#106` confirming `4a705a4` landed in `v2.2.3` so only the dual-card commit remains, and offering to rebase `#105` / `#106` onto `v2.2.3` whenever `@G0ldd1` wants them refreshed.

### 2. Open PR **B1**: Muse Glimmer tool & JSON schema grammars + client thinking budgets

- **Why this is our #1 new PR for `v2.2.4`:**
  - Issue `#24` explicitly lists this as an open limit: *"Muse Glimmer doesn't enforce any: tool calls and JSON there depend on the prompt alone, including `tool_choice: required` and `response_format`."*
  - In Discussion `#86`, we agreed to hold B1 until `#98`, `#102` (multi-slot), and `@G0ldd1`'s `parallel_tool_calls` + `G9_STRICT_TOOLS` landed — **all of them are now in `v2.2.3`!**
  - **Zero overlap** with `#107`–`#114` (none touch `glimmer_chat.{h,cpp}` or Glimmer grammar enforcement) and **zero overlap** with `@G0ldd1`'s `#115` items.
- **Work required:**
  - Rebase `pr/glimmer-tool-grammar-think` (`82b81ae`) onto `upstream/main` (`e4f59b6`, `v2.2.3`).
  - Resolve the 4 conflicts (`tools/g9-server-glimmer.inc`, `tools/g9-server.cpp`, `docs/api.md`, `docs/muse-glimmer.md`) and wire grammar enforcement cleanly into `#102`'s multi-slot loop (remember `#102` already fixed separate `forward_multi` timing so grammar slots needing full logits don't break adaptive draft cost learning!), `parallel_tool_calls`, and `G9_STRICT_TOOLS`.
  - Include our unit tests (`tests/test_glimmer_chat.cpp`, `tests/test_glimmer_api.cpp`) and slot-level grammar tests.
  - Note in `#115` that we're opening B1 so `@G0ldd1` can slot it into his `v2.2.4` merge queue (and note any interaction with his `#115` item "Reject unsupported strict JSON schemas before streaming a reply").

### 3. Open Draft PR **B2**: `k_gl_attn_v2` packed fp16 long-context attention (`G9_GL_ATTN_V2=1`, off by default)

- **Current state:** Rebased onto `v2.2.3` (`e4f59b6`) at `79a6ad1` (4 files, +266/-7 lines), compiled cleanly for `gfx906` with ROCm 6.3.4 `clang++`, and pushed to `origin/pr/glimmer-attn-v2`.
- **MI50 validation from `@randomdreft` (#86, 2026-12-28):** Already tested `k_gl_attn_v2` on 2×32 GB MI50s (`G9_TSPLIT=0,1`, 225 W, 56K cached prefix) — **+10% plain decode** (`55.5 → 61.2 tok/s`), **+10–20% with DFlash-2 + `#101`** (`75.9 → 83.3–90.8 tok/s`), **+7% 4-chat batched** (`146.0/142.1 → 156.3/151.7 tok/s`), `--check-n` 0/24, `--check-multi 4` 0/368, `--check-pf` KLD `0.00078` / 98.8% PASS. He offered to contribute two follow-up commits onto our Draft PR (`forward_multi` form + `v_fma_mix_f32` on `gfx906`) and re-run benchmarks.
- **Action:** Open as Draft PR now so `@randomdreft` can push/send his `forward_multi` + `v_fma_mix_f32` commits on top, run `g9-kld` vs llama.cpp with `G9_GL_ATTN_V2=1`, and flag overlap with `#108`/`#109`.

### 4. Drop `pr/row-abort-diag-and-test` (`#57` is now CLOSED)

- **Resolved:** On 2026-12-28, `@iskyun` tested `v2.2.3` with 57 disconnect checks (including 20/20 `row_abort.py --same` on the default prompt path) and confirmed the hang is gone; `@G0ldd1` closed `#57`.
- **Action:** Retire `pr/row-abort-diag-and-test`. No PR needed.

### 5. Claim 2–3 high-fit items from **Issue #117** (`Ruby 2.2.3 audit`)

On 2026-12-28 `@G0ldd1` opened **#117** listing 15 offline-reproduced bugs, 19 source-review engine items (`E01`–`E19`), and 8 shared optimisations (`O1`–`O8`), explicitly asking contributors to **comment first before working on an item** and include a failing-before / passing-after regression test. The highest-fit items for us (especially on Glimmer, where we own the renderer/server code):
- **`E05`** (earliest stop string in Flint & Glimmer) and **`E08`** (Glimmer thinking defaults vs server `--chat-template-kwargs`) — directly adjacent to B1; claim after/alongside B1 with CPU regression tests.
- **`E01`** (nonstreaming client disconnect during decode on single-slot Inkling/Flint/Glimmer) and **`E14`** (Glimmer device checkpoint VRAM budget).
- **`E11`** (reject `--cards` + `G9_RSPLIT` early) and **`E10`** (check both cards on Qwen3.8 tensor split).

---

## Wave 2 — Coordinate first, then PR (post-comment in #115 / #86 / #116)

### 5. NemoChonk multi-card & elastic HBM2/GTT expert cache (coordinate with `#112` & `#116`)

- **Context:**
  - `@akashskypatel` opened `#112` (NemoChonk single-card runtime + MTP sidecar + Jinja fix), tracked for `v2.2.4`.
  - `@glock2how` posted Discussion `#116` (SpillMoe hybrid GPU/CPU MoE offloader on 1×32 GB MI50 and 16 GB Qwen4); `@G0ldd1` expressed strong interest in SpillMoe for `v2.2.4`+.
  - We already have a **KLD-verified** (`f16` / `q8_0` / `rotor4` + MTP-3) dual-MI25 NemoChonk engine with decaying-LFU elastic HBM2/GTT zero-copy `exp_cache` and `G9_RSPLIT` row split (posted in `#86`).
- **Action:**
  - **Do NOT open a competing NemoChonk PR.**
  - Comment on `#112` and `#116` sharing our dual-MI25 KLD/MTP numbers and offering two modular follow-ups once `#112` lands:
    1. **Two-card NemoChonk row split (`G9_RSPLIT=0,1`)** so 16 GB card pairs (and 2×32 GB MI50s at higher quants/context) can run NemoChonk-95B.
    2. **Elastic HBM2/GTT zero-copy `exp_cache`** (warm-start profiles, decaying-LFU promotion, VRAM-budget shrinking) — compare design notes with `@glock2how`'s SpillMoe so `@G0ldd1` gets one clean offloader across NemoChonk, Qwen4, and Flash-Next rather than two parallel implementations.

### 6. Refresh `bench/gl-draft-ctl` for the `#101` vs `GlDflCtl` MI50 A/B

- **Context:** `#100` and `#101` are now in `upstream/main` (`v2.2.3`), so `bench/gl-draft-ctl` no longer needs to carry `#100`/`#101` patches — it shrinks to just `tools/g9-gl-dfl-ctl.h` + `G9_GL_DRAFT_CTL=adapt|w5` on top of `v2.2.3`.
- **Action:** Rebase `bench/gl-draft-ctl` onto `v2.2.3` if `@randomdreft` or `@G0ldd1` wants to run the MI50 comparison. Per our `#86` agreement, only propose `GlDflCtl` if it beats `#101` by >2% geomean on MI50 without regressing >2% vs plain decode.

### 7. Inkling 2 Mini post-`#92` speed check & packed-MoE follow-up

- **Context:** Issue `#24` specifically notes that `#92` was not re-timed after the exact IQ3_XXS accuracy fix. Meanwhile, our v0.17 tree (`6dfdd8d`) adds Inkling fp16 GEMM prefill projections, packed 16-bit IQ3/IQ4/Q8_0 experts, and device-side MoE grouping for every layer.
- **Action:**
  1. After porting `93df6ba` to `gfx900-mi25`, measure `G9_MMQ_K=1` vs `0` on MI25 and post the post-fix Inkling IQ3_S numbers on `#24` / `#86`.
  2. Check whether `6dfdd8d`'s Inkling improvements pass the exact 0-KLD bar against stock `v2.2.3`; if so, propose as a clean, opt-in follow-up PR for `v2.2.4`+.

---

## Wave 3 — High-leverage help explicitly requested in `#115`

`@G0ldd1` explicitly listed **"Where help is most useful"** in `#115` (he only owns 2×32 GB MI50s):

1. **Physical 16 GB card & multi-GPU testing reports:**
   - Once `v2.2.4` previews of `ruby plan` / `ruby configure` / Web UI land (or on `v2.2.3` `ruby configure` / `ruby_kit/fit.py`), validate estimated vs actual VRAM on our physical 16 GB cards (MI25) and two-card splits, and report discrepancies.
2. **Targeted `#24` bugfixes (claim in `#115` before starting):**
   - Best candidates matching our server/chat strengths:
     - **Qwen3.5 4B and 9B rereading prompts after tool calls** (investigate why default cache misses without `G9_TOOL_CHECKPOINT=1`).
     - **Qwen4 returning reasoning inside JSON replies with thinking off / remaining tool-call failures.**
3. **Code review & testing of `#108`–`#113`:**
   - Reviewing Glimmer PRs (`#108` quantized KV, `#109` HIP graphs, `#110` compact DFlash-2) and `#112` (NemoChonk) against our fork's tested edge cases (SWA ring checkpoints, `g9-kld` gates, 16 GB fit math) prevents regressions and speeds up `@G0ldd1`'s `v2.2.4` merge.

---

## What to keep in `ruby-gfx900` (do NOT PR upstream right now)

| Feature in `ruby-gfx900` | Why keep fork-only for now |
| :--- | :--- |
| **`gfx900` / Vega 10 kernel ports** (`mv_gfx900.hip`, `g9_sdot4`, `v_pk_mad_i16` paths) | Upstream targets `gfx906`; keep clean separation so upstream stays lean. |
| **3–8 card `CommN` & multi-card replica groups** | `#24` explicitly limits upstream to ≤2 cards; revisiting >2 cards upstream only makes sense after `#115` if users ask for it. |
| **`kv_rotor` (4-bit rotated KV with fp16 sink/recent)** | Upstream just merged `--kv tq4` (`#94`) for `gfx906` and has `#108` queued for Glimmer quantized KV. Keep `kv_rotor` as our `gfx900`-native 4-bit KV unless upstream wants a non-`v_dot4` or fp16-sink variant later. |
| **`tune/autotune.py` (ABBA thermal tuner)** | Keep in `ruby-gfx900` unless `@G0ldd1` wants it alongside `ruby bench` / `ruby profile`. |

---

## Next-step checklist

- [ ] **Comment on `#115`:** Claim **B1** (Glimmer tool/JSON grammars + thinking budgets, built on `v2.2.3`'s `#98` + `#102` + `G9_STRICT_TOOLS`/`parallel_tool_calls`) and **B2** (Draft `k_gl_attn_v2`), confirm `#105`/`#106` status (`4a705a4` already in `v2.2.3`), and offer `#112`/`#116` coordination for two-card NemoChonk + elastic `exp_cache`.
- [ ] **Rebase & open B1** (`pr/glimmer-tool-grammar-think` → `v2.2.3`) with full unit + slot grammar tests.
- [ ] **Rebase & open B2 as Draft** (`pr/glimmer-attn-v2` → `v2.2.3`), off by default.
- [ ] **Port v2.2.3 P0 wave** into `gfx900-mi25` (starting with `93df6ba` Inkling IQ3_XXS fix + `G9_WAIT_LIMIT` + `ROC_ACTIVE_WAIT_TIMEOUT=2000` + `G9_RS_TAG` benchmark on dual-MI25).
- [ ] **Post Inkling post-fix MI25 numbers** and watch `#57` for `@iskyun`'s `v2.2.3` retry.
