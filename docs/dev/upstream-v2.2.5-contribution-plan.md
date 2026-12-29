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
   - **Running experts from system RAM** (our elastic HBM2/GTT `exp_cache` + `@glock2how`'s SpillMoe, `#116` / `#112`)
   - **Muse Glimmer's long-context attention** (continuing from `#121` with `@randomdreft`)
2. **Soft freeze — check with `@G0ldd1` before touching:**
   - `src/models/nemochonk` and `src/models/nemotron-cascade3` while `@G0ldd1` compares his own `v2.2.5` prompt speedup branch against `@akashskypatel`'s `#126`.
3. **Do not duplicate active `v2.2.5` work:**
   - `@G0ldd1` (`#124` Section 3): memory planner breakdown & shared memory calculation (`O4`), `ruby configure` splits/host KV/TQ4/LoRA, saved profile diff vs defaults, Web UI Performance & Diagnostics pages, clearer API errors, smaller loading buffers.
   - `@iskyun`: `#125` (Qwen3.8-27B on two cards, `RUBY_BACKEND_KEY=1`, `ruby add --args`) — already pulled into `2.2.5` branch.
   - `@urani-dev`: `#122` (`G9_RS_FFN6=1` row-split expert kernel) & `#123` (`G9_WARM=10000` layer-split keep-warm) — already pulled into `2.2.5` branch; still measuring `#123`.
   - `@akashskypatel`: `#126` (Cascade-3 & NemoChonk prompt/long-chat speedups), `#127` (Docker builds with `ccache`).
   - `@pescheck-bram`: contributor gate script (`#118`).
4. **Hardware provenance & default-off policy:**
   - Always state MI25 (`gfx900`) hardware provenance on every measurement.
   - Any new kernel or layout switch not yet verified on MI50 (`gfx906`) goes up **off by default**.
   - Do not rebase open PRs unless `@G0ldd1` asks.

---

## Wave 1 — Immediate actions (unblocked right now)

### 1. Coordinate with `@urani-dev` in Discussion `#59` & open PR **`pr/glimmer-ts-lm-head`** (`G9_GL_TS_LM=1`, off by default)

- **Context (`#59`, 2026-12-28):** `@urani-dev` built our `gfx900-mi25` (`1837675`) for `gfx906` on 2×16 GB MI50s (`G9_TSPLIT=0,1`, 40 coding-agent requests, `CTX=163840`) and measured **plain decode `36.0 → 51.2 tok/s` (+42%)** and **DFlash-2 `84.3 → 107.4 tok/s` (+27%)**.
- He isolated our split `lm_head` (`G9_GL_TS_LM`) on `v2.2.3` and measured **+8% plain decode (`39.9 → 43.0 tok/s`) with byte-identical text**, and asked whether we plan to PR `G9_GL_TS_LM` and `G9_DFL_TS` (which he offered to test on 2×16 GB MI50s) or want him to PR `G9_GL_TS_LM`.
- **Branch ready (`pr/glimmer-ts-lm-head`, off `v2.2.4` `26383db`):**
  - Clean, self-contained `G9_GL_TS_LM=1` (**off by default**), touching only `glimmer_ts.h`, `glimmer.h`, `glimmer.hip`, `fit.cpp`, `docs/muse-glimmer.md`, `CMakeLists.txt`, and `tests/test_glimmer_ts_lm.cpp`.
  - Handles `decode`, `forward_n`, `forward_multi` (`BMAX = 64`), `prefill(..., all_logits)` (per-rank host staging), `row_to_host`, `argmax_rows`, `topk_rows`, and `lm_head_raw` (asynchronous cross-card staging into rank 1's `lmraw_` so `logits_` is never clobbered and non-split DFlash-2 works transparently).
  - Transparent to all tools (`g9-server`, `g9-gen`, `g9-kld`, `g9-vbench`).
- **Next:** Reply in `#59` offering `pr/glimmer-ts-lm-head` for his 2×16 GB MI50 test pass, then follow with `G9_DFL_TS` (`pr/glimmer-dflash-ts`) stacked on top once `G9_GL_TS_LM` lands or is settled.

### 2. Check in on Issue `#124` ("Coming in 2.2.5")

- Confirm the three reserved tracks (`NemoChonk two-card`, `system-RAM expert cache / SpillMoe`, `k_gl_attn_v2` follow-up with `@randomdreft`).
- Ask when `src/models/nemochonk` is clear after `#126` reconciliation before starting the two-card NemoChonk PR.
- Flag `G9_GL_TS_LM` + `G9_DFL_TS` (`#59` with `@urani-dev`) so `@G0ldd1` can track them in `#124`.
- Offer physical 16 GB card (`MI25`) testing reports for `ruby plan` VRAM accuracy and tight-VRAM model switching (`#124` Section 4 & *Where you can help*).

### 3. Physical 16 GB testing & `#24` measurements (explicitly requested in `#124`)

- Run `v2.2.4` `ruby plan` / `fit_glimmer_ctx` / `fit_qwen` checks against physical 16 GB MI25 actuals and report any discrepancies in `#124`.
- Measure post-`#92` **Inkling 2 Mini IQ3_S** prefill speed on MI25 (`G9_MMQ_K=1` vs `0`) — still explicitly listed as unmeasured in `#24`. (If our v0.17 `6dfdd8d` Inkling fp16 GEMM prefill + packed MoE changes pass 0-KLD against `v2.2.4`, propose later as an opt-in PR.)

---

## Wave 2 — Sequenced PR tracks for `v2.2.5+`

### 4. `G9_DFL_TS=1` — Two-card DFlash-2 drafter (stacked on `pr/glimmer-ts-lm-head`)

- **Scope:** Port our two-card DFlash-2 tensor split (`DFlash2Peer`, `ring1` checkpoints, `fit_glimmer_est` drafter split budget) cleanly onto `v2.2.4`, adapting to `#110` (`G9_DFL_COMPACT`, `tb = nr + 1`) and `#102` (`forward_multi` per-slot tap ingestion) — keeping it clean on standard `ts_sum` + `lm_head_local` without `gfx900`-only `w4y_direct` kernels, **off by default** (`G9_DFL_TS=1`).
- **Coordinate with:** `@urani-dev` for 2×16 GB MI50 verification (`#59`).

### 5. `k_gl_attn_v2` follow-up (`#121`) — wait for Dec 31 MI50 results

- `@randomdreft` has a 2×32 GB MI50 window on **Thursday 2026-12-31** to run `--check-n`, `--check-multi`, `--check-pf`, speed, and `g9-kld` (4×512 + 12,288-token chunk) against llama.cpp.
- After his results post, coordinate with him and `@G0ldd1` on any follow-up (e.g., whether to keep off or promote default, or extend `k_gl_attn_v2` to support `#108` `f16-q8_0` / `q8_0` KV).

### 6. Two-card NemoChonk (`G9_RSPLIT=0,1`) — wait for `#126` green light

- Hold edits to `src/models/nemochonk` until `@G0ldd1` finishes reconciling his `2.2.5` branch with `@akashskypatel`'s `#126`.
- Port our KLD-verified (`f16` / `q8_0` + MTP-3) two-card row split cleanly on top so 2×16 GB MI50/MI25 pairs and 2×32 GB MI50s at higher quants/context can run NemoChonk-95B.

### 7. Unified system-RAM MoE expert offloader (`exp_cache` + SpillMoe) — early January

- Coordinate with `@glock2how` once he returns from vacation (~2027-01-03) and `@G0ldd1` on `#116` so Ruby gets **one** clean, model-agnostic HBM2/GTT zero-copy expert offloader (combining SpillMoe's design with our decaying-LFU promotion, warm-start expert profiles, and elastic HBM2 budget reclaim) across NemoChonk, Qwen4, and future MoE models.

### 8. Optional `#117` shared optimisations (claim in `#124` before starting)

Only three unticked `#117` items have no overlap with `#124` Section 3:
- **`O3`** — Reuse sampler candidate/scratch buffers (`src/text/text.cpp`), verifying exact token choices, ties, seeds, penalties, and grammar retries.
- **`O6`** — Avoid repeated tokenisation (`src/text/prompt_runs.h`) and parser work (`tools/g9-server.cpp`).
- **`O7`** — Skip redundant packing writes (`src/core/repack.cpp`) and unused INT8 scratch (`src/kernels/gemm.hip`).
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
- [x] Push `pr/glimmer-ts-lm-head` and open PR `#128` (`G9_GL_TS_LM=1`, off by default).
- [x] Prep stacked `pr/glimmer-dflash-ts` (`bd1ddc5`, `G9_DFL_TS=1`, off by default) on top of `#128` — `gfx906` compile & CPU tests passing; ready to push/open as Draft PR on approval.
- [ ] Run `v2.2.4` `ruby plan` 16 GB MI25 validation + post-`#92` Inkling IQ3_S speed check.
- [ ] Watch Dec 31 `@randomdreft` `#121` MI50 + 12K `g9-kld` results, `#126` resolution for NemoChonk two-card, and `@glock2how`'s return for `#116` SpillMoe/`exp_cache`.
