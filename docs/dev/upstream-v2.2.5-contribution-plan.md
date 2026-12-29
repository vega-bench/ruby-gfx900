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

## Wave 1 — Completed (`2026-12-29`, merged into upstream `2.2.5` branch)

### 1. `#128` (`G9_GL_TS_LM=1`) & `#129` (`G9_DFL_TS=1`) — Pulled into `@G0ldd1`'s `2.2.5` branch

- **Status (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` verified both `#128` (`pr/glimmer-ts-lm-head`) and `#129` (`pr/glimmer-dflash-ts`) on his two MI50s (identical replies whole vs split) and pulled both into his `2.2.5` branch under `@brabsmit`, off by default. He will close both PRs when `2.2.5` is released; no PR edits needed.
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

### 3. `k_gl_attn_v2` follow-up (`#121`) — wait for Dec 31 MI50 results

- `@randomdreft` has a 2×32 GB MI50 window on **Thursday 2026-12-31** to run `--check-n`, `--check-multi`, `--check-pf`, speed, and `g9-kld` (4×512 + 12,288-token chunk) against llama.cpp.
- After his results post, coordinate with him and `@G0ldd1` on any follow-up (e.g., whether to keep off or promote default, or extend `k_gl_attn_v2` to support `#108` `f16-q8_0` / `q8_0` KV).

### 4. Two-card NemoChonk (`G9_RSPLIT=0,1`) — green-lit once `2.2.5` ships

- **Confirmed (`pull/128#issuecomment-8194806128`, 2026-12-29):** `@G0ldd1` wants it; his prompt changes are finished and go public with `2.2.5`, and he will ping us when `2.2.5` is out so we start directly on `2.2.5`.
- Port our KLD-verified (`f16` / `q8_0` + MTP-3) two-card row split cleanly on top of `2.2.5` so 2×16 GB MI50/MI25 pairs and 2×32 GB MI50s at higher quants/context can run NemoChonk-95B.

### 5. Unified system-RAM MoE expert offloader (`exp_cache` + SpillMoe) — early January

- Coordinate with `@glock2how` once he returns from vacation (~2027-01-03) and `@G0ldd1` on `#116` so Ruby gets **one** clean, model-agnostic HBM2/GTT zero-copy expert offloader (combining SpillMoe's design with our decaying-LFU promotion, warm-start expert profiles, and elastic HBM2 budget reclaim) across NemoChonk, Qwen4, and future MoE models.

### 6. Optional `#117` shared optimisations (claim in `#124` before starting)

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
- [x] Push `pr/glimmer-ts-lm-head` and open PR `#128` (`G9_GL_TS_LM=1`, off by default) → **merged into upstream `2.2.5` branch**.
- [x] Push `pr/glimmer-dflash-ts` (`bd1ddc5`, `G9_DFL_TS=1`, off by default) and open Draft PR `#129` stacked on `#128` → **merged into upstream `2.2.5` branch**.
- [x] Run `v2.2.4` `ruby plan` 16 GB MI25 validation + post-`#92` Inkling IQ3_S check (`#124`, `#24`) → **planner fixes #1–#4 merged into upstream `2.2.5` branch**.
- [x] Backport `@G0ldd1`'s bidirectional-P2P + host-staging fallback to `gfx900-mi25` (`src/core/device.h`, `glimmer.hip`, `dflash2.hip`).
- [ ] Start two-card NemoChonk (`G9_RSPLIT=0,1`) PR once `2.2.5` is tagged/released.
- [ ] Watch Dec 31 `@randomdreft` `#121` MI50 + 12K `g9-kld` results and `@glock2how`'s return (~2027-01-03) for `#116` SpillMoe/`exp_cache`.
