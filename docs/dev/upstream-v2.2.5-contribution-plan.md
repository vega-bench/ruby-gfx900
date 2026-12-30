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
   - **Muse Glimmer's long-context attention** (decode/verify `k_gl_attn_v2` continuing from `#121` with `@randomdreft`; **prompt-side** long-context attention explicitly yielded to `@zk35-de` in `#124` on 2026-12-30)
2. **Soft freeze — check with `@G0ldd1` before touching:**
   - `src/models/nemochonk` and `src/models/nemotron-cascade3` until `2.2.5` is released (`@G0ldd1`'s prompt speedups + the better parts of `@akashskypatel`'s `#126` are already integrated in `2.2.5`).
3. **Do not duplicate active `v2.2.5` / post-`2.2.5` work (updated 2026-12-30):**
   - `@G0ldd1` (`#124` Section 3): memory planner breakdown & shared memory calculation (`O4`), `ruby configure` splits/host KV/TQ4/LoRA, saved profile diff vs defaults, Web UI Performance & Diagnostics pages, clearer API errors, smaller loading buffers. Also published `upstream/flash-next` (`adfb263`, Qwen3.8-Flash-Next preview) and expanded the "Bring your own engine" plugin point to all chat models in `2.2.5`.
   - `@iskyun`: `#125` (Qwen3.8-27B on two cards, `RUBY_BACKEND_KEY=1`, `ruby add --args`) — already pulled into `2.2.5` branch; reproduced & verified `G9_TS_KB > 1024` P2P fix on Dec 30.
   - `@urani-dev`: `#122` (`G9_RS_FFN6=1`) & `#123` (`G9_WARM=10000`) — pulled into `2.2.5` branch. New Draft PR **`#131`** (`G9_GL_PF_TS16=1`, `G9_GL_TS_OVERLAP=n` — fp16 overlapped prefill sums on Glimmer `G9_TSPLIT`, +17–25 % prefill on 2×16 GB MI50, KLD PASS).
   - `@zk35-de`: single-card Muse Glimmer speedup series — **`#132`** (`k_gl_w4` loads two activation records, +6–14 % decode), Draft **`#134`** (stacked on `#132`: 4 waves/block for 6–16 cols, +4–8 % more decode), **`#135`** (`gemm.hip` Q4_K/Q5_K prompt GEMMs on Q8_0 v4 + 1 min/32 weights, +11–17 % prefill, +450 MiB VRAM), plus upcoming 1-card fused norm/SwiGLU dot4 packing, long-context **prompt** attention (cleared in `#124`), DFlash-2 kernels/draft length, and server batch/bg checkpoints.
   - `@randomdreft`: Glimmer `G9_TSPLIT` opt-in series (building on `#128`/`#129`: fused norm/SwiGLU dot4 packing, fused all-reduce+norm, `G9_GL_GRAPH=1` on tensor split), plus 3–4 card `G9_SPLIT` rebased onto `upstream/flash-next` (4×32 GB MI50 test planned Jan 1, Discussion `#86`).
   - `@akashskypatel`: `#126` (long-chat parts pulled into `2.2.5`), `#127` (`ccache` Docker builds, pulled into `2.2.5`), new Draft **`#133`** (Fold-KV v4.4 `--kv fold` tiered sparse/4-bit Lloyd-Max + INT8 radar KV across all 5 backends, full max-context sweep running) + planned follow-up `feat/kv-fold-prefill`.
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
- **Readiness audit (2026-12-30):** Fork already carries KLD-verified two-card trunk tensor-split + expert FFN half-split (`4096 → 2048/card`, `bench/verification/v017-nemochonk.txt`: `f16` decode mean KLD `0.001394`, same top `98.235 %`, PPL `5.0888` vs `5.0791`) plus bounded host staging (`nemo_stage_budget.h`, `#20`). When `2.2.5` tags, port cleanly onto `2.2.5`'s `src/models/nemochonk/` keeping `CommN` / `gfx900`-only kernels out of the upstream PR.

### 5. Unified system-RAM MoE expert offloader (`exp_cache` + SpillMoe + `ExpertOffload`) — early January

- Coordinate with `@glock2how` once he returns from vacation (~2027-01-03) and `@G0ldd1` on `#116` (no new comments since Dec 28).
- **Important upstream context (`upstream/flash-next`, `adfb263`, 2026-12-29):** `@G0ldd1` already prototyped a 741-line model-independent `g9::ExpertOffload` (`src/core/offload.{h,hip}`) on `flash-next` with a pinned host arena (`fit: exp_host`), remapped-id VRAM cache (`G9_EXP_CACHE`, `G9_EXP_PICK`/`_SWAPS`/`_DECAY`, async `G9_EXP_ASYNC`), double-buffered prefill staging (`xs_*`), and `G9_CPU_TIER`. Our `g9::ExpCache` (`src/core/exp_cache.{h,hip}`) contributes fixed-address `DevMat::exps` pointer tables (keeping HIP decode graphs valid across swaps), persistent `G9_EXP_PROFILE`, elastic HBM2 slab reclaim (`G9_EXP_ELASTIC=1`), and multi-card `load_n`. Converge all three designs cleanly rather than duplicating `offload.hip`.

### 6. Upstream sync candidates to track for `ruby-gfx900` (`v2.2.5+`)

Watch and audit for `gfx900` compatibility once they land upstream:
- `#131` (`@urani-dev`): Glimmer `G9_TSPLIT` fp16 prefill exchange + bidirectional overlap (`G9_GL_PF_TS16`, `G9_GL_TS_OVERLAP`) — likely direct win on no-P2P dual-MI25.
- `#132` + `#134` (`@zk35-de`): `k_gl_w4` dual activation load + 4 waves/block (bit-identical; check `gfx900` `k_gl_w4` path vs `v_dot4` path).
- `#135` (`@zk35-de`): `gemm.hip` Q4_K/Q5_K prompt GEMMs on Q8_0 v4 + 1 min/32 weights (check `gfx900` `k_mmq_sg`/`k_mmq_pf` dispatch).
- `#133` (`@akashskypatel`): Fold-KV v4.4 (`--kv fold`) across all 5 backends (compare against our fork's `kv_rotor`).

### 7. Optional `#117` shared optimisations (claim in `#124` before starting)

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
- [x] Record `@randomdreft`'s `#121` MI50 + 12K `g9-kld` results, yield Glimmer long-context **prompt** attention to `@zk35-de` (`#124`), and acknowledge `@urani-dev`'s `#128`/`#129` MI50 pass (`#129`).
- [ ] Start two-card NemoChonk (`G9_RSPLIT=0,1`) PR once `2.2.5` is tagged/released (plus minor `tg.peer.dev1` fallback-log fix for `G9_DFL_TS=1` if still needed).
- [ ] Coordinate on `#116` (`SpillMoe` / `exp_cache` / `flash-next`'s `g9::ExpertOffload`) once `@glock2how` returns (~2027-01-03).
- [ ] Evaluate upstream PRs `#131`, `#132`, `#134`, `#135`, `#133` for `gfx900` sync once they land.
