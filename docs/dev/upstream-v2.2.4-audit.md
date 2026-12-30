# Upstream v2.2.4 audit (G0ldd1/ruby-gfx906)

What upstream added between `v2.2.3` (`e4f59b6`) and `v2.2.4` (`26383db`), what of it is already in `gfx900-mi25`, what works on Vega 10 (`gfx900` / MI25 16 GiB), and what to port.

- **Ours:** `a27edcf` (`gfx900-mi25`, v0.17 + v2.2.3 P0 port `31f8b4a` + `#18`/`#19`/`#20`).
- **Upstream:** `26383db` (`v2.2.4`, 2026-12-28). Previous audit ended at `e4f59b6` (`v2.2.3`, 2026-12-27).
- **Delta audited:** `v2.2.3..v2.2.4` — 144 commits (129 non-merge), 292 files (+36,797 / -1,891 lines).
- **Method:** Every new kernel, runtime file, and feature guard in `v2.2.3..v2.2.4` was scanned in git for `gfx906`-only ISA (`v_dot4_i32_i8`, `v_dot2_f32_f16`, inline assembly, `__gfx906__` guards) and split reachability (`!rs_`, `!split_`, `!comm_`), and compared against `gfx900-mi25` source. Upstream speeds are from 32 GB MI50s (`gfx906`); MI25 (`gfx900`) impact must be measured on hardware.

---

## Carry-over from the v2.2.3 audit

Checking [upstream-v2.2.3-audit.md](upstream-v2.2.3-audit.md) against `a27edcf`:

| Item | Status in `a27edcf` |
| :--- | :--- |
| Inkling `#92` IQ3_XXS exact math & dense MMQ fix (`93df6ba`) | **Done** (`31f8b4a`). |
| `G9_WAIT_LIMIT` + two-card timeout diagnostics + `drop_n()` (`2915e03`..`a83088b`) | **Done** (`31f8b4a`, wired to split waits in `#18` `371d25e`). |
| `ROC_ACTIVE_WAIT_TIMEOUT=2000` default (`062458b`) | **Done** (`31f8b4a`). |
| CMake HIP target order & optional `tests/` guard (`d06486c`, `528e0a5`) | **Done** (`31f8b4a`). |
| Server/split P0 fixes (`ceb06bd`..`5a78ac1`) | **Done** (`31f8b4a`). |
| `G9_RS_TAG` tagged row-split `xswap` (`711299f`) | **Done** (`31f8b4a`, opt-in). |
| Single-resident model switching & recovery | **Done** (`#19` `a27edcf`, opt-in `--single-resident`). |
| `G9_GDN_SOPT`, `G9_MTP_FILL`, `G9_PIPE_MTP`, `G9_PNXT_A`, `ruby_kit`, LoRA, Gemini/FIM/Responses-ext, `G9_PLE_IO=direct` | **Still open** (P1 carryover; note `G9_GDN_SCAN2` in v2.2.4 supersedes `G9_GDN_SOPT`). |

---

## Summary of v2.2.4 (`e4f59b6..26383db`)

| Priority | Item | Upstream refs | gfx900 / MI25 fit | Conflict |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | Chat template Jinja parser: unary sign after `else` (`#112`) | `03e59eb` | Pure host C++ (4 lines in `third_party/llama.cpp/common/jinja/parser.cpp`). Fixes NemoChonk/Nemotron Jinja templates. | none |
| **P0** | JSON schema `minLength`/`minItems` > 2000 enforcement | `dd1036a` | Pure host C++ (`src/text/text.cpp`, `tools/g9-grammar-test.cpp`). | low |
| **P0** | Cut-off tool-call reply drops repeated thinking; lone `[THINK]`/`<think>` is empty | `45998b7` `0d4f092` | Pure host C++ (`tools/g9-stream.h`, `tools/g9-server.cpp`, `tools/g9-stream-test.cpp`). | low |
| **P0** | Full grammar picks (`G9_GRAMMAR_FULL`), XML `</parameter>` JSON guard, unknown `--chat-template` rejection | `b33f4df` | Pure host C++ (`src/text/text.{h,cpp}`, `tools/g9-grammar-test.cpp`, `tools/g9-server.cpp`). | low–med |
| **P0** | Server shutdown/health/queue guard (`G9_STOP_WAIT`, `G9_HEALTH_STALL`, `G9_QUEUE_MAX`) + reject `n > 1` & `logit_bias` | `bc9d9e3` | Pure host C++ (`tools/g9-server-guard.h`, `tools/g9-api.h`, `tools/g9-server.cpp`). | low–med |
| **P0** | 64 MiB pinned load staging (`G9_LOAD_STAGE_MB`), split-file missing part index fix, mixed GDN alpha/beta `pair_types()`, embedding headroom guard | `81a03b5` `0d96c19` | Pure C++ (`src/core/model.cpp`, `repack.{h,cpp}`, `gguf_file.{h,cpp}`, `embed.hip`). Cuts host pinned RAM during weight load from max tensor size to 64 MiB. | low–med |
| **P0** | DFlash-2 draft cap to remaining reply room (`#110`) | `f0c2f56` | Pure host C++ (4 lines in `dflash2.h`, `g9-gen.cpp`, `g9-server-glimmer.inc`). | low |
| **P0** | Card / kernel target compatibility check (`#114`: `DeviceCaps`, `g9-device`, `g9-device-test`) | `049a875` | Pure HIP runtime queries. Adapt `characterise()` + `G9_KERNEL_TARGET` to support `gfx900` (Vega 10) as well as `gfx906`. | low |
| **P0** | GGUF byte-by-byte structural validator & `g9-ggufscan` (`#113`) | `082c25e` `6d001de` | Pure host C++ (`src/core/gguf_file.{h,cpp}`, `tools/g9-ggufscan.cpp`, `tools/g9-loader-test.cpp`). Refuses damaged GGUFs before GPU load. | low–med |
| **P1** | `#119` Host chat/tokenization speedups (`common/chat` 2× render, `G9_TOK_CACHE`, `G9_INPUT_QUICK`/`G9_SYS_CACHE`, `G9_ARCH_TAIL`) | `9f21cd2` `8182e17` `fc869d2` `57b596d` | Pure host C++; benefits all models and splits on follow-up turns. | low–med |
| **P1** | `#119` Pure-HIP split-reachable Qwen4/27B kernels (`G9_GDN_SCAN2`, `G9_GDN_PRE3_AB`, `G9_MOE_GLUE`, `G9_QSA_FAST`, `G9_ATTN_H`) | `b83bea0` `f7f8249` `cb1cab7` `7fb4d83` `266a647` | **Zero `v_dot4`, zero inline asm, zero split guard.** Directly reachable on 2×16 GiB MI25 `G9_RSPLIT` / `G9_SPLIT` / `G9_TSPLIT`. Port opt-in until measured on MI25. | low–med |
| **P1** | `#114` Q2_0 dequantizer & prefill kernel + `g9-q2route` (`b4994cc`, `88dc688`) | `b4994cc` `88dc688` | **Ported & verified on MI25 (`gfx900`).** `G9_DQ(GGML_TYPE_Q2_0, 64, 18)` + `tools/g9-q2route.cpp` pass `--synthetic` bit-for-bit across all 3 arms (`row-tiled` 73,728/73,728, `G9_DQ_UNTILED=1 row-untiled` 74,112/74,112, `G9_LAYOUT=v4 v4` 73,728/73,728; 0 mismatches). | low |
| **P1** | `#114` `G9_GEMM_SKINNY=1` (fused small-token prefill GEMMs, off by default) | `b4994cc` | **Ported & verified on MI25 (`gfx900`, `job-20261230-180714-8f8fe9`, GPU 0 `250 W` cap).** `g9-iq-skinny-test` PASS 100% across all 8 types × `ROW`/`v4`/`R4` × `M=1..16`, `group`, `fallback`, and real Qwen4 + Muse Glimmer tensors. Tiled path (`k_skinny_tile`) beats `f16 dequant + rocBLAS` by `1.11×–6.84×` at `M=1..8` on wide shapes (`Q4_K ROW 6656×202048` 6.84× @ M=1 / 1.50× @ M=8; `Q6_K ROW 2048×248320` 2.91×..1.77×; `Q8_0 v4 2048×12288` 2.22×..1.18×; `Q4_K v4 19968×6656` 1.82×..1.31×); `#ifdef G9_GFX900` MI25 crossover table added in `gemm_skinny_crossover.inc`, kept opt-in (`0`). | low |
| **P1** | `#108` Muse Glimmer 8-bit KV cache (`f16-q8_0`, `q8_0`) + `--kv` CLI wiring | `c5fceca` | **Ported & verified on 2× MI25 (`G9_TSPLIT=0,1`).** Built natively atop `kv_rotor` + `k_gl_attn_lb` (packed-fp16 v2 tiled decode/batch) + `k_gl_flash_attn_lb` + decode graphs (`f16-q8_0` vs `f16` mean KLD `0.000068`, 12/12 same top, 0 diffs on `forward_n` / 2-slot `decode_batch` / `copy_seq`). | med |
| **P1** | `#107` Muse Glimmer shared prompt prefix across slots (`G9_GL_PREFIX_SHARE`) | `932db1f` `4413d53` `fb9ee28` `b800506` `d6c7af8` | **Ported & verified on 2× MI25 (`G9_TSPLIT=0,1`).** `Glimmer::copy_seq` (all 4 KV modes: `f16`/`f16-q8_0`/`q8_0`/`rotor4`), `CheckpointStore::load_bytes`, `tools/g9-share.h`, `tests/test_share.cpp` (43/43 pass), `GlimmerSlots::borrow()`, and `g9-gen --check-copy` (0 byte diffs, 0 logit diffs). | med |
| **P1** | `#111` Nemotron-Labs-Cascade-3-30B-A3B (`src/models/nemotron-cascade3/`) | `ace89cd` `78b737f` `b899daa` | **Ported & verified on MI25 (`gfx900`).** Pure HIP (zero `v_dot4`); `cascade.hip` + `g9-cascade3-test` + `g9-info`/`g9-gen`/`g9-kld` wired & compiled cleanly for `gfx900`; `Cascade::validate`, `plan_memory`, and `Cascade::fit` verified against real 24.5 GB `cascade-3-Q4_K_M.gguf` (401 tensors, 52 layers; Q3_K/IQ3/IQ2 quants fit 1×16 GiB MI25, or pair with `exp_cache`/split later). | med |
| **P2** | Web dashboard (`ruby serve --console-port`), `ruby plan`/`library`/`compare`/`update`, slim 2 GB Docker image | `85fffb9`..`8a0eaff` `7b2a602` `c0cb8d9` `e36b6da` | Pure Python/HTML/Docker; depends on `scripts/ruby_kit/` from v2.2.3. Port together with `ruby_kit` in a dedicated CLI/console wave. | med–high |
| **P2** | `#119` Piece-major QSA indexer keys (`7eb4838`), `G9_HC_PQ` (`c0b870a`), `G9_HC_MIX4` (`cf69399`) | `7eb4838` `c0b870a` `cf69399` | **`7eb4838` (`q4_ipo`) ported & 50K ABBA-verified on 2× MI25 (always-on, bit-identical, `+1.13%` 49K fill, `+1.26%` 50K `pp1024`, `−2.5%..−2.9%` 51K `tg1`).** `G9_HC_PQ`/`G9_HC_MIX4` remain deferred (guarded `!rs_`, layer-split only). | med |
| **P2** | `G9_TOOL_CHECKPOINT=1` for ordinary thinking-off chats | `11faa61` | 2-line change in `tools/g9-server.cpp` (only needed if `G9_TOOL_CHECKPOINT` is ported). | low |
| **Skip** | Already in `gfx900-mi25`, replaced by ours, or `gfx906`-only asm | see below | Our own PRs `#105`/`#106`/`#120`/`#121`; our dual-MI25 NemoChonk (`#112` alt); our Glimmer HIP graphs (`#109` alt); `#119` asm kernels; `#65`/`#118` `launch_vram.cpp`. | — |

---

## Detailed ISA & Split Audit of `#119` (Faster Qwen4)

| Commit | Switch / Feature | ISA / Asm check | Split reachable on 2×16 GiB MI25? | Action |
| :--- | :--- | :--- | :--- | :--- |
| `9f21cd2` | `common/chat` 2× render instead of 3× | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `8182e17` | `G9_TOK_CACHE` incremental prompt tokenization | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `fc869d2` | `G9_INPUT_QUICK` / `G9_SYS_CACHE` | Pure host C++ | **Yes** (all models) | **Ported (default-on)** |
| `57b596d` | `G9_ARCH_TAIL` skip overwritten resume archive | Pure host C++ | **Yes** (all models) | **Ported (default-on)** |
| `b83bea0` | `G9_GDN_SCAN2` (`k_gdn_pf_scan_c2`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen3.8-27B & Qwen4 `G9_RSPLIT`/`G9_SPLIT`) | **Ported in `#22` (stays opt-in on `gfx900`; see ABBA below)** |
| `f7f8249` | `G9_GDN_PRE3_AB` (alpha/beta 8-tok reuse) | Pure HIP (adapted to `g9_sdot4`, no asm) | **Yes** (Qwen3.8-27B & Qwen4 splits) | **Ported in `#22` (stays opt-in on `gfx900`; see ABBA below)** |
| `cb1cab7` | `G9_MOE_GLUE` (64×64 router, wave-scan offsets, float4 sum) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Ported in `#22`, promoted to default-on on `gfx900`** |
| `7fb4d83` | `G9_QSA_FAST` (`k_qsa_topk2`, `k_qs_score`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Ported (stays opt-in on `gfx900`; see 50K ABBA below)** |
| `266a647` | `G9_ATTN_H` (`k_attn_sel_h`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Ported (`f16` + `q8_0` KV; stays opt-in on `gfx900`; see 50K ABBA below)** |
| `7eb4838` | Piece-major QSA indexer keys (`q4_ipo`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits & slots) | **Ported (always-on; see 50K ABBA below)** |
| `c0b870a` `cf69399` | `G9_HC_PQ` + `G9_HC_MIX4` | Pure HIP | Layer-split only (`!rs_`) | Defer (P2) |
| `302e6c0` | `G9_MMQ_SWZ=0` inside `G9_FAST` | Host (`fast.h` is `gfx906`-only) | No (`fast_device()` is `gfx906`-only) | Skip |
| `dc551b9` | `G9_PF_ASM` (`mmq_pf_asm.inc`) | **1,024× `v_dot4_i32_i8` inline asm** | Does not assemble on `gfx900` | **Skip** |
| `7a5f808` | `G9_MMQ_SG` (`mmq_sg_asm.inc`) | **1,024× `v_dot4_i32_i8` inline asm** | Does not assemble on `gfx900` | **Skip** |
| `4ca772b` | `G9_TAIL4_WB` / `G9_TAIL4_ASM` (`tail4_asm.inc`) | **512× `v_dot4_i32_i8` inline asm** + R11 single-card | Does not assemble on `gfx900` | **Skip** |
| `ab1de2f` | `G9_QSV_ASM` (`qsv_asm.inc`) | Generated `gfx906` inline asm | `gfx906`-tuned asm | **Skip** |
| `bce51fe` | `G9_GDN_SCAN9` (`scan9_asm.inc`) | Generated `gfx906` inline asm | `gfx906`-tuned asm | **Skip** |

---

## Skip

### Already in `gfx900-mi25` (our own upstreamed PRs)

- **`#105` (`0a0d0d9`, `58bdde7`, `cb561f1`):** `mv.hip` 53-unit parallel compile split — originated in `gfx900-mi25`.
- **`#106` (`eeb24cf`):** `G9_VISION_DUAL=1` two-card GPU ViT-G/14 vision — originated in `gfx900-mi25`.
- **`#120` (`24378e5`):** Muse Glimmer tool & JSON schema grammars + client thinking budgets — originated in `gfx900-mi25`.
- **`#121` (`ea75c6e`, `81990c0`):** `k_gl_attn_v2` packed fp16 long-context attention (`G9_GL_ATTN_V2`) — originated in `gfx900-mi25`.

### Replaced by our own `gfx900-mi25` implementations

- **`#112` Upstream single-card NemoChonk (`b80eb1e`):** Our `src/models/nemochonk/` already supports 2×16 GiB MI25 row split (`G9_RSPLIT`), `CommN`, bounded host expert staging (`#20` `29c1786`), radix top-K, `f16`/`q8_0`/`rotor4` KV, and KLD/MTP-3 verified decoding.
- **`#109` Upstream Glimmer HIP graphs (`bb961a7`, `393b2aa`):** Our `src/models/muse-glimmer/` already has decode & draft HIP graphs (`G9_GL_GRAPH`) and `G9_DFL_COMPACT_HEAD` (`3655721` equivalent).
- **Single-resident model switching (`#19`):** Already in `gfx900-mi25` (`a27edcf`).

### `gfx906`-only hardware / assembly

- **`#65` / `#118` `src/core/launch_vram.cpp` (`97128cf`, `b327aa9`, `15d5ce3`, `61d52cf`, `b43cad6`):** Explicitly targets `gfx906` 32 GB cards whose PCIe BAR exposes only 16 of 32 GB (MI25 is 16 GB total) and emits `gfx906` machine-code prefetch stubs.
- **`#119` inline-asm kernels:** `mmq_pf_asm.inc`, `mmq_sg_asm.inc`, `tail4_asm.inc`, `qsv_asm.inc`, `scan9_asm.inc` (literal `v_dot4_i32_i8` / `gfx906` ISA; cannot assemble on `gfx900`).

---

## Dual-MI25 (`gfx900`) ABBA Benchmark Results (`#22` / `5bc1fe8`)

Paired A/B/B/A measurements of the three `#119` pure-HIP prefill switches ported in `#22` (`5bc1fe8`), verifying exact 64-bit FNV-1a logit bit-identity (`pp512`, `pp2048`) and 32-token greedy decode bit-identity (`tg32`).

- **Hardware provenance:** `toaster`, 2× AMD Radeon Instinct MI25 (`gfx900:xnack-`, 16 GiB HBM2 each), **75 W/card power cap** (verified via `rocm-smi` and sysfs `power1_cap = 75000000 uW`; peak temps `50°C` edge / `57°C` mem on Qwen4 and `58°C` edge / `66°C` mem on Qwen3.8-27B), ROCm 6.3.4 (`rocm/dev-ubuntu-24.04:6.3.4-complete`), kernel `7.0.0-48-generic`.
- **Protocol:** `ctx=4096`, `pchunk=2048`, `kv_q8=1`, 1 warmup + 3 repeats/arm (median tok/s), paired `A1 / B1 / B2 / A2` on the same node against all-off baseline (`G9_GDN_SCAN2=0 G9_GDN_PRE3_AB=0 G9_MOE_GLUE=0`).

### Qwen4-35B-A3B UD-Q4_K_XL (`G9_RSPLIT=0,1`, `job-20261229-141656-54b323`)

All arms bit-identical (`pp512 h=3a98816106a1657a`, `pp2048 h=b8da7bf8d52644ad`, `tg32 h=ca79aeb92ea09d18`, steady-state `tg32 ~78–82 tok/s`):

| Switch (`=1` vs baseline) | `pp512` (tok/s) | `pp512` Δ | `pp2048` (tok/s) | `pp2048` Δ | Bit-ID (`512/2048/tg`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `G9_GDN_SCAN2` | `749.37 → 746.75` | `−0.35%` | `874.77 → 883.51` | `+1.00%` | `1/1/1` |
| `G9_GDN_PRE3_AB` | `750.48 → 741.04` | `−1.26%` | `878.62 → 892.26` | `+1.55%` | `1/1/1` |
| **`G9_MOE_GLUE`** | **`742.26 → 757.03`** | **`+1.99%`** | **`879.82 → 888.68`** | **`+1.01%`** | **`1/1/1`** |
| `G9_GDN_PRE3_AB + G9_MOE_GLUE` | `748.47 → 762.35` | `+1.85%` | `880.65 → 891.31` | `+1.21%` | `1/1/1` |
| `ALL` (`SCAN2 + PRE3_AB + MOE_GLUE`) | `751.09 → 759.04` | `+1.06%` | `878.79 → 895.71` | `+1.93%` | `1/1/1` |

### Qwen3.8-27B UD-Q6_K (`G9_TSPLIT=0,1`, `job-20261229-135258-17f791`)

All arms bit-identical (`pp512 h=45d26c9de5e71d6e`, `pp2048 h=951a49df263035dc`, `tg32 h=131eff01ed66f688`, `tg32 ~10.6 tok/s`):

| Switch (`=1` vs baseline) | `pp512` (tok/s) | `pp512` Δ | `pp2048` (tok/s) | `pp2048` Δ | Bit-ID (`512/2048/tg`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `G9_GDN_SCAN2` | `132.50 → 130.69` | `−1.37%` | `128.23 → 127.11` | `−0.87%` | `1/1/1` |
| `G9_GDN_PRE3_AB` | `132.72 → 133.01` | `+0.22%` | `128.19 → 128.39` | `+0.16%` | `1/1/1` |
| `G9_GDN_SCAN2 + G9_GDN_PRE3_AB` | `133.47 → 133.89` | `+0.31%` | `128.69 → 129.00` | `+0.24%` | `1/1/1` |

### Defaults & Follow-up Fixes

- **`G9_MOE_GLUE`:** Promoted to **default-on** (`1`) on `G9_GFX900` (unambiguous win across both `pp512` and `pp2048` on Qwen4 MoE, bit-identical, zero impact on dense models; still overridable via `G9_MOE_GLUE=0`).
- **`G9_GDN_SCAN2` & `G9_GDN_PRE3_AB`:** Kept **opt-in** (`0`) on `G9_GFX900` at 75 W/card (`G9_GDN_SCAN2` regresses dense 27B and Qwen4 `pp512`; `G9_GDN_PRE3_AB` wins on `pp2048` `+1.55%` and dense 27B `+0.16%..+0.22%` but regresses standalone Qwen4 `pp512` `−1.26%`).
- **`G9_PLE` standalone split-file open:** `qwen35.hip` now opens `QwenOptions::ple_path` / `G9_PLE` via `GGUFFile::open_part()` (`alone=true`) instead of `open()`, so a relocated or renamed split-2 n-gram table (e.g. `Qwen4-35B-A3B-engram-Q5_1-split00002.gguf`) loads without failing the `<stem>-0000k-of-0000N.gguf` split-name check.

---

## Dual-MI25 (`gfx900`) Long-Context QSA Benchmark (`G9_QSA_FAST` & `G9_ATTN_H`)

Verified and benchmarked `G9_QSA_FAST` (`7fb4d83`) and `G9_ATTN_H` (`266a647`, extended to both `f16` and `q8_0` KV) on `toaster` (`2× MI25 / gfx900:xnack-`, 75 W/card cap, ROCm 6.3.4, kernel `7.0.0-48-generic`, peak temps `54°C` edge / `61°C` mem) running `Qwen4-35B-A3B-UD-Q4_K_XL` (`G9_RSPLIT=0,1`, host-mmap engram table) at real prefilled long contexts (16K, 36K, and 50K tokens).

- **Multi-GPU `G9_QSA_AUDIT=1` fix:** Upstream `7fb4d83` used a single global `static QsaAudit g_qsa_audit`, causing rank 1 on `G9_RSPLIT=0,1` to page-fault writing GPU 0's pointers. Fixed to per-device `QsaAudit` scratch; verified `0 scores, 0 list entries differ` across 2,000 groups on both GPU 0 and GPU 1 (`job-20261230-152356-76005d`).
- **Bit-exactness:** 100% identical 64-bit FNV-1a logit hashes across all arms (`pp`, `tg1`, `fwd3`, `fwd5`) for both `f16` and `q8_0` KV at 16K, 36K (`job-20261230-152356-76005d`), and 50K (`job-20261230-154837-6dbe8c`).
- **`G9_GEMM_SKINNY` (`b4994cc`) skipped:** Only dispatches when `g.i8` (`G9_GEMM_I8=1`, off by default on `gfx900`) and `M <= 4` (where `gfx900` already uses matvecs).

### 50K Real-Context GPU-Event Breakdown (`G9_PARTS=1`, `job-20261230-154837-6dbe8c`)

Prefilled `49,152` real tokens (`pchunk=2048`), timed `pp1024` at 49K depth + 64 warm-PLE passes each of `tg1` (`nt=1`), `fwd3` (`nt=3`), and `fwd5` (`nt=5`). GPU pass ms = mean of card 0 and card 1 over 68 passes (`G9_PARTS=1`, excluding host PLE mmap jitter).

#### `f16` KV (vs steady-state baseline `FAST=0 ATTN_H=0`: `gpu 1c=11.763 / 3c=17.519 / 5c=20.807 ms`, `pp1024=1157.31 ms`)

| Config | `gpu 1c` Δ | `gpu 3c` Δ | `gpu 5c` Δ | `wall 1c` Δ | `wall 5c` Δ | `pp1024` Δ | Bit-ID |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `G9_QSA_FAST=1` (`score + topk2`) | `+2.75%` | `+1.42%` | `+2.32%` | `+2.99%` | `+3.74%` | `+2.05%` | `4/4` |
| `G9_QSA_FAST=2` (`score + topk_r`) | `−0.97%` | `+0.99%` | `+2.42%` | `+3.10%` | `+1.47%` | `+1.08%` | `4/4` |
| **`G9_ATTN_H=1` (`k_attn_sel_h`)** | **`−2.18%`** | **`−1.01%`** | **`+1.63%`** | **`−1.96%`** | **`+2.57%`** | **`−0.28%`** | **`4/4`** |
| `G9_QSA_FAST=1 + G9_ATTN_H=1` | `−0.14%` | `+0.91%` | `+1.75%` | `−0.34%` | `+3.33%` | `−0.11%` | `4/4` |
| `G9_QSA_FAST=2 + G9_ATTN_H=1` | `−1.34%` | `+1.58%` | `+2.17%` | `+1.77%` | `+3.36%` | `+0.66%` | `4/4` |

#### `q8_0` KV (vs paired baseline avg `gpu 1c=11.741 / 3c=17.629 / 5c=20.904 ms`, `pp1024=1390.81 ms`)

| Config | `gpu 1c` Δ | `gpu 3c` Δ | `gpu 5c` Δ | `wall 1c` Δ | `wall 5c` Δ | `pp1024` Δ | Bit-ID |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`G9_ATTN_H=1` (`k_attn_sel_h`)** | **`−1.76%`** | **`+0.20%`** | **`−1.05%`** | **`−2.50%`** | **`−1.13%`** | **`−0.96%`** | **`4/4`** |
| `G9_QSA_FAST=2 + G9_ATTN_H=1` | `+0.51%` | `+1.36%` | `−1.67%` | `+1.21%` | `+1.17%` | `−2.27%` | `4/4` |

*(At 36K paired ABBA in `job-20261230-152356-76005d`, `G9_ATTN_H=1` on `q8_0` KV also won `−6.48%` on `tg1_ms`: `14.113 → 13.199 ms`, `−0.46%` on `fwd3_ms`, `+0.65%` on `fwd5_ms`.)*

### Defaults

- **`G9_QSA_FAST`:** Kept **opt-in (`0`)** on `G9_GFX900` (`1` elsewhere). Direct `FAST=1` vs `FAST=2` comparison proves our existing coalesced `k_qsa_topk_r` beats `k_qsa_topk2` on Vega 10 (`gfx900`), while `k_qs_score` for 1–7 queries regresses `nt=3` (`+0.99%`) and `nt=5` (`+2.42%`).
- **`G9_ATTN_H`:** Kept **opt-in (`0`)** on `G9_GFX900` (`1` elsewhere), enabled for both `f16` and `q8_0` KV when opted in. Clear win on `q8_0` KV (`−1.8%` to `−6.5%` on `tg1`, `−1.1%` on `fwd5`) and `f16` `nt=1/3` (`−2.2% / −1.0%`), but regresses `f16` `nt=5` (`+1.6%` GPU / `+2.6%` wall).
- **`G9_INPUT_QUICK`, `G9_SYS_CACHE`, `G9_ARCH_TAIL`:** **Default-on (`1`)** (pure host C++ follow-up speedups, compile-verified on ROCm 6.3.4 `clang++`). `G9_REUSE_LOG` defaults off (`0`).

### 50K Real-Context Paired ABBA: Piece-Major QSA Indexer Keys (`7eb4838`, `q4_ipo`)

Ported `7eb4838` across all QSA indexer key writers (`k_idx_pool`, `k_q4_r8_prep`, `k_idx_pool_b`), readers (`k_qsa_score`, `k_qs_score`, `k_qsa_score_b`), `qsa_init`, and `Qwen35::seq_regions`, and ran a paired A/B/B/A benchmark (`job-20261230-170752-ecf503`) on `toaster` (`2× MI25 / gfx900:xnack-`, ROCm 6.3.4, kernel `7.0.0-48-generic`, GPU 0 `250 W` / GPU 1 `75 W` power cap, peak temps `63°C` edge / `75°C` junc / `68°C` mem) running `Qwen4-35B-A3B-UD-Q4_K_XL` (`G9_RSPLIT=0,1`, `kv_q8=1`, `pchunk=2048`, host-mmap engram table).

- **Bit-exactness:** 10/10 exact 64-bit FNV-1a logit hashes match between row-major baseline and piece-major `q4_ipo` across both `kv_q8=1` and `kv_q8=0` at 4K depth (`pp1024`, `fwd3`, `fwd5`, `tg8`, and 2-slot `decode_batch` `batch8`); 4/4 exact hashes match across all 5 arms at 50K depth (`h_pp=0322181f238a1b85`, `h_f3=f9d0b05927b0782a`, `h_f5=5f60494cffa263f0`, `h_tg=a5d2a618a9929805`); multi-GPU `G9_QSA_AUDIT=1 G9_QSA_FAST=1` reports 0 diffs.
- **Paired ABBA (`A1 / B1 / C1(FAST=2) / B2 / A2`, `G9_PARTS=1`):**

| Metric (`50K` depth, `G9_QSA_FAST=0`) | Base mean (`A1/A2`) | `q4_ipo` mean (`B1/B2`) | Δ | Bit-ID |
| :--- | ---: | ---: | ---: | :---: |
| `fill49k` (`24×2048` chunks, wall) | `56.825 s` (`2356.21 ms/ch`) | **`56.185 s` (`2329.97 ms/ch`)** | **`−1.13%` (`+1.14%` tok/s)** | `✓` |
| `pp1024` at `49K→51K` (wall / GPU) | `1281.61 ms` (`799.00 tok/s`) | **`1265.63 ms` (`809.08 tok/s`)** | **`−1.25%` (`+1.26%` tok/s)** | `✓` |
| `tg1` at `51.2K` (wall) | `14.160 ms` | **`13.800 ms`** | **`−2.54%`** | `✓` |
| `tg1` at `51.2K` (GPU card 1 / card 0) | `11.591 / 12.041 ms` | **`11.295 / 11.691 ms`** | **`−2.55% / −2.90%`** | `✓` |
| `fwd3` at `51.2K` (GPU card 1 / card 0) | `16.732 / 17.108 ms` | **`16.641 / 17.085 ms`** | **`−0.54% / −0.13%`** | `✓` |
| `fwd5` at `51.2K` (GPU card 1 / card 0) | `19.713 / 20.293 ms` | `19.960 / 20.537 ms` (`B1: 19.735/20.312`) | `~0%` | `✓` |

- **Decision:** Always-on piece-major layout (matching upstream `7eb4838`), as `q4_ipo` accelerates both `k_qs_score` (prefill) and `k_qsa_score` (decode) with zero bit drift. Arm `C1` (`G9_QSA_FAST=2` + `q4_ipo`, `pp1024 = 812.72 tok/s`, `tg1 = 13.802 ms`, `fwd3 = 19.436 ms`, `fwd5 = 22.955 ms`) confirmed `G9_QSA_FAST=0` remains the better default on `G9_GFX900`.
