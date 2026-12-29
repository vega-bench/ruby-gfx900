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
| **P1** | `#114` Q2_0 dequantizer & prefill kernel + `g9-q2route` (`b4994cc`, `88dc688`) | `b4994cc` `88dc688` | Pure HIP (`src/kernels/gemm.hip`, `tools/g9-q2route.cpp`). Enables Q2_0 dense prefill without falling back. | low |
| **P1** | `#114` `G9_GEMM_SKINNY=1` (fused small-token prefill GEMMs, off by default) | `b4994cc` | Pure HIP (`src/kernels/gemm_skinny.inc`, zero `v_dot4`). Measure crossover table on MI25 before enabling. | low |
| **P1** | `#108` Muse Glimmer 8-bit KV cache (`f16-q8_0`, `q8_0`) | `c5fceca` | Pure HIP. Complements our `kv_rotor` and `q8_0` KV with mixed `f16-q8_0`. | med |
| **P1** | `#107` Muse Glimmer shared prompt prefix across slots (`G9_GL_PREFIX_SHARE`) | `932db1f` `4413d53` `fb9ee28` `b800506` `d6c7af8` | Pure HIP/C++, off by default. Useful for multi-slot MI25 serving. | med |
| **P1** | `#111` Nemotron-Labs-Cascade-3-30B-A3B (`src/models/nemotron-cascade3/`) | `ace89cd` `78b737f` `b899daa` | Pure HIP (zero `v_dot4`). Single-card upstream (IQ4_NL is 18.49 GB > 16 GB MI25, but Q3_K/IQ3/IQ2 quants fit 1×16 GiB MI25, or pair with `exp_cache`/split later). | med |
| **P2** | Web dashboard (`ruby serve --console-port`), `ruby plan`/`library`/`compare`/`update`, slim 2 GB Docker image | `85fffb9`..`8a0eaff` `7b2a602` `c0cb8d9` `e36b6da` | Pure Python/HTML/Docker; depends on `scripts/ruby_kit/` from v2.2.3. Port together with `ruby_kit` in a dedicated CLI/console wave. | med–high |
| **P2** | `#119` Piece-major QSA indexer keys (`7eb4838`), `G9_HC_PQ` (`c0b870a`), `G9_HC_MIX4` (`cf69399`) | `7eb4838` `c0b870a` `cf69399` | Pure HIP (`G9_HC_PQ`/`G9_HC_MIX4` are guarded `!rs_`, so layer-split only; `7eb4838` requires syncing `qwen4_rsplit.inc` + `qwen4_slots_qsa.inc`). | med |
| **P2** | `G9_TOOL_CHECKPOINT=1` for ordinary thinking-off chats | `11faa61` | 2-line change in `tools/g9-server.cpp` (only needed if `G9_TOOL_CHECKPOINT` is ported). | low |
| **Skip** | Already in `gfx900-mi25`, replaced by ours, or `gfx906`-only asm | see below | Our own PRs `#105`/`#106`/`#120`/`#121`; our dual-MI25 NemoChonk (`#112` alt); our Glimmer HIP graphs (`#109` alt); `#119` asm kernels; `#65`/`#118` `launch_vram.cpp`. | — |

---

## Detailed ISA & Split Audit of `#119` (Faster Qwen4)

| Commit | Switch / Feature | ISA / Asm check | Split reachable on 2×16 GiB MI25? | Action |
| :--- | :--- | :--- | :--- | :--- |
| `9f21cd2` | `common/chat` 2× render instead of 3× | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `8182e17` | `G9_TOK_CACHE` incremental prompt tokenization | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `fc869d2` | `G9_INPUT_QUICK` / `G9_SYS_CACHE` | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `57b596d` | `G9_ARCH_TAIL` skip overwritten resume archive | Pure host C++ | **Yes** (all models) | **Port (P1)** |
| `b83bea0` | `G9_GDN_SCAN2` (`k_gdn_pf_scan_c2`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen3.8-27B & Qwen4 `G9_RSPLIT`/`G9_SPLIT`) | **Ported in `#22` (stays opt-in on `gfx900`; see ABBA below)** |
| `f7f8249` | `G9_GDN_PRE3_AB` (alpha/beta 8-tok reuse) | Pure HIP (adapted to `g9_sdot4`, no asm) | **Yes** (Qwen3.8-27B & Qwen4 splits) | **Ported in `#22` (stays opt-in on `gfx900`; see ABBA below)** |
| `cb1cab7` | `G9_MOE_GLUE` (64×64 router, wave-scan offsets, float4 sum) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Ported in `#22`, promoted to default-on on `gfx900`** |
| `7fb4d83` | `G9_QSA_FAST` (`k_qsa_topk2`, `k_qs_score`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Port (P1, opt-in until measured)** |
| `266a647` | `G9_ATTN_H` (`k_attn_sel_h`) | Pure HIP (no `v_dot4`, no asm) | **Yes** (Qwen4 splits) | **Port (P1, opt-in until measured)** |
| `7eb4838` | Piece-major QSA indexer keys (`q4_ipo`) | Pure HIP | Yes (needs `qwen4_rsplit.inc` sync) | Defer (P2) |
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
