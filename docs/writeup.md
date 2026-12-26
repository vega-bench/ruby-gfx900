# 453–485 tok/s Claude Code Edits (and 179–230 tok/s Cold Code) on Qwen4-35B at 196K Context Using Two $120 2017 AMD MI25s

Two used **AMD Instinct MI25** GPUs cost roughly **$240–$300** on eBay. Together they give you **32 GiB of HBM2** at **968 GB/s aggregate bandwidth**—more VRAM and comparable memory bandwidth to modern $2,000+ consumer cards, inside a $250 surplus Dell Precision 5820 workstation.

The catch is everything else: AMD dropped official ROCm support for Vega 10 (`gfx900`) years ago, the silicon has no hardware `v_dot4` (`dp4a`) and no matrix cores (`MFMA`), the cards ship as passive datacenter heatsinks, and flashing them to Radeon Pro WX 9100 caps power at 170 W.

Over the past two weeks, we unlocked the hardware, pushed `llama.cpp` Vulkan as far as it would go (~79 tok/s), and ported [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT) to `gfx900` through Waves 1–13 ([`v0.13-wave13`](https://github.com/vega-bench/ruby-gfx900/releases/tag/v0.13-wave13), now with prebuilt ROCm 6.3.4 Docker images at `ghcr.io/vega-bench/ruby-gfx900:latest`). Here is how two 2017 cards ended up running **Qwen4-35B-A3B (`UD-Q4_K_XL`)** at **196K context** with **179–230 tok/s** greedy code (**189–204 tok/s** sampled `t=1`), **~1,690–1,965 tok/s** prefill, and **453–468 tok/s** on Claude Code `Read → Write` file edits (**485 tok/s** on a 28K-token file), alongside **Muse Glimmer 1.5 30B** at **104.7 tok/s** cold code, **111.8–276 tok/s** edits (**4.4×+ Vulkan**), **132.8 tok/s** 4-slot serving, **560 tok/s** prefill, and dual-card GPU ViT-G/14 vision (**up to 339× CPU**), plus **Qwen3.8-27B (`UD-Q6_K`)** at **41–42 tok/s** MTP decode (**+46%**) and **324 tok/s** `pp2048`. All of it passes with **0/3,774** Qwen4 diffs, **0/24** Glimmer diffs, **KLD 0.0265**, and **0** GPU faults.

![Decode Progression](../charts/progression.png)

### Live 1.0× Real-Time Capture (455.5 tok/s + Dual-MI25 Sysfs Telemetry)

[![455 tok/s Live Dual-MI25 Claude Code Edit Demo (1.0× Real-Time)](../charts/demo-455tps.gif)](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4)

*Real-time (`1.0×`) `/v1/messages` capture on Wave 9: 3,417-token numbered `Read` prompt → 2,058-token `Write` edit in **4.52 s (`455.5 tok/s`)** with live 100 ms sysfs power (`49 W` idle, `477 W` peak combined) and temps ([full 1080p MP4](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4)). Wave 8 wrote the same text at `387.1 tok/s`.*

---

## 1. Unlocking the Hardware Without Melting It

Before touching a single GPU kernel, three workstation/firmware quirks were leaving half the hardware on the table:

1. **16 GiB ReBAR on a Dell Precision 5820:** Dell's BIOS `2.51.1` defaults Intel's hidden `SocketCommonRcConfig` MMIO High Granularity Size (`GUID 4402ca38-808f-4279-bcec-5baf8d59092f`, offset `0x04`) to `1G`, trapping each MI25 behind a 256 MiB BAR0 window. Flipping that single UEFI variable to `64G` (`0x0003`) via `setup_var.efi` gave all four Skylake-E root buses 64 GiB windows and lit up full **16 GiB ReBAR** on both cards.
2. **The 140 mV `amdgpu` AVFS trap:** Flashing to the signed WX 9100 VBIOS drops `SocketPowerLimit` from 260 W to 170 W. You can raise it back to 250 W at runtime with `upp`—but `amdgpu` automatically sends `DisableSmuFeatures(AVFS)` whenever a custom `pp_table` is written, dropping Vega 10 onto static voltages **~140 mV higher** at 1 GHz.
   * **Fix:** [`vega10_avfs_keep.c`](../mi25-kit/vega10-avfs-keep/vega10_avfs_keep.c) (originally authored in [`superslor/slor-gfx900`](https://github.com/superslor/slor-gfx900), GPL-2.0)—a 56-line `kprobe` module that strips `AVFS_FEATURE` (`bit 10`) out of `DisableSmuFeatures` calls in `vega10_enable_smc_features`. AVFS stays active, clocks stay high, and temps stay manageable.
3. **Cooling passive cards in a tower:** Both dies and HBM2 interposers were repasted with **PTM7950**, the PCIe bay was ducted to seal intake airflow, and an external high-static-pressure exhaust fan + thermal stepper (`250 → 200 → 165 → 135 → 115 → 95 W`) keeps HBM2 under 80 °C and junction under 85 °C.

---

## 2. Why `llama.cpp` Hit a Wall at ~79 tok/s

On dual MI25s, `llama.cpp` Vulkan (`RADV`, Mesa 26.3.1) is genuinely good—especially after patching a few GCN bottlenecks (reverting the sync_fd regression, fixing `amdgpu` userptr page walks, and enabling Qwen4 Vulkan fusions). With a pinned MTP draft head on Qwen4-35B-A3B Q4, production `llama.cpp` hit **78.7 tok/s** greedy code (`83.2 tok/s` with experimental GPU spin-wait all-reduce).

Stock `llama.cpp` HIP on `gfx900`, meanwhile, was actually *slower* than Vulkan (and had cross-device event sync bugs on dual cards). To break past ~80 tok/s, we needed native-quant HIP kernels designed specifically for Vega's wave64 architecture and fused Gated DeltaNet layers.

---

## 3. Porting `ruby-gfx906` to `gfx900` (Waves 1 → 13)

[`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) already proved how fast custom HIP kernels can be on `gfx906` (MI50 / MI60 / Radeon VII). Porting it to `gfx900` meant working around everything Vega 10 lacks compared to Vega 20:

* **No `v_dot4` (`dp4a`):** Emulated `sdot4` in inline GCN assembly (`34e0158`) plus `--fp-contract=off` correctness fixes so KLD stayed clean.
* **Instruction-fetch stalls on unrolled K-quant loops:** Rolling the inner loops in `k_ffn`, `k_hcfn`, and `k_q4_hcf` shrank hot kernel footprints and immediately freed decode throughput.
* **One cross-card exchange per layer:** Cutting `attn_output` / `ssm_out` (`G9_RS_KO`) and routed expert `down` projections (`G9_RS_FFN_COL`) by columns eliminated redundant PCIe all-reduces across the two cards.
* **Narrow MTP `eh_proj` matvecs (`49eea37`):** During speculative decode, the MTP head runs `eh_proj` on `≤ 8` columns. Routing those through matvecs instead of the prefill GEMM cut draft step time from `1.18 ms → 0.98 ms`.
* **196K context via pinned host KV (`G9_KV_HOST=1`):** Both cards sit at **14.2 GiB / 16 GiB VRAM** with KV spilled to pinned host DDR4 (~5.6 GiB GTT at 196K ctx), which costs little decode speed (Claude Code edits: `467.4 tok/s` at 32K, `457.2` at 196K, measured just before the decode graphs).
* **Wave 7 (`d21dd8a`, `10427ff`, `77811b2`) — breaking 300+ tok/s on edits:**
  * Rolled `rs::k_ffn<*, Q6_K>` down-proj under Vega 10's 32 KiB I-cache (`47.4 → 32.7 KB`, VGPR `128 → 114`, **6 → 0 register spills**).
  * Widened speculative verification (`NMAX 8 → 16`, only +32 MiB VRAM/card), gating wide runs on contiguous matches `≥ 24` tokens so long lookup spans verify up to **13.97 tokens per cycle**.
  * Split `k_hcfn` columns across both cards from `5..16` columns (`G9_HC_CS=5`, bit-identical `8+8` split at `nt=16`).
* **Wave 8 (`4b20eea`..`b51577b`) — breaking 400+ tok/s on edits & 1,270 tok/s prefill:**
  * **Single-read 1–16 column `Q8_0`/`BF16` matvecs & wide `Q6_K` `lm_head` (`mv_gfx900.hip`, `66d616a`):** Reads weights once across all active verification columns, cutting 16-column `lm_head` time from `~3,900 → 1,141 µs` and merging 5 attention matrices (`364 → 94 µs`) with 0 VGPR spills.
  * **Fused side-by-side mixers & multi-column packed MoE (`4b20eea`, `61c940a`, `d8bc267`):** `k_hcw<1..4>` runs mixer norms and the down-projection side by side; `rs::k_ffm` reads each expert once across multiple verification columns using exact packed 16-bit `v_pk_mad_u16`/`v_sad_u16`; `g9_code_pf` + `g9_lsync` keep memory loads in flight across LDS barriers and prefetch kernel code.
  * **Packed 16-bit MoE prefill & row-split MTP (`b51577b`):** `mmqk_pk.inc` doubles MoE prefill MAC throughput on Vega 10 (`pp4096`: `1,012 → 1,269 tok/s`, **+25.3%**), paired with vectorized FP16 depthwise conv, long-sum P2P exchange, and row-split MTP drafting.
* **Wave 9 (`518386d`..`143172f`), 50% faster prefill and edits past 450 tok/s:**
  * **FP16 prefill (`0ba9018`, `c8f8ecd`, `0e6b139`):** the prefill GEMMs run in FP16 through rocBLAS, the mixers' down-projection in a kernel of our own that folds into fp32, and the cards exchange FP16 sums. The shared expert and the mixers each take half of the tokens per card. `pp4096` went from `1,166` to `1,807 tok/s` in the same session (Wave 8 had been published at `1,269`).
  * **All 64 compute units (`9957d7c`, `ae049c8`, `4776e2f`, `6ec856e`, `75d4592`):** the FFN and wide mixer kernels run as 64 blocks, the KV on the host gets the batched dense attention, and each card keeps its own columns of the residual, which halves two exchanges.
  * **Lookup and drafting (`5208b68`, `1f45ea1`, `0be2596`):** a long lookup match now picks up again after an edited line and reads `grep -n` and `diff` output; the MTP head drafts on while the whole chain is likely to hold, up to 6 tokens; a lookup pass checks up to 24 tokens.
  * **Decode graphs (`143172f`):** each card captures a decode pass as a HIP graph and replays it. This is worth 1–2%: no-draft decode went from `108.3` to `110.0 tok/s`, and up to 0.8% is lost with the graphs off. Details in [`docs/dev/decode-graphs.md`](dev/decode-graphs.md).
  * **What did not get faster:** one short greedy prompt on our server bench (`182.5` at 32K in Wave 8, `176.1` now). FP16 prefill rounds it onto another answer that drafts less well. On identical text, decode is 7–13% faster.
* **Waves 10–12 (`w10-integration.txt`, `w12-track1..4.txt`, `w12-gates.txt`) — Muse Glimmer 1.5, Qwen3.8-27B cross-pollination, 51-unit build split & thermal guardrails:**
  * **Wave 10:** Symmetric P2P all-reduce (`G9_RS_P2P=2`), 64-block GDN decode (`G9_RS_GDN_P4=1`), and spill-free prefill attention (`G9_PF_ATT=1`) added `+3.9%` MTP decode (`196.8 → 204.4 tok/s`), `+2.9%` plain decode (`109.9 → 113.1`), and `+2.2%` `pp8192` (`1,652 → 1,689 tok/s`).
  * **Muse Glimmer 1.5 30B (`G9_TSPLIT=0,1` + DFlash-2):** Packed FP16 `v_pk_fma_f16` `k_gl_w4_f16` matvecs (`111.8 tok/s` Claude Code edits, **4.4× Vulkan**), SWA ring buffer (`2303` rows, `421.1 tok/s` prefill past wrap), default-on HIP decode/draft graphs (`+2.5%` plain / `+3.5%` DFlash-2, `dgraph_check` 0 diffs), server checkpoints/chat resume past wrap, and **GPU ViT-G/14 vision** (`110–160×` faster than CPU, cos `≥ 0.9994`).
  * **Qwen3.8-27B (`G9_TSPLIT=0,1`):** Cross-pollinating grouped FP16 prefill GEMMs (`G9_GEMM_KCG=1`), `k_dqt_v4` tiled dequant, and auto-on packed FP16 MTP matvecs (`G9_MV_PK16`) took `pp2048` from `251–261 → 315–324 tok/s` (**+22–24%**) and `--mtp auto` decode from `28.5 → 41.0–42.0 tok/s` (**+32–46%**).
  * **Build, multi-card fit & safety:** Splitting `src/kernels/mv.hip` into **51 parallel units** cut cold `g9core` builds from **66m 12s → 7m 50s** (3,101/3,101 kernels machine-code identical); `g9-info --fit gpu` now sizes all dual-card split modes (including 4-slot `G9_RSPLIT` via `rs_config`); and `mi25-kit/mi25-thermal.sh` adds live junction/HBM/edge guardrails and verified 200/220/250 W cap sweeps (200 W saves ~55 W peak with 0% decode loss).
* **Wave 13 (`v0.13-wave13`, `w13-glimmer.txt`) — Adaptive DFlash-2, Multi-Slot Glimmer, Long-Context Attention & Dual-Card GPU Vision:**
  * **Adaptive DFlash-2 verify widths (`G9_GL_DFL_ADAPT=1`) + double-buffered `k_gl_w4_f16` (`G9_GL_W4_DB=1`):** Cuts wasted draft verifications on non-repetitive text, pushing Muse Glimmer 1.5 cold code from `78.8 → 104.7 tok/s` (**+32.9%** over W12) and cold chat from `49.4 → 70.1 tok/s` (`g9-gen`) / `57–63 tok/s` (`g9-server`, **+50–55%**), bit-exact greedy & seeded. Fixed `G9_LOOKUP_STRIP` bypass lifts Claude Code edits to **111.8–276 tok/s**.
  * **Multi-slot serving (`--slots 2..8`) & long-context `k_gl_attn_v2`:** Batched decode scales to **132.8 tok/s** at 4 slots (**3.20×** solo plain decode, fits `4×148K` ctx, `0/23` server diffs); spill-free packed-FP16 `k_gl_attn_v2` improves 60K-context `W=16` verify by **+22.6%** (`34.95 → 42.85 tok/s`).
  * **Aligned prefill tails, dual-card GPU vision & native grammars:** `G9_GL_PF_PAD=1` pushes `pp354` **+43.1%** (`451.8 tok/s`), `pp2402` to **526.6 tok/s**, and `pp1024` to **560.0 tok/s**; dual-card window-split GPU ViT-G/14 vision (`G9_VISION_DUAL=1`) encodes `896×896` in **1.54 s** (**339×** vs CPU, **2.1×** over W12); plus native ATEM tool/JSON schema grammars and Anthropic `thinking.budget_tokens` lossless under DFlash-2.

Just porting the engine—**with speculative decoding completely turned off (`--mtp 0`)**—jumped decode from `78.7` (Vulkan *with* MTP) to **110.0 tok/s** pure HIP. Turning `--mtp auto` back on takes greedy code to **179–230 tok/s** (**189–204 tok/s** sampled `t=1`) and lookup edits to **453–485 tok/s**.

---

## 4. The Surprise Win: Why Claude Code Edits Hit 453–485 tok/s

When you use a local LLM inside **Claude Code**, a huge fraction of output tokens are file edits (`Write` / `Edit` tool calls) rewriting code that was *just* placed in the prompt by the `Read` tool.

Prompt-lookup speculative decoding *should* crush this workload—except Claude Code's `Read` tool prefixes every line with line numbers:

```text
    41→  def compute(x):
    42→      return x * 2
```

When the model writes the edited file back out *without* those line numbers, verbatim n-gram prompt lookup breaks on every single newline.

Commit `9aff9be` (`G9_LOOKUP_STRIP`, enabled by default) + Wave 7's `NMAX=16` (`10427ff`) + `G9_HC_CS=5` (`77811b2`) solve this cleanly:
1. On the HTTP request thread before queueing, `G9_LOOKUP_STRIP` builds a **line-number-stripped shadow copy** of the prompt token stream (`1.1 ms` overhead for a 2.5K-token prompt, `8.7 ms` for a 28K-token prompt).
2. Combined with `G9_LOOKUP_RUN` (`c565200`) and `NMAX=24` (16 until Wave 9), long contiguous lookup matches verify up to 24 tokens in a single pass without invoking the MTP head.
3. Verification is still 100% exact against the base model—every pass gives the logits that one-token decode gives (`--check-n`).

On real Claude Code `Read → Write` workloads, decode jumped from **216 → 266 tok/s** in Wave 6, **311.9 tok/s** in Wave 7, and **413.7 tok/s** (32K) / **408.3 tok/s** (196K host-KV) in Wave 8, and **468.1 tok/s** (196K host-KV) in Wave 9, with **484.8 tok/s** on 28K-token numbered edits and **471.9 tok/s** on plain unnumbered edits. The official Anthropic SDK, timing from the client, reads **452.9 tok/s** for a `Read → Write` edit.

![Workload Profile](../charts/workloads.png)

---

## 5. Correctness Gates (No Broken Quants)

Speed numbers without parity checks are meaningless. Across Wave 9 (`143172f`) and Wave 12 (`v0.12-wave12`, [`bench/verification/w12-gates.txt`](../bench/verification/w12-gates.txt)):
* **Wave 12 integrated gates (`w12_gates.sh`):** **0 gate(s) failed** — `3,324` kernels in 53 objects (`0` duplicates; `3,101/3,101` matvec kernels machine-code identical across the 51-unit `mv.hip` split), `g9-loader-test` **69/69**, `mi25-thermal` **15/15**, `g9-mvtest` **21/21** (1 & 4 cols), `g9-dqtest` **491/491**, Qwen4 `check-n` **0/3,774** diffs (`KV_HOST=1` and `KV_HOST=0`), **0 GPU page faults, ring timeouts, resets, or IOMMU errors**.
* **Multi-model parity (`w12-track1..3.txt`):** Qwen3.8-27B `G9_MV_PK16` `--check-n` **0/61** diffs & `--check-pf` KLD `0.000587` (`99.1%` top-1); Muse Glimmer 1.5 default-on HIP graphs `--check-n` **0/16** diffs, `dgraph_check` **0/90,828** decode + **0/30,396** DFlash-2 differing args, GPU ViT-G/14 vision `0.9994–0.9997` cosine vs CPU, and bit-identical server checkpoints/chat-resume past SWA wrap.
* **KLD (4×512, Qwen4 vs frozen `llama.cpp` reference):** decode `0.0265 ± 0.0032` (`94.90%` same top-1, PPL `5.365` vs `5.298` reference); prefill (FP16) `0.0181 ± 0.0016` (`95.10%`, PPL `5.295`).
* **Wave 13 Glimmer parity (`w13-glimmer.txt`):** `--check-n` **0/24 diffs** (1K & 30K depth), `dgraph_check` **0/219,240** multi-slot & **0/41,314** plain+DFlash-2 differing args, `test_glimmer_slots.py` **0/23** diffs, `test_glimmer_ckpt.py --mode spec` **0/75** diffs across 5 speculation modes, `test_glimmer_chat` **230/230**, `test_glimmer_api` **79/79**, `test_dflash2` **142/142**.
* **API & test suites:** `g9-api-test` **107 / 107**, `test_glimmer_chat` **230 / 230**, `test_glimmer_api` **79 / 79**, `test_dflash2` **142 / 142**.
* **Independent third-party verification:** Client-side wall-clock measurements using `llama-benchy 0.4.0` (`177.1 tok/s` prose, `1,845 tok/s` honest `pp2048`), official `openai` & `anthropic` Python SDKs (`230.1 ± 16.2 tok/s` cold greedy code, `452.9–465.9 tok/s` edits w/ 6/6 AST+edits PASS, `178.0 tok/s` @ 19.9K prompt), and ROCm/sysfs hardware snapshots are documented in [`docs/verification.md`](verification.md) with raw logs and JSONs committed under [`bench/verification/`](../bench/verification/).

---

## 6. Code, Credits & Next-GPU Hardware Fund

Everything—the `ruby-gfx900` fork, the `vega10_avfs_keep` kernel module, the 250 W unlock scripts, and the benchmark JSONs—is **100% free and open-source**:

* **Engine fork (MIT):** [`vega-bench/ruby-gfx900`](https://github.com/vega-bench/ruby-gfx900) — prebuilt ROCm 6.3.4 Docker image (`docker pull ghcr.io/vega-bench/ruby-gfx900:latest`) and [`v0.13-wave13` tarballs](https://github.com/vega-bench/ruby-gfx900/releases/tag/v0.13-wave13) (forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) — huge credit to G0ldd1; upstream PRs for `G9_LOOKUP_STRIP`, `eh_proj` matvecs, and `/v1/messages` were merged back into `ruby-gfx906`)
* **Independent Verification Report & Raw Logs:** [`docs/verification.md`](verification.md) · [`bench/verification/`](../bench/verification/) · [`bench/verify/`](../bench/verify/)
* **MI25 250 W Unlock & Bring-Up Kit:** [`vega-bench/ruby-gfx900/mi25-kit`](https://github.com/vega-bench/ruby-gfx900/tree/gfx900-mi25/mi25-kit)

### Want This Ported to Your AMD GPU Next?

No paywalls, no "pro" tier. If this saved you from buying a $2,000 GPU—or if you want these kernels and Claude Code lookup optimizations brought to newer AMD silicon—we set up a transparent **Hardware Ladder Fund** to buy the next target cards:

1. **Milestone 1 ($900) — AMD Instinct MI100 (`gfx908`, 32 GiB HBM2):** Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores.
2. **Milestone 2 ($1,800) — AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB):** Brings Ruby's MoE + MTP + `G9_LOOKUP_STRIP` acceleration to consumer RDNA3.
3. **Milestone 3 ($4,500) — AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e):** Single-card 64 GiB / dual-card 128 GiB CDNA2 for 125B+ models.

* **Hardware Fund:** [Ko-fi (`ko-fi.com/vegabench`)](https://ko-fi.com/vegabench)
* **Have a spare MI100 / 7900 XTX / MI210 sitting idle?** Lend it for 30 days (we cover return shipping) or donate it, and that architecture jumps straight to the front of the queue via [GitHub Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).
* *Available for GPU kernel optimization (HIP/Vulkan/CUDA) & local inference consulting via [GitHub Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).*
