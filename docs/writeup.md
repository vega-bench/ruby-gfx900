# 312 tok/s Claude Code Edits (and 160 tok/s Cold Decode) on Qwen4-35B at 196K Context Using Two $120 2017 AMD MI25s

Two used **AMD Instinct MI25** GPUs cost roughly **$240–$300** on eBay. Together they give you **32 GiB of HBM2** at **968 GB/s aggregate bandwidth**—more VRAM and comparable memory bandwidth to modern $2,000+ consumer cards, inside a $250 surplus Dell Precision 5820 workstation.

The catch is everything else: AMD dropped official ROCm support for Vega 10 (`gfx900`) years ago, the silicon has no hardware `v_dot4` (`dp4a`) and no matrix cores (`MFMA`), the cards ship as passive datacenter heatsinks, and flashing them to Radeon Pro WX 9100 caps power at 170 W.

Over the past week, we unlocked the hardware, pushed `llama.cpp` Vulkan as far as it would go (~79 tok/s), and then ported [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT) to `gfx900`. Here is how two 2017 cards ended up running **Qwen4-35B-A3B (`UD-Q4_K_XL`)** at **196K context** with **159–160 tok/s** greedy code (**140.7 tok/s** sampled `t=1`) and **309–312 tok/s** on real Claude Code `Read → Write` file edits (**320 tok/s** plain edits)—**4.0× faster** than `llama.cpp` Vulkan, with **0/2,741** verification diffs, **KLD 0.0265**, and **45/45** churn+abort stress tests passing at 196K context.

![Decode Progression](../charts/progression.png)

---

## 1. Unlocking the Hardware Without Melting It

Before touching a single GPU kernel, three workstation/firmware quirks were leaving half the hardware on the table:

1. **16 GiB ReBAR on a Dell Precision 5820:** Dell's BIOS `2.51.1` defaults Intel's hidden `SocketCommonRcConfig` MMIO High Granularity Size (`GUID 4402ca38-808f-4279-bcec-5baf8d59092f`, offset `0x04`) to `1G`, trapping each MI25 behind a 256 MiB BAR0 window. Flipping that single UEFI variable to `64G` (`0x0003`) via `setup_var.efi` gave all four Skylake-E root buses 64 GiB windows and lit up full **16 GiB ReBAR** on both cards.
2. **The 140 mV `amdgpu` AVFS trap:** Flashing to the signed WX 9100 VBIOS drops `SocketPowerLimit` from 260 W to 170 W. You can raise it back to 250 W at runtime with `upp`—but `amdgpu` automatically sends `DisableSmuFeatures(AVFS)` whenever a custom `pp_table` is written, dropping Vega 10 onto static voltages **~140 mV higher** at 1 GHz.
   * **Fix:** [`vega10_avfs_keep.c`](../mi25-kit/vega10-avfs-keep/vega10_avfs_keep.c)—a 56-line GPL-2.0 `kprobe` module that strips `AVFS_FEATURE` (`bit 10`) out of `DisableSmuFeatures` calls in `vega10_enable_smc_features`. AVFS stays active, clocks stay high, and temps stay manageable.
3. **Cooling passive cards in a tower:** Both dies and HBM2 interposers were repasted with **PTM7950**, the PCIe bay was ducted to seal intake airflow, and an external high-static-pressure exhaust fan + thermal stepper (`250 → 200 → 165 → 135 → 115 → 95 W`) keeps HBM2 under 80 °C and junction under 85 °C.

---

## 2. Why `llama.cpp` Hit a Wall at ~79 tok/s

On dual MI25s, `llama.cpp` Vulkan (`RADV`, Mesa 26.3.1) is genuinely good—especially after patching a few GCN bottlenecks (reverting the sync_fd regression, fixing `amdgpu` userptr page walks, and enabling Qwen4 Vulkan fusions). With a pinned MTP draft head on Qwen4-35B-A3B Q4, production `llama.cpp` hit **78.7 tok/s** greedy code (`83.2 tok/s` with experimental GPU spin-wait all-reduce).

Stock `llama.cpp` HIP on `gfx900`, meanwhile, was actually *slower* than Vulkan (and had cross-device event sync bugs on dual cards). To break past ~80 tok/s, we needed native-quant HIP kernels designed specifically for Vega's wave64 architecture and fused Gated DeltaNet layers.

---

## 3. Porting `ruby-gfx906` to `gfx900` (Waves 1 → 7)

[`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) already proved how fast custom HIP kernels can be on `gfx906` (MI50 / MI60 / Radeon VII). Porting it to `gfx900` meant working around everything Vega 10 lacks compared to Vega 20:

* **No `v_dot4` (`dp4a`):** Emulated `sdot4` in inline GCN assembly (`bad719e`) plus `--fp-contract=off` correctness fixes so KLD stayed clean.
* **Instruction-fetch stalls on unrolled K-quant loops:** Rolling the inner loops in `k_ffn`, `k_hcfn`, and `k_q4_hcf` shrank hot kernel footprints and immediately freed decode throughput.
* **One cross-card exchange per layer:** Cutting `attn_output` / `ssm_out` (`G9_RS_KO`) and routed expert `down` projections (`G9_RS_FFN_COL`) by columns eliminated redundant PCIe all-reduces across the two cards.
* **Narrow MTP `eh_proj` matvecs (`0d3d6fd`):** During speculative decode, the MTP head runs `eh_proj` on `≤ 8` columns. Routing those through matvecs instead of the prefill GEMM cut draft step time from `1.18 ms → 0.98 ms`.
* **196K context via pinned host KV (`G9_KV_HOST=1`):** Both cards sit at **14.5 GiB / 16 GiB VRAM** with KV spilled to pinned host DDR4 (~5.6 GiB GTT at 196K ctx; fit allows up to 250K), barely denting decode speed (`159.4 → 156.7 tok/s` from 32K to 196K).
* **Wave 7 (`bef194a`, `647d690`, `ced33b5`) — breaking 300+ tok/s on edits:**
  * Rolled `rs::k_ffn<*, Q6_K>` down-proj under Vega 10's 32 KiB I-cache (`47.4 → 32.7 KB`, VGPR `128 → 114`, **6 → 0 register spills**).
  * Widened speculative verification (`NMAX 8 → 16`, only +32 MiB VRAM/card), gating wide runs on contiguous matches `≥ 24` tokens so long lookup spans verify up to **13.97 tokens per cycle**.
  * Split `k_hcfn` columns across both cards from `5..16` columns (`G9_HC_CS=5`, bit-identical `8+8` split at `nt=16`).

Just porting the engine—**with speculative decoding completely turned off (`--mtp 0`)**—jumped decode from `78.7` (Vulkan *with* MTP) to **97.1 tok/s** pure HIP. Turning `--mtp auto` back on pushed greedy code to **159–160 tok/s** (**140.7 tok/s** sampled `t=1`) and widened lookup edits past **310–320 tok/s**.

---

## 4. The Surprise Win: Why Claude Code Edits Hit 309–320 tok/s

When you use a local LLM inside **Claude Code**, a huge fraction of output tokens are file edits (`Write` / `Edit` tool calls) rewriting code that was *just* placed in the prompt by the `Read` tool.

Prompt-lookup speculative decoding *should* crush this workload—except Claude Code's `Read` tool prefixes every line with line numbers:

```text
    41→  def compute(x):
    42→      return x * 2
```

When the model writes the edited file back out *without* those line numbers, verbatim n-gram prompt lookup breaks on every single newline.

Commit `8cd7120` (`G9_LOOKUP_STRIP`, enabled by default) + Wave 7's `NMAX=16` (`647d690`) + `G9_HC_CS=5` (`ced33b5`) solve this cleanly:
1. On the HTTP request thread before queueing, `G9_LOOKUP_STRIP` builds a **line-number-stripped shadow copy** of the prompt token stream (`1.1 ms` overhead for a 2.5K-token prompt, `8.7 ms` for a 28K-token prompt).
2. Combined with `G9_LOOKUP_RUN` (`3f25b8d`) and `NMAX=16`, long contiguous lookup matches verify up to 16 tokens in a single pass without invoking the MTP head.
3. Verification is still 100% exact against the base model—zero quality loss, identical greedy output SHAs.

On real Claude Code `Read → Write` workloads, decode jumped from **216 → 266 tok/s** in Wave 6 and to **311.9 tok/s** (32K) / **309.4 tok/s** (196K host-KV) in Wave 7—with **317.2 tok/s** on long numbered edits and **320.3 tok/s** on plain unnumbered edits.

![Workload Profile](../charts/workloads.png)

---

## 5. Correctness Gates (No Broken Quants)

Speed numbers without parity checks are meaningless, so Wave 7 (`ced33b5`) had to pass:
* **`g9-gen --check-n --mtp 1 --ctx 8192`:** `0 / 2,741` columns differ (`max |diff| = 0`) for both `G9_HC_CS=5` and `G9_HC_CS=0`
* **Decode KLD (4×512):** `0.0265 ± 0.0032` (`94.90%` same top-1, PPL `5.365` vs `5.298` reference)
* **45-request churn + midstream-abort stress test @ 196K ctx:** 37 completed + 8 midstream aborts, **0 greedy SHA mismatches**, **0 `rsplit` timeouts**, **0 new `dmesg` GPU faults**, `max_apc = 13.97`, temps held at 70 / 80 / 78 °C
* **API compliance (`g9-api-test`):** `58 / 58` checks passing on `/v1/messages` (including `tool_reference`, `output_config.effort`, and `system`/`developer` roles)

---

## 6. Code, Credits & Next-GPU Hardware Fund

Everything—the `ruby-gfx900` fork, the `vega10_avfs_keep` kernel module, the 250 W unlock scripts, and the benchmark JSONs—is **100% free and open-source**:

* **Engine fork (MIT):** [`vega-bench/ruby-gfx900`](https://github.com/vega-bench/ruby-gfx900) (forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) — huge credit to G0ldd1; upstream PRs for `G9_LOOKUP_STRIP`, `eh_proj` matvecs, and `/v1/messages` are submitted back to `ruby-gfx906`)
* **MI25 250 W Unlock & Bring-Up Kit:** [`vega-bench/ruby-gfx900/mi25-kit`](https://github.com/vega-bench/ruby-gfx900/tree/gfx900-mi25/mi25-kit)

### Want This Ported to Your AMD GPU Next?

No paywalls, no "pro" tier. If this saved you from buying a $2,000 GPU—or if you want these kernels and Claude Code lookup optimizations brought to newer AMD silicon—we set up a transparent **Hardware Ladder Fund** to buy the next target cards:

1. **Milestone 1 ($900) — AMD Instinct MI100 (`gfx908`, 32 GiB HBM2):** Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores.
2. **Milestone 2 ($1,800) — AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB):** Brings Ruby's MoE + MTP + `G9_LOOKUP_STRIP` acceleration to consumer RDNA3.
3. **Milestone 3 ($4,500) — AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e):** Single-card 64 GiB / dual-card 128 GiB CDNA2 for 125B+ models.

* **Hardware Fund:** Ko-fi / GitHub Sponsors links coming soon — follow [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).
* **Have a spare MI100 / 7900 XTX / MI210 sitting idle?** Lend it for 30 days (we cover return shipping) or donate it, and that architecture jumps straight to the front of the queue via [GitHub Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).
* *Available for GPU kernel optimization (HIP/Vulkan/CUDA) & local inference consulting via [GitHub Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).*
