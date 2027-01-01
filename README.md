<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/banner-light.svg">
  <img alt="ruby-gfx900: Fast HIP LLM Inference for AMD Vega 10 (MI25 · WX 9100 · Vega FE · Vega 56/64)" src="assets/brand/banner-light.svg" width="100%">
</picture>

<br/>

[![Latest Release](https://img.shields.io/badge/release-v0.23-10b981.svg)](https://github.com/vega-bench/ruby-gfx900/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GPU: gfx900](https://img.shields.io/badge/GPU-MI25%20%2F%20WX%209100%20%2F%20Vega%2010-e11d48.svg)](#hardware-tested)
[![ROCm 6.3.4](https://img.shields.io/badge/ROCm-6.3.4%20GHCR%20Docker-6366f1.svg)](#quickstart-prebuilt-docker--rocm-634)
[![Verified: llama-benchy + Official SDKs](https://img.shields.io/badge/Verified-llama--benchy%20%2B%20Official%20SDKs-10b981.svg)](#independent-proof--verification)
[![Hardware Fund](https://img.shields.io/badge/Next%20GPU%20Fund-Ko--fi-ff5e5b.svg)](https://ko-fi.com/vegabench)
[![Discussions](https://img.shields.io/badge/Discussions-GPU%20Loans%20%26%20Help-38bdf8.svg)](https://github.com/vega-bench/ruby-gfx900/discussions)

<p>
  <a href="#live-demo-10-real-time-dual-120-mi25">Live Demo</a> ·
  <a href="#benchmarks-dual-amd-mi25--32-gib-hbm2">Benchmarks</a> ·
  <a href="#value-comparison-toks-per-100">Value</a> ·
  <a href="#independent-proof--verification">Independent Proof</a> ·
  <a href="#what-runs-on-my-vega-10-card">Card Matrix</a> ·
  <a href="#quickstart-prebuilt-docker--rocm-634">Quickstart</a> ·
  <a href="mi25-kit/">MI25 250 W Kit</a> ·
  <a href="https://vega-bench.github.io/ruby-gfx900/">Engineering Write-Up</a> ·
  <a href="#support-the-next-architecture-hardware-ladder-goal">Hardware Fund</a>
</p>

</div>

> [!NOTE]
> Built on and forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT License). All credit for the Ruby engine architecture, native-quant matvecs, fused Gated DeltaNet layers, split-K attention, and MTP framework goes to **G0ldd1**. Shared improvements (Anthropic `/v1/messages` fixes, `G9_LOOKUP_STRIP`, MTP `eh_proj` matvecs, and Muse Glimmer support) are actively contributed back upstream.

---

## At a Glance (Dual AMD Instinct MI25 · 32 GiB HBM2 · 196K Context)

| Qwen4-35B-A3B (MoE + MTP) | Muse Glimmer 1.5 30B (Dense + DFlash-2) | NemoChonk-Nano-95B (95B MXFP4 MoE) | Qwen3.8-27B (Dense + MTP) | Total GPU Cost & Memory |
| :---: | :---: | :---: | :---: | :---: |
| **179–230 tok/s** cold code (`Q4_K_XL`, **+2.1%** fused `q8_1`)<br/>**161.6 tok/s** `UD-Q5_K_XL` (**1M ctx** in `6.3 GB` RAM w/ `G9_KV=rotor4`)<br/>**453–485 tok/s** Claude Code edits (**+6.2%** `W=16` `G9_MV9_PK16=1`)<br/>**Hybrid-SSM + QSA Token-Tree** (`G9_Q4_TREE=1`, `0` diffs) · **Grammar Jump-Forward** | **104.7 tok/s** cold code · **70.1 tok/s** chat<br/>**+23% tok/pass** Token-Tree (`G9_GL_TREE=1`, **+3.6%** `G9_DFL_PEARL=1`)<br/>**Live GPU Paged CoW KV** (`G9_GL_KV_PAGED=1`, `4×` shared prefix, `0.44 ms` fork)<br/>**1× 16 GiB MI25 +31.7%** (`G9_GL_HOST_PREFETCH=1`) · **980K f16 / 3.46M `rotor4`** | **98.8–148.1 tok/s** MTP-3 + lookup (**+11.3%** `G9_NEMO_VER_GRP=1`, **+43.6%** `G9_NEMO_HBM_MTP=1`)<br/>**55.3% HBM2 experts @ 1M ctx** (`+5.08 GiB/card` via `KV_HOST`+`IK_Q8`+`PF_SLIM`)<br/>**2.16–2.18× faster** FP16 prefill (`529 tok/s` @ 75 W)<br/>*(grouped verify + compound HBM-MTP3 + grammar spec + AVX-512 `G9_CPU_TIER`)* | **41–42 tok/s** Qwen3.8-27B MTP (**324 tok/s** `pp2048`)<br/>**Nemotron-Cascade-3 30B-A3B** on 2× 16 GiB MI25 (**76.4 tok/s** plain · **148.7 tok/s** `W=8` spec, `0` diffs)<br/>**1.33×–3.08×** `IQ3_XXS`/`IQ2_S` LDS-LUT (`G9_MV_IQ_LDS=1`)<br/>**178.4 tok/s** Inkling `IQ3_S` prefill (`2.13×`) *(also 1× 16 GiB)* | **~$240–$300** for 2× MI25<br/>*(32 GiB HBM2 · 968 GB/s)*<br/>**1M ctx across all flagships** |

---

## Why This Exists

AMD dropped official ROCm support for `gfx900` (Vega 10) years ago, and `gfx900` lacks hardware `v_dot4` (`dp4a`) and matrix cores (`MFMA`). Yet surplus **AMD Instinct MI25** cards sell for **~$120–$150** with **16 GiB of 484 GB/s HBM2** each. Two of them deliver **32 GiB of HBM2 (~968 GB/s aggregate)** for under $300.

`ruby-gfx900` ports Ruby's HIP engine to `gfx900`—adding inline GCN assembly `sdot4` emulation, packed FP16 matvecs, symmetric dual-GPU P2P exchanges, pinned host-RAM KV spillover (`G9_KV_HOST=1` up to 196K+ context), dual-card GPU ViT-G/14 vision, and lossless prompt-lookup acceleration engineered for coding agents like **Claude Code**.

---

## Live Demo (1.0× Real-Time, Dual MI25)

[![455 tok/s Live Dual-MI25 Claude Code Edit Demo (1.0× Real-Time)](charts/demo-455tps.gif)](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4)

*Real-time (`1.0×`) capture against `/v1/messages` (`Qwen4-35B-A3B UD-Q4_K_XL`, 196K host-KV): 3,417-token numbered `Read` prompt (nothing cached) → 2,058-token `Write` refactor (203 lines, verified) in **4.52 s (`455.5 tok/s`)**, alongside live 100 ms dual-MI25 sysfs power (`49 W` idle, `477 W` peak combined) and temps (peak `51 °C` HBM2). Click the preview or grab the [full 1080p 30fps MP4](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4).*

---

## Benchmarks (Dual AMD MI25 · 32 GiB HBM2)

All benchmarks below were measured on **2× AMD Instinct MI25** (flashed WX 9100, 16 GiB ReBAR, 250 W unlock via [`mi25-kit/`](mi25-kit/), Ubuntu Linux, ROCm 6.3.4 container) on the latest release. *(Using a quieter **200 W cap** saves ~55 W peak per card for only `-1.6%` prefill and `0%` decode loss.)*

### 1. Qwen4-35B-A3B (`UD-Q4_K_XL`, `G9_RSPLIT=0,1`, `G9_KV_HOST=1`)

| Engine / Mode | Workload | Context | Speed (tok/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `llama.cpp` Vulkan (patched, pinned MTP) | Greedy code | 131K | **78.7** | Production `sync_fd` baseline on same cards |
| `ruby-gfx900` (`--mtp 0`, no draft) | Greedy code (`g9-gen`) | 16K | **113.1** | Pure HIP dual-MI25 row-split, no speculation |
| `ruby-gfx900` (`--mtp auto`, 12-07 `Q8_0` head) | Cold greedy code (`g9-gen` / SDK) | 196K | **204.4 / 230.1** | Client wall clock `179–230 tok/s` depending on prompt |
| `ruby-gfx900` (`--mtp auto`) | Sampled `t=1` (code / reasoning / 25K ctx) | 196K | **203.5 / 166.1 / 165.3** | Production sampling (`t=1.0, p=0.95, k=20`) |
| `ruby-gfx900` (`--mtp auto` + `G9_LOOKUP_STRIP=1`) | Claude Code `Read → Write` / plain / 28K edit | 196K | **468.1 / 471.9 / 484.8** | Official Anthropic SDK client clock: **452.9 ± 8.4 tok/s** |
| `ruby-gfx900` (`--mtp auto`, `UD-Q5_K_XL` `Q6_K` rsplit) | Cold greedy code (`g9-gen`) | 196K | **161.6** | Zero-spill rolled `Q6_K` gate/up (`0/15` diffs, `15.5 GiB`/card) |
| `ruby-gfx900` (`--mtp auto`, `G9_PEN_MTP=1`) | Penalized (`repeat`/`presence`/`frequency`) | 196K | **145.6–152.7** | **+60–67%** vs plain (`90.9–94.0 tok/s`), `0` diffs via row-split `gather_rows` |
| `ruby-gfx900` (`--slots 4`, host-KV / `q8_0`+MTP) | 4 concurrent chats (aggregate) | 4 slots | **238–239 / 220–228** | Bit-identical to solo replies (`15.6 GiB` VRAM/card); **`v0.19`** adds HIP-graphed `decode_batch` (`G9_Q4_BATCH_GRAPH=1`, `0/231,346` arg diffs) & batched multi-slot speculative `verify_batch` (`G9_Q4_BATCH_SPEC=1`, **1.86×** vs 4× solo `fwd4` @ 75 W cap, `0/16` diffs) |
| `ruby-gfx900` Prefill (`pp512` / `pp2048` / `pp8192`) | Prompt processing | 196K | **1,505 / 1,961 / 1,689** | FP16 rocBLAS GEMM + symmetric P2P (`~22 s` model load) |

* **VRAM usage @ 196K host-KV (1 slot):** `14.2–15.1 GiB` / card.

### 2. Muse Glimmer 1.5 30B Dense (`UD-Q4_K_XL`, `G9_TSPLIT=0,1` + DFlash-2)

Dense 52-layer QAT INT4 `Q4_K` with tensor-split, adaptive DFlash-2 speculation, multi-slot serving (`--slots 2..8`), long-context packed-FP16 attention, native ATEM tool & JSON schema grammars, `thinking.budget_tokens`, and dual-card GPU ViT-G/14 vision:

| Engine / Mode | Workload | Speed | Notes |
| :--- | :--- | ---: | :--- |
| `llama.cpp` Vulkan baseline (250 W) | Dense 30B decode | **25.6 tok/s** | Reference on same dual MI25s |
| `ruby-gfx900` + adaptive DFlash-2 (`g9-gen`) | Cold code / cold chat | **104.7 / 70.1 tok/s** | Greedy & seeded bit-exact (`g9-server` chat: **57–63 tok/s**) |
| `ruby-gfx900` + DFlash-2 + `G9_LOOKUP_STRIP=1` | Claude Code `Read → Write` edit | **111.8–276 tok/s** | Single-pass 15-draft verify (**4.4×+ Vulkan**) |
| `ruby-gfx900` multi-slot (`--slots 4`, `G9_GL_BATCH_SPEC=1`) | `decode_batch` / concurrent `g9-server` (`verify_batch`) | **132.8 / 125.0 tok/s** | **+27.1%** concurrent 4-slot vs plain (`98.4 → 125.0`, `0` diffs; `G9_GL_KV=rotor4` saves **3.5 GiB/card (7.0 GiB total)** at `4×196K`, `130.9 tok/s` 4-slot) |
| `ruby-gfx900` long-context (`k_gl_attn_v2`) | 60K-ctx `W=16` verify / plain decode | **42.9 / 34.7 tok/s** | 0 VGPR spills (`0/24` `--check-n` diffs at 1K & 30K) |
| `ruby-gfx900` Prefill (`pp1024` / `pp2402` / `pp354`) | Prompt processing | **560.0 / 526.6 / 451.8 tok/s** | KLD `0.000430` (`48/48` top-1 match vs decode) |
| `ruby-gfx900` Dual-card GPU ViT-G/14 Vision | Image encode (`256²` / `896²`) | **0.34 s / 1.54 s** | **Up to 339× faster than CPU** (`896²`: 1.54 vs 521 s, cos `0.99965`) |

### 3. NemoChonk-Nano-95B (`UD-Q4_K_XL`, `G9_RSPLIT=0,1` + HBM2/GTT `ExpCache` + Native MTP-3)

95.2B-parameter / 6.7B-active Mistral 5 MXFP4 MoE (`53.4 GB` GGUF) running on dual 16 GiB MI25s with zero-scratch `pk_vperm` MXFP4 kernels, dynamic LFU HBM2/GTT `ExpCache`, warm-start expert profiles (`G9_EXP_PROFILE`), `SO(4)` rotated 4-bit KV (`G9_KV=rotor4`, `3.56×` smaller than FP16), native `blk.40` MTP-3 speculation (`--mtp auto`), and stacked zero-VRAM n-gram lookup:

| Mode (Dual MI25, `G9_RSPLIT=0,1`) | Workload | Speed | Parity & Notes |
| :--- | :--- | ---: | :--- |
| Plain `decode()` (`f16` / `rotor4` KV) | Cold decode (`<2K` / `5.1K` sparse) | **40.6–41.3 / 35.0 tok/s** | `0/127` bit-exact logit diffs across verify widths `1..16` |
| Warm-start `G9_EXP_PROFILE` (64K ctx) | Plain decode (no MTP) | **58.3 tok/s** | **+81.6%** vs `32.1` cold (`100%` HBM2 hits, `0` swaps, bit-identical) |
| Native `blk.40` MTP-3 (`--mtp auto`) | Code (`<2K`) / cold 5.1K radix (`G9_NEMO_TOPK_RADIX=1`) | **97.8–99.8 / 45.1–46.7 tok/s** | **2.38–2.46×** (`d0` 100%, `d1` 100%, `d2` 96.9%); **+6.6%** at 5K via 6-pass radix top-K; `0/256` diffs |
| MTP-3 + Stacked Lookup (`G9_NEMO_STAGE_GTT=1`) | Code / edit (`g9-nemo-spec-test`) | **146.4–148.1 tok/s** | **3.61×** (`0/256` diffs, `12,492` PCIe reads/card saved via cold GTT verify staging); live `g9-server` `--chat-resume` restores `1,505` tok in **`5.6 ms`** (**44×** faster divergent prefill) |
| Prefill (`pp512` / `pp2048` / `pp3418`) | Prompt processing (v0.17 @ 250 W / **v0.19 @ 75 W**) | **284–353 → 510–529 tok/s** | **`v0.19` zero-sync FP16 prefill pipeline** (`ub=512`, device MoE grouping + GTT staging, lock-free GPU cross-card exchange, 192-block V-tiled GDP, `v_pk_fma_f16` FA2 MQA): **2.16–2.18×** paired A/B (`234→510` `pp512`, `245→529` `pp2048` @ 75 W cap; KLD `0.0062`, `0/16` verify diffs) |

### 4. Qwen3.8-27B Dense (`UD-Q6_K`, `G9_TSPLIT=0,1`)

| Workload (`G9_TSPLIT=0,1`, dual MI25) | Speed | Notes |
| :--- | ---: | :--- |
| **MTP decode (`--mtp auto`, packed FP16 + `G9_27B_GRAPH=1`)** | **41.0–42.0 tok/s** (+**4.5–6.5%**) | Auto-on with MTP (`--check-n` `0/16` diffs); **`v0.19`** defaults `G9_27B_GRAPH=1` with power-of-2 `nch` buckets (**+4.5%** `dec1`, **+6.5%** `fwd4`, `0/291,577` `dgraph_check` diffs @ 75 W cap) |
| **Prefill (`pp2048` / `pp512`)** | **323.8 / 300.6 tok/s** (+**4.4%**) | Grouped FP16 GEMM + default-on `G9_PF_FA2=1` & `G9_GEMM_SKINNY=1` (`kl=0.000126`, `same_top=1`) |
| **Long-context prefill (`pp1024 @ 4K–7K`)** | **305.3 tok/s** (+**4.1%**) | Default-on FlashAttention-2 (`G9_PF_FA2=1`, `g9_lsync()` LDS barriers) |

<details>
<summary><b>View Real-World Workload Profile &amp; ~$600 Dual-MI25 Reference Build Card</b></summary>
<br/>

![Workload Profile](charts/workloads.png)

</details>

---

## Value Comparison: `tok/s` per `$100`

Two used MI25s are not the fastest way to run **Qwen4-35B-A3B**. They are a cheap one. This chart divides each card's fastest published single-stream code decode by a rough Dec 2026 used or street price:

![Local LLM Value: Tokens / Second per $100](charts/tok_per_dollar.png)

* **Raw speed goes to NVIDIA.** On one RTX 3090, [seppia](https://github.com/sfumato-ai/seppia#benchmarks) publishes 790 tok/s on HumanEval code, about 3.7× our 214. A 4090 does 1,108. If you already own one of those cards, use it.
* **Per dollar, the MI25s come out ahead** because they cost ~$300 for the pair. That is the only claim here.
* **Every number is self-reported by its project, and the workloads differ** (HumanEval vs our single 1,200-token greedy prompt). Prices are our estimates, not quotes. Links for every row are in [`charts/SOURCES.md`](charts/SOURCES.md).
* **Whole system:** our full ~$600 Dell Precision 5820 build works out to 35.7 tok/s per $100. The Mac and Strix Halo rows are whole-system prices. The GPU rows are not.
* We dropped the RTX 5090, 7900 XTX, A6000 and M3 Ultra because we found no published single-card figure for them. Send us one with a link and we'll add it.

---

## Independent Proof & Verification

Extraordinary speed claims on 2017 GPUs deserve **zero-trust third-party proof**. Every measurement below was captured live against `g9-server` (196K host-KV, dual MI25s) using **official and community-trusted tools** timing strictly on the **client wall clock**—never trusting server-reported `tok/s`. All raw JSONs, verbatim logs, and reproducible scripts are committed in [`bench/verification/`](bench/verification/) and [`docs/verification.md`](docs/verification.md).

![Independent Third-Party Verification](charts/verification.png)

### Side-by-Side: Claim vs. Independent Client-Side Measurement

| Metric | Verification Tool | Independent Measurement (Client Wall-Clock) | Quality / Validity Check | Raw Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code `Read→Write`** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **452.9 ± 8.4 tok/s** (`460.0` peak, `1,475.1 tok/s` prefill) | `3/3 Python AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** to unnumbered edit | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Plain File Edit** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **465.9 ± 10.1 tok/s** (`472.7` peak, `1,722.5 tok/s` prefill) | `3/3 Python AST+edits PASS`, SHA `2b6c1891a47bfff8` | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Greedy Code** | Official `openai==3.71.0` SDK (`/v1/chat/completions`) | **230.1 ± 16.2 tok/s** (`211.7`–`242.1`, 512 out, `temp=0`) | Verified end-to-end streaming over OpenAI SDK | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Sampled Code** | Official `openai==3.71.0` SDK (`t=1.0, p=0.95, k=20`) | **189.4 ± 8.5 tok/s** (`196.7` peak, 512 out) | Production sampling parameters | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Community Prose Bench** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` (`--no-cache`, 3 runs) | **177.1 ± 2.6 tok/s** (`tg128`) · **1,844.6 tok/s** (`pp2048` honest `e2e_ttft`) | Built-in **Coherence test PASSED** (Sherlock Holmes unseen prose) | [`llama-benchy-depth0.json`](bench/verification/llama-benchy-depth0.json) |
| **Deep Context @ 17K–20K** | `openai==3.71.0` SDK + `llama-benchy 0.4.0` (`depth=16384`) | **178.0 ± 2.9 tok/s** (19.9K prompt) · **158.3 ± 6.9 tok/s** (`llama-benchy d=16K`) | `G9_KV_HOST=1` host-RAM KV, HBM2 max `70.0 °C` | [`llama-benchy-d16384.json`](bench/verification/llama-benchy-d16384.json) |
| **Speculative Parity & API Gates** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp`), `g9-api-test`, `dgraph_check` | Qwen4: **0/3,774** diffs · KLD **0.0265** decode / **0.0181** prefill<br/>Glimmer: **0/24** diffs · KLD **0.00043** · **0/219,240** graph diffs | `g9-api-test` **107/107**, `test_glimmer_chat` **230/230**, `test_dflash2` **142/142**, **0** GPU faults | [`w12-gates.txt`](bench/verification/w12-gates.txt) · [`w13-glimmer.txt`](bench/verification/w13-glimmer.txt) |
| **Real `gfx900` Hardware & ReBAR** | `rocminfo`, `lspci -nn`, Linux `sysfs`, `sensors` | `2× gfx900` (`64 CUs`, `16 GiB`), `17,163,091,968 B` visible ×2, `AVFS flips=4` | Peak live SDK temps: HBM2 `70 °C` / Junction `68 °C` / Edge `61 °C` | [`hardware_proof.txt`](bench/verification/hardware_proof.txt) |

<sub>See [`docs/verification.md`](docs/verification.md) for full per-run sensor data and why `llama-benchy` `e2e_ttft` is reported instead of `ttfr`.</sub>

<details>
<summary><b>1. Verbatim Output — <code>llama-benchy 0.4.0</code> (Community OpenAI Benchmark, <code>--no-cache</code>)</b></summary>

```text
llama-benchy (0.4.0) | Date: 2026-12-16 | Model: qwen4-35b-a3b-q4 | --no-cache --latency-mode generation
Running coherence test...
Coherence test PASSED.

Context Depth |   pp  |  tg  | Runs | Decode tg (tok/s)    | Honest e2e_ttft | Eff. Prefill ((depth+pp)/e2e_ttft)
--------------|-------|------|------|----------------------|-----------------|-----------------------------------
            0 |   512 |  128 |    3 | 177.11 ±  2.59 tok/s |       344.9 ms  | 1,484.3 tok/s
            0 |   512 |  256 |    3 | 163.75 ± 12.70 tok/s |       349.7 ms  | 1,464.2 tok/s
            0 |  2048 |  128 |    3 | 179.91 ± 13.69 tok/s |     1,110.3 ms  | 1,844.6 tok/s
            0 |  2048 |  256 |    3 | 160.17 ±  4.21 tok/s |     1,104.0 ms  | 1,855.1 tok/s
            0 |  4096 |  128 |    3 | 160.81 ± 18.70 tok/s |     2,458.5 ms  | 1,666.1 tok/s
            0 |  4096 |  256 |    3 | 139.59 ± 12.33 tok/s |     3,347.9 ms  | 1,223.5 tok/s
        4,096 |   512 |  256 |    2 | 160.72 ±  2.54 tok/s |     2,783.3 ms  | 1,655.6 tok/s (4.6K ctx)
       16,384 |   512 |  256 |    2 | 158.31 ±  6.93 tok/s |    10,778.8 ms  | 1,567.5 tok/s (16.9K ctx)
```
Full raw JSONs & logs: [`llama-benchy-depth0.json`](bench/verification/llama-benchy-depth0.json) · [`llama-benchy-d4096.json`](bench/verification/llama-benchy-d4096.json) · [`llama-benchy-d16384.json`](bench/verification/llama-benchy-d16384.json)

</details>

<details>
<summary><b>2. Verbatim Output — Official <code>openai==3.71.0</code> &amp; <code>anthropic==2.21.0</code> SDK Verifier</b></summary>

```text
Official SDK Independent Client-Side Verifier | openai==3.71.0 | anthropic==2.21.0
Target: http://127.0.0.1:10006 | Model: qwen4-35b-a3b-q4 | Runs: 3

Workload                   SDK / Route                 Prompt    Out  TTFT(ms)   Prefill     Decode (tok/s)
------------------------------------------------------------------------------------------------------------
cold_code_greedy           openai /v1/chat/completions      75    512     158.5   477.7/s  230.06 ± 16.17 tok/s
cold_code_sampled          openai /v1/chat/completions      75    512     146.0   513.7/s  189.38 ± 8.50  tok/s
reasoning_sampled          openai /v1/chat/completions      88    512     160.0   550.3/s  155.21 ± 22.65 tok/s
claude_code_read_write     anthropic /v1/messages        3172   1600    2150.6  1475.1/s  452.85 ± 8.42  tok/s  [AST+edits PASS]
plain_file_edit            anthropic /v1/messages        1923   1600    1116.6  1722.5/s  465.85 ± 10.07 tok/s  [AST+edits PASS]
deep_ctx_16k_decode        openai /v1/chat/completions   19853    384   13969.4  1421.2/s  178.00 ± 2.86  tok/s
```
Per-run raw JSON with SHAs, AST checks, and live `sensors` power/thermals: [`sdk_verify.json`](bench/verification/sdk_verify.json)

</details>

<details>
<summary><b>3. Verbatim Hardware Proof — <code>rocminfo</code>, <code>lspci</code>, 16 GiB ReBAR &amp; <code>vega10_avfs_keep</code></b></summary>

```text
=== PCI DEVICES (AMD Vega 10 / gfx900) ===
0000:19:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Vega 10 XT [Radeon PRO WX 9100] [1002:6861]
0000:67:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Vega 10 XT [Radeon PRO WX 9100] [1002:6861]

=== 16 GiB ReBAR CHECK (mem_info_vis_vram_total / mem_info_vram_total) ===
0000:19:00.0: visible_vram=17163091968 bytes / total_vram=17163091968 bytes
0000:67:00.0: visible_vram=17163091968 bytes / total_vram=17163091968 bytes

=== AVFS KEEP KERNEL MODULE ===
vega10_avfs_keep flips=4

=== ROCm AGENT INFO (rocminfo) ===
Agent 2: Name: gfx900 | Marketing Name: Radeon Pro WX 9100 | Compute Unit: 64 | Pool 1: 16760832 KB | amdgcn-amd-amdhsa--gfx900:xnack-
Agent 3: Name: gfx900 | Marketing Name: Radeon Pro WX 9100 | Compute Unit: 64 | Pool 1: 16760832 KB | amdgcn-amd-amdhsa--gfx900:xnack-
```
Full capture: [`hardware_proof.txt`](bench/verification/hardware_proof.txt)

</details>

<details>
<summary><b>4. Latest Correctness Gates — <code>--check-n</code>, <code>g9-kld</code>, <code>dgraph_check</code> &amp; API Suites</b></summary>

* **Qwen4 & Core Gates ([`w12-gates.txt`](bench/verification/w12-gates.txt)):** `3,324` kernels across 53 objects (`0` duplicates), `g9-loader-test` **69/69**, `g9-mvtest` **21/21**, `g9-dqtest` **491/491**, Qwen4 `check-n` **0/3,774** diffs (`KV_HOST=1` and `0`), KLD **0.0265** decode / **0.0181** prefill vs `llama.cpp`, `g9-api-test` **107/107**.
* **Muse Glimmer 1.5 Gates ([`w13-glimmer.txt`](bench/verification/w13-glimmer.txt)):** `--check-n` **0/24** diffs (1K & 30K ctx), `dgraph_check` **0/219,240** multi-slot & **0/41,314** plain+DFlash-2 differing args, `test_glimmer_slots.py` **0/23** diffs (`--slots 4` vs `1`), `test_glimmer_ckpt.py --mode spec` **0/75** diffs, `test_glimmer_chat` **230/230**, `test_glimmer_api` **79/79**, `test_dflash2` **142/142**.
* **Kernel Log:** **0** GPU page faults, ring timeouts, resets, AER, or IOMMU errors across all gates and benchmarks.

</details>

**Verify it on your own machine in one command:**

```bash
BASE_URL=http://127.0.0.1:8080 MODEL=qwen4-35b-a3b-q4 ./bench/verify/run_verification.sh
```

Read the full methodology, thermal/power breakdown, and `llama-benchy` `e2e_ttft` analysis in [**`docs/verification.md`**](docs/verification.md).

---

## Architecture & Key Additions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/architecture-light.svg">
  <img alt="ruby-gfx900 architecture: load, dual-MI25 gfx900 kernels, OpenAI & Anthropic serving" src="docs/architecture-light.svg" width="100%">
</picture>

### Key Additions Over Upstream `ruby-gfx906`

1. **`gfx900` (Vega 10) Compute Backend:**
   * Inline GCN assembly `sdot4` emulation (`--fp-contract=off` exactness), **packed 16-bit (`v_pk_mad_u16`/`v_sad_u16`) `mv_row.inc`, `mv_fast.inc`, and 0-spill Qwen4 `k_ffn` kernels** (**1.94×–3.38×** vs generic on `Q5_K`/`Q6_K`/`Q8_0`), **L2-bypass nontemporal streaming weight loads (`g9_nt_load`)** across `mv_gfx900`, `mv_row`, `mv_fast`, `gl_w4`, `qwen4`, and `nemochonk`, and **small-`N` split-K (`PARTS=2/4/8`)** keeping all 64 CUs fed (`309 GB/s` on `5120×1024` `Q8_0` @ 75 W)
   * Multi-column `Q8_0`/`BF16`/`Q6_K` matvecs including opt-in **double-rate packed-FP16 `G9_MV9_PK16=1`** (**+34–43%** `Q8_0` wide / **+6.2%** Qwen4 `W=16`, 0 spills), **native LDS-LUT packed-FP16 `IQ3_XXS`/`IQ2_S` (`G9_MV_IQ_LDS=1`, 1.33×–3.08× at `nt>=4`)**, double-buffered packed FP16 (`v_pk_fma_f16`) kernels, **fused `gate+up+SwiGLU → w4y`** (`k_gl_w4_f16_glu`, **+18.6%** short prefill / **+2.0%** decode, 0 diffs) + opt-in **`G9_GL_W4_FAST16=1`** (**+9.0%** `W=16`), **fused `q8_1` emission** across Qwen4/Glimmer/NemoChonk (cutting 100–235 launches & HBM2 R/W round-trips/token), **default-on packed FP16 `G9_GEMM_SKINNY=1`** + opt-in `G9_GEMM_FUSED`, grouped FP16 rocBLAS prefill GEMMs, **default-on FlashAttention-2 (`G9_PF_FA2=1`)**, and per-card HIP decode/batch/draft graphs (`G9_27B_GRAPH=1`, `G9_Q4_BATCH_GRAPH=1`; [`docs/dev/decode-graphs.md`](docs/dev/decode-graphs.md))
2. **Multi-GPU (2×–8× MI25), Long-Context & Elastic Memory Scaling:**
   * **HIP-graph-safe `CommN` collective engine (2–8 GPUs):** 18 zero-spill `gfx900` butterfly (`N=2,4,8`) & canonical-gather (`N=3,5,6,7`) all-reduce + pipeline send/recv kernels (`src/core/comm_n.{h,hip}`), powering **4×/8× NemoChonk** (`100%` HBM2 zero-GTT up to 1M ctx), **4× Muse Glimmer 1.5** (`19/19/20/20` block-aligned FFN + KV-head replication), **3×–8× `G9_SPLIT` pipelines** (auto-balanced across even or mixed-VRAM cards), **4× Qwen3.8-27B `G9_TSPLIT`**, and **multi-card replica groups** (`--cards '0,1;2,3'`)
   * Dual-GPU row-split (`G9_RSPLIT`) and tensor-split (`G9_TSPLIT`) with symmetric P2P all-reduce (`G9_RS_P2P=2`), multi-slot serving (`--slots 2..8`), and pinned host-RAM KV cache (`G9_KV_HOST=1`) scaling to 196K+ context on 2×16 GiB cards
   * **RotorQuant `SO(4)` 4-bit & `Q8_0` KV cache kernels** (`G9_KV=q8_0|rotor4`, `G9_GL_KV=q8_0|rotor4`): 52 zero-spill `gfx900` kernels with FP16 attention-sink + recent-window retention (**3.56× smaller KV**, **2.09–2.14× faster** 128K decode attention at `807–860 GB/s` f16-eq; supported on **NemoChonk**, **Muse Glimmer 1.5**, and **Qwen3.8-27B** 1-card & `G9_TSPLIT`)
   * **Multi-peer Async & Elastic HBM2/GTT `ExpCache` + Markov Lookahead + AVX-512/AVX2 CPU miss tier** (`G9_EXP_ASYNC=1`, `G9_EXP_LOOKAHEAD=1`, `G9_EXP_ELASTIC=1`, `G9_EXP_PROFILE`, `G9_CPU_TIER`, 2–8 symmetric cards): two-phase non-blocking DMA swap stream overlapping PCIe H2D/D2H with decode/verify (**4.86×** lower swap stall), **default-on online Markov cross-layer lookahead on NemoChonk (+14.5% cold decode, 0 VRAM, 100% HIP-graphed)**, runtime-dispatched **AVX-512F/BW/VL + AVX2/FMA** OpenMP concurrent CPU-DDR4 cold-expert tier (`G9_CPU_TIER=1`), graph-safe dynamic HBM2↔GTT expert sizing (bit-identical `G9_LOGIT_HASH`), and checksummed per-layer hot-expert warm starts (**+81.6%** cold-to-warm NemoChonk decode)
   * Multi-card `g9-info MODEL.gguf --fit gpu` sizing for every 1–8 card split mode before launch ([`docs/multi-gpu.md`](docs/multi-gpu.md))
3. **NemoChonk-Nano-95B & Muse Glimmer 1.5:**
   * Full 95.2B MXFP4 MoE engine (`arch "nemochonk"`) with zero-scratch `pk_vperm` kernels, **2.16–2.18× zero-sync FP16 prefill pipeline** (`ub=512`, on-device MoE grouping + cold GTT staging, lock-free GPU cross-card exchanges, 192-block V-tiled GDP, `v_pk_fma_f16` FA2 MQA), two-phase async DMA `ExpCache` swaps (`G9_EXP_ASYNC=1`), 6-pass radix Sparse-MQA top-K (`G9_NEMO_TOPK_RADIX=1`), graph-safe device cold-GTT verify staging (`k_nemo_stage_cold`), P2P-auto `CommN`, HIP-graphed `verify_n` + exact GDP state rollback, native `blk.40` MTP-3 auto-pickup (**148.1 tok/s** MTP+lookup), prompt checkpoints & `--chat-resume` (`5.6 ms` restore), Mistral v15 chat/thinking/grammars, and `rotor4` KV
   * Full dense 30B Muse Glimmer 1.5 engine with **default-on 16-node Token-Tree speculative verification + hybrid DFlash/lookup branching (`G9_GL_TREE=1`, `G9_GL_HYBRID_TREE=1`, +23% tokens/pass, `6.20×` plain w/ `FAST16=1`, 0 diffs)**, dual-card fused-GLU DFlash-2 (**-35.7%** draft latency), adaptive DFlash-2 verify widths (`G9_GL_DFL_ADAPT=1`), compact 8-row DFlash-2 `lm_head` (`G9_DFL_COMPACT_HEAD=1`), multi-slot speculative `verify_batch` (`G9_GL_BATCH_SPEC=1`, **+27.1%** 4-slot throughput), spill-free long-context attention (`k_gl_attn_v2` with `TB=3` 3-column dispatch & `ODD` `k_gl_w4_f16`), shared-LDS `k_gl_comb`, automatic shared-prefix fork checkpoints (`G9_GL_CKPT_FORK=1`), mixed-precision global `rotor4`/`f16-q8_0` KV + FP16 SWA rings, native ATEM tool/JSON grammars, `thinking.budget_tokens`, and dual-card window-split GPU ViT-G/14 vision (`G9_VISION_GPU=1`, `G9_VISION_DUAL=1`)
   * **Qwen4-35B-A3B multi-slot serving & split responsiveness:** HIP-graphed `decode_batch` (`G9_Q4_BATCH_GRAPH=1`, `0/231,346` `dgraph_check` diffs), multi-slot batched speculative `verify_batch` (`G9_Q4_BATCH_SPEC=1`, **1.86×** vs 4× solo `fwd4`), BF16-packed router (`G9_R5_ROUTER=1`, `G9_R5_BF16=1`), DPP/`g9_lsync()` `k_rsg_head`, and coordinated multi-card `pf_yield` (mid-chunk decode interleaving + hang-free prefill cancellation across `G9_RSPLIT`/`G9_TSPLIT`)
4. **Coding-Agent Acceleration, OpenAI Responses API & Claude Code `/v1/messages`:**
   * `G9_LOOKUP_STRIP=1` + **stacked zero-VRAM `NgramModPool` / `NgramMapK4v`** (`G9_NGRAM_STACK=1`) + **whole-repo zero-VRAM `RepoNgramIndex` (`G9_REPO_INDEX=<dir>`, `~255–405 ns/lookup`)** across Qwen4, Qwen3.8-27B, Muse Glimmer, and NemoChonk, plus **`G9_PEN_MTP=1`** keeping MTP active under repeat/presence/frequency penalties (**+60–67%**, `0` diffs)
   * **OpenAI Responses API** (`POST /v1/responses` + `/v1/responses/input_tokens`) for Codex CLI & OpenAI Agents SDK, **external Jinja templates** (`--chat-template-file` / `--chat-template-kwargs`), and drop-in `/v1/messages` support (`seed`, `defer_loading` / `ToolSearch` prefix preservation, `tool_reference`, `output_config.effort`, `thinking.budget_tokens`, `system`/`developer` roles, and lock-free `GET /slots` telemetry)
5. **Fast Multi-Core Builds, Auto-Tuner & Hardware Tooling:**
   * 51-unit `src/kernels/mv/*.hip` + **13-unit `src/kernels/gemm*.hip` parallel split** (drops cold `gemm` compilation from `295 s` single-core to **`68 s`** on 8 cores, **4.34×** faster), ABBA thermal-guarded auto-tuner ([`tune/autotune.py`](tune/autotune.py)), prebuilt GHCR Docker images + Linux `x86_64` tarballs, and [`mi25-kit/`](mi25-kit/) (`vega10_avfs_keep` DKMS module, 16 GiB ReBAR guide, thermal watchdog, and power-cap sweep scripts)

---

## What Runs on My Vega 10 Card?

You do **not** need a dual-MI25 250 W unlock rig to use `ruby-gfx900`. Any Linux machine with the stock `amdgpu` kernel driver and a `gfx900` GPU can pull the prebuilt container and start serving:

| Hardware (`gfx900`) | Recommended Models & Quants | Key Flags |
| :--- | :--- | :--- |
| **1× 8 GiB** *(RX Vega 56 / 64)* | `Qwen3.5 4B` / `9B`, small `IQ2`/`Q4` quants, `Qwen3-Embedding` / `Reranker` | Single card (`KV=q8_0`); run `g9-info MODEL.gguf --fit gpu` to check exact max context |
| **1× 16 GiB** *(MI25 stock 170 W, WX 9100, Vega FE)* | `Qwen3.8-27B` (`UD-IQ3_XXS`, `~38K` ctx w/ `KV=q8_0`), `Qwen3.5 9B` (multi-slot) | Single card, no 250 W unlock or ReBAR required (`KV=q8_0`, `G9_CKPT_VRAM=0` if tight). `Flint 40B` (`25.05 GB`) and `Clef-2` (`Q4_K_M`, `20.89 GB` on the GPU) do **not** fit in 16 GiB as they are, and both run on one card only |
| **2× 16 GiB** *(2× MI25 / WX 9100, 32 GiB HBM2)* | `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 196K ctx) · `Muse Glimmer 1.5 30B` (`UD-Q4_K_XL` + DFlash-2, 196K+ ctx) · `NemoChonk-Nano-95B` (`UD-Q4_K_XL` + MTP-3 + `rotor4` KV) · `Qwen3.8-27B` (`UD-Q6_K`) · `Inkling 2 Mini` | `G9_RSPLIT=0,1 G9_KV_HOST=1` (Qwen4), `G9_RSPLIT=0,1 G9_KV=rotor4` (NemoChonk), or `G9_TSPLIT=0,1` (Glimmer/27B); check with `g9-info MODEL.gguf --fit gpu`; on OCuLink/x4 add `G9_RS_P2P=0` |
| **3× 16 GiB** *(or mixed 16+8 GiB, 48 GiB HBM2)* | `Qwen3.8-27B` (`UD-Q6_K`, **452K ctx** w/ MTP) · `Qwen4-35B-A3B` (`UD-Q4_K_XL`/`Q5_K_XL`) | `G9_SPLIT=0,1,2` (auto-balanced layer cuts across even or mixed-VRAM cards; `G9_SPLIT=0,1,2:c1,c2` to override) |
| **4× / 8× 16 GiB** *(64 / 128 GiB HBM2 · 1.94 / 3.87 TB/s)* | **NemoChonk-Nano-95B (`512/512` 100% HBM2, `0 GiB` GTT, up to 1M ctx)** · `Muse Glimmer 1.5` (**1M ctx**, `7.4 GB`/card `rotor4`) · `Qwen3.8-27B` (**832K ctx**) · 2× parallel dual-card replicas | `G9_RSPLIT=0,1,2,3` (NemoChonk), `G9_TSPLIT=0,1,2,3` (Glimmer/27B), or `--cards '0,1;2,3'` (2× aggregate Qwen4 / Glimmer replicas) — see [`docs/multi-gpu.md`](docs/multi-gpu.md) |

## Hardware Tested

| GPU (`gfx900` / Vega 10) | VRAM / Bandwidth | Status | Notes |
| :--- | :--- | :--- | :--- |
| **2× AMD Instinct MI25** *(flashed WX 9100)* | 32 GiB HBM2 (968 GB/s) | **Verified (Primary)** | 250 W / 200 W unlock + `vega10_avfs_keep` + 16 GiB ReBAR ([`mi25-kit/`](mi25-kit/)); also verified at 95 W cap ([Discussion #2](https://github.com/vega-bench/ruby-gfx900/discussions/2)) |
| **AMD Radeon Pro WX 9100** | 16 GiB HBM2 (484 GB/s) | **Verified** | Same Vega 10 XT silicon (`1002:6861`); verified in dual-card OCuLink and single-card setups |
| **AMD Radeon Vega Frontier Edition** | 16 GiB HBM2 (484 GB/s) | **Expected compatible** | Same `gfx900` ISA (64 CUs) — [submit a Hardware Report](https://github.com/vega-bench/ruby-gfx900/discussions/new?category=show-and-tell) |
| **AMD Radeon RX Vega 56 / 64** | 8 GiB HBM2 (410–484 GB/s) | **Expected compatible** | Same `gfx900` ISA — [submit a Hardware Report](https://github.com/vega-bench/ruby-gfx900/discussions/new?category=show-and-tell) |

See all community rigs in the [**Community Vega 10 Hardware Matrix**](https://github.com/vega-bench/ruby-gfx900/discussions/15).

---

## Quickstart (Prebuilt Docker · ROCm 6.3.4)

> [!WARNING]
> **MI25 Thermal & Power Notice:** Stock WX 9100 VBIOS caps power at 170 W, and writing a custom `pp_table` normally disables Vega 10 AVFS (~140 mV penalty). MI25 cards also use **passive datacenter heatsinks**—do not exceed 75–90 W without dedicated ducted airflow. See [`mi25-kit/`](mi25-kit/) for the 56-line `vega10_avfs_keep` kernel module, 250 W unlock script, 16 GiB ReBAR fix, and fan/thermal guardrails.

### 1. Run the Prebuilt GHCR Image (Recommended — No Compile Needed)

The host only needs Linux with the `amdgpu` kernel driver (no host ROCm install required):

```bash
docker pull ghcr.io/vega-bench/ruby-gfx900:latest
```

**Dual 16 GiB MI25 / WX 9100 — Qwen4-35B-A3B (196K host-KV, Claude Code ready):**

```bash
docker run --rm -it --ipc=host --ulimit memlock=-1 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro \
  -e G9_RSPLIT=0,1 -e G9_KV_HOST=1 -e CTX=196608 -e MTP=auto \
  -e MODEL=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -e ARGS="--mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" \
  ghcr.io/vega-bench/ruby-gfx900:latest
```

**Dual 16 GiB MI25 / WX 9100 — Muse Glimmer 1.5 30B (`G9_TSPLIT=0,1` + DFlash-2):**

```bash
docker run --rm -it --ipc=host --ulimit memlock=-1 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro \
  -e G9_TSPLIT=0,1 -e CTX=196608 \
  -e MODEL=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  -e ARGS="--dflash-file /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" \
  ghcr.io/vega-bench/ruby-gfx900:latest
```

**Dual 16 GiB MI25 / WX 9100 — NemoChonk-Nano-95B (`G9_RSPLIT=0,1` + MTP-3 + `rotor4` KV + Warm-Start Profile):**

```bash
docker run --rm -it --ipc=host --ulimit memlock=-1 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro -v /path/to/cache:/cache \
  -e G9_RSPLIT=0,1 -e G9_KV=rotor4 -e G9_EXP_PROFILE=/cache/nemo-95b.prof \
  -e CTX=65536 -e MTP=auto \
  -e MODEL=NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -e ARGS="--mtp-file /models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
  ghcr.io/vega-bench/ruby-gfx900:latest
```

**4× 16 GiB MI25 (64 GiB HBM2) — NemoChonk-Nano-95B (100% HBM2, `0 GiB` GTT) or 2× Parallel Qwen4 Replicas:**

```bash
# 4-card NemoChonk: all 512/512 experts fit in HBM2 (zero GTT overflow)
G9_RSPLIT=0,1,2,3 G9_KV=rotor4 g9-server NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp-file mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --ctx 196608

# Or 2× dual-card Qwen4 replicas behind one endpoint (2× throughput):
g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --cards '0,1;2,3' --ctx 196608
```

**Single 16 GiB card (MI25 / WX 9100 / Vega FE — Qwen3.8-27B):**

```bash
docker run --rm -it --ipc=host --ulimit memlock=-1 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 \
  -v /path/to/models:/models:ro \
  -e KV=q8_0 -e CTX=32768 -e MTP=auto \
  -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf \
  ghcr.io/vega-bench/ruby-gfx900:latest
```

Prebuilt Linux `x86_64` ROCm 6.3.4 binary tarballs (`g9-server`, `g9-gen`, `g9-info`, `g9-kld`, `tune/`) are also attached to every [GitHub Release](https://github.com/vega-bench/ruby-gfx900/releases/latest).

### 2. Point Claude Code at It

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=local \
claude --model qwen4-35b-a3b
```

<details>
<summary><b>3. Optional: Build From Source (Parallel Multi-Core <code>mv</code> + <code>gemm</code> Split · ROCm 6.3.4 Container)</b></summary>

With the 51-unit `src/kernels/mv/*.hip` and 13-unit `src/kernels/gemm*.hip` parallel splits (`gemm` cold compile dropped from `295 s` single-core to **`68 s`** on 8 cores), a cold `g9core` compile scales cleanly across all CPU cores (`ninja -j`, `ccache` incremental rebuilds in seconds):

```bash
docker build -t ruby-gfx900 .
```

Or compile in a mounted checkout for native CPU tuning (`-march=native`):

```bash
docker build -t ruby-gfx900-build -f mi25-kit/Dockerfile.build mi25-kit

docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" -w /work \
  ruby-gfx900-build \
  bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
             -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
             -DGPU_TARGETS=gfx900 \
           && cmake --build build -j --target g9-server g9-gen g9-kld g9-api-test \
           && ./build/bin/g9-api-test'
```

*Or launch a local checkout via Docker using [`mi25-kit/run-ruby-docker.sh`](mi25-kit/run-ruby-docker.sh).*

</details>

---

## Documentation

| Guide | What's Inside |
| :--- | :--- |
| [**Technical Write-Up**](https://vega-bench.github.io/ruby-gfx900/) ([Markdown](docs/writeup.md)) | Full engineering story: Dell 5820 ReBAR unlock, the 140 mV AVFS trap, and optimization history |
| [**Independent Verification Report**](https://vega-bench.github.io/ruby-gfx900/verification.html) ([Markdown](docs/verification.md)) | Full `llama-benchy`, official `openai` & `anthropic` SDK results, raw logs, and reproduction guide |
| [**MI25 250 W Unlock Kit**](mi25-kit/README.md) | `vega10_avfs_keep` DKMS module, `mi25-pptable-250w.sh`, 16 GiB ReBAR, thermal watchdog, and Docker script |
| [**Multi-GPU Guide (2×–8× MI25)**](docs/multi-gpu.md) · [**Environment Reference**](docs/env.md) | 2/3/4/6/8-card recipes (`G9_RSPLIT`, `G9_TSPLIT`, `G9_SPLIT`, `--cards '0,1;2,3'`), hardware notes, and all `G9_*` env vars |
| [**Architecture**](docs/architecture.md) · [**Server API**](docs/api.md) | Engine layout + OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and Ollama endpoints |
| [**MTP Head**](docs/mtp-head.md) · [**Long Context (QSA + Host KV)**](docs/qwen4-long-context.md) | Separate 12-07 MTP head setup + how `G9_KV_HOST=1` scales to 196K–250K context |
| [**Troubleshooting**](docs/troubleshooting.md) · [**FAQ**](docs/faq.md) | Common ROCm/Docker fixes, OCuLink/PCIe diagnostics, quant selection, and multi-GPU notes |

---

## Support the Next Architecture (Hardware Ladder Goal)

Everything in this repository and the companion MI25 unlock kit is **100% free and open-source (MIT / GPL-2.0)**—no paywalls, no "pro" tier.

If this saved you from buying a $2,000+ GPU—or if you want these exact kernels and Claude Code lookup optimizations ported to the next line of AMD cards—we're running a transparent **Hardware Fund** to buy the next target cards:

| Milestone | Target GPU | Why It Matters | Goal |
| :--- | :--- | :--- | ---: |
| **1** | **AMD Instinct MI100 (`gfx908`, 32 GiB HBM2)** | Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores (~$800–$950 used) | **$900** |
| **2** | **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)** | Brings Ruby's MoE + MTP/DFlash-2 + `G9_LOOKUP_STRIP` fast paths to consumer RDNA3 | **$1,800** *(+$900)* |
| **3** | **AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e)** | Single-card 64 GiB / dual-card 128 GiB CDNA2 for 100B+ models | **$4,500** *(+$2,700)* |

* **Donate toward the Hardware Ladder:** [Ko-fi Hardware Goal (`ko-fi.com/vegabench`)](https://ko-fi.com/vegabench)
* **Skip the line with a 30-day GPU loan:** Have a spare MI100, MI210, RX 7900 XTX, or W7900 sitting in a drawer? Reply in [**Discussion #16**](https://github.com/vega-bench/ruby-gfx900/discussions/16)—we'll cover return shipping, put your name in the README, and move that architecture straight to the front of the queue.
* **Need custom GPU kernel / local inference consulting?** Reach out via [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).

---

## License & Credits

* Engine: **MIT License** — Copyright (c) 2026 G0ldd1, with `gfx900` port and additions by **vega-bench**.
* `vega10_avfs_keep` kernel module (in `mi25-kit/`): **GPL-2.0**, originally authored in [`superslor/slor-gfx900`](https://github.com/superslor/slor-gfx900).
