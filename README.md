<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/banner-light.svg">
  <img alt="ruby-gfx900: Fast HIP LLM Inference for AMD Vega 10 (MI25 · WX 9100 · Vega FE · Vega 56/64)" src="assets/brand/banner-light.svg" width="100%">
</picture>

<br/>

[![Release: v0.13-wave13](https://img.shields.io/badge/release-v0.13--wave13-10b981.svg)](https://github.com/vega-bench/ruby-gfx900/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GPU: gfx900](https://img.shields.io/badge/GPU-MI25%20%2F%20WX%209100%20%2F%20Vega%2010-e11d48.svg)](#hardware-tested)
[![ROCm 6.3.4](https://img.shields.io/badge/ROCm-6.3.4%20GHCR%20Docker-6366f1.svg)](#quickstart-prebuilt-docker--rocm-634)
[![Verified: llama-benchy + Official SDKs](https://img.shields.io/badge/Verified-llama--benchy%20%2B%20Official%20SDKs-10b981.svg)](#independent-proof--verification)
[![Hardware Fund](https://img.shields.io/badge/Next%20GPU%20Fund-Ko--fi-ff5e5b.svg)](https://ko-fi.com/vegabench)
[![Discussions](https://img.shields.io/badge/Discussions-GPU%20Loans%20%26%20Help-38bdf8.svg)](https://github.com/vega-bench/ruby-gfx900/discussions)

<p>
  <a href="#live-demo-10-real-time-dual-120-mi25">Live Demo</a> ·
  <a href="#benchmarks-dual-amd-mi25-32-gib-hbm2-250-w-unlock">Benchmarks</a> ·
  <a href="#muse-glimmer-15-30b-dual-mi25-g9_tsplit--dflash-2">Muse Glimmer 1.5</a> ·
  <a href="#independent-proof--verification">Independent Proof</a> ·
  <a href="#what-runs-on-my-vega-10-card">Card Matrix</a> ·
  <a href="#quickstart-prebuilt-docker--rocm-634">Quickstart</a> ·
  <a href="mi25-kit/">MI25 250 W Kit</a> ·
  <a href="https://vega-bench.github.io/ruby-gfx900/">Engineering Write-Up</a> ·
  <a href="#support-the-next-architecture-hardware-ladder-goal">Hardware Fund</a>
</p>

</div>

> [!NOTE]
> Built on and forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT License). All credit for the Ruby engine architecture, native-quant matvecs, fused Gated DeltaNet layers, split-K attention, and MTP framework goes to **G0ldd1**. Shared improvements (Anthropic `/v1/messages` fixes, `G9_LOOKUP_STRIP`, and MTP `eh_proj` matvecs — PRs [#32](https://github.com/G0ldd1/ruby-gfx906/pull/32)–[#34](https://github.com/G0ldd1/ruby-gfx906/pull/34)) were merged upstream into [`ruby-gfx906 v2.1.2`](https://github.com/G0ldd1/ruby-gfx906/releases/tag/v2.1.2).

---

## At a Glance (Dual $120 AMD Instinct MI25 · 32 GiB HBM2 · 196K Context)

| Qwen4-35B-A3B Cold Code | Qwen4-35B-A3B Claude Code Edits | Muse Glimmer 1.5 30B (Dense + DFlash-2) | Total GPU Cost & Memory |
| :---: | :---: | :---: | :---: |
| **179–230 tok/s** greedy *(+3.9% in Wave 10)*<br/>*(189–204 tok/s sampled `t=1`)* | **453–468 tok/s** (`AST+edits PASS`)<br/>*(up to **485 tok/s** on a 28K-token file)* | **111.8 tok/s** edits · **107.5 tok/s** tools<br/>*(**4.4×** `llama.cpp` Vulkan · `11.7 GiB` VRAM/card)* | **~$240–$300** for 2× MI25<br/>*(32 GiB HBM2 · 968 GB/s · 196K ctx)* |

> [!TIP]
> **New in `v0.13-wave13` (Muse Glimmer 1.5):** **Adaptive DFlash-2 verify widths** (`+28–33%` cold code to **`104.7 tok/s`**, `+42–55%` cold chat to **`57–70 tok/s`**, bit-exact); **multi-slot Glimmer serving** (`--slots 2..8`, **`132.8 tok/s`** at 4 slots = `3.20×`, `0/23` server diffs, fits `4×148K` ctx); **long-context packed-FP16 attention** (`k_gl_attn_v2`, **`+22.6%`** `W=16` verify at 60K); **dual-card window-split GPU ViT-G/14 vision** (`896×896` **`3.23 → 1.54 s`**, **339×** vs CPU, default-on fixed); **aligned prefill tails** (`+43%` `pp354`, `pp2402` to **`526.6 tok/s`**); **double-buffered `k_gl_w4_f16`** (`+6.1%` `W=16`); **native ATEM tool & JSON schema grammars + `thinking.budget_tokens`** (lossless under DFlash-2); and fixed truncated tool-call emission & `G9_LOOKUP_STRIP` bypass. *(Built on `v0.12-wave12`'s GHCR Docker image, Qwen3.8-27B/Qwen4 kernels, 51-unit `mv.hip` build split, and `mi25-kit` thermal guardrails.)*

---

## Why This Exists

AMD dropped official ROCm support for `gfx900` (Vega 10) years ago, and `gfx900` lacks hardware `v_dot4` (`dp4a`) and matrix cores (`MFMA`). Yet surplus **AMD Instinct MI25** cards sell for **~$120–$150** with **16 GiB of 484 GB/s HBM2** each. Two of them deliver **32 GiB of HBM2 (~968 GB/s aggregate)** for under $300.

`ruby-gfx900` ports Ruby's HIP engine to `gfx900`—adding inline GCN assembly `sdot4` emulation, instruction-cache-rolled loops, column-cut dual-GPU row-splitting (`G9_RSPLIT`), pinned host-RAM KV cache (`G9_KV_HOST=1` up to 196K+ context), and lossless prompt-lookup acceleration specifically engineered for coding agents like **Claude Code**.

---

## Live Demo (1.0× Real-Time, Dual $120 MI25)

[![455 tok/s Live Dual-MI25 Claude Code Edit Demo (1.0× Real-Time)](charts/demo-455tps.gif)](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4)

*Real-time (`1.0×`) capture against `/v1/messages` (`qwen4-35b-a3b-q4`, Wave 9 `143172f`, 196K host-KV): 3,417-token numbered `Read` prompt, nothing cached, → 2,058-token `Write` refactor (203 lines, verified) in **4.52 s (`455.5 tok/s`)**, alongside live 100 ms dual-MI25 sysfs power (`49 W` idle, `477 W` peak combined) and temps (peak `51 °C` HBM2). Wave 8 wrote the same text at `387.1 tok/s`. Click the preview or grab the [full 1080p 30fps MP4](https://github.com/vega-bench/ruby-gfx900/releases/download/v0.9-wave9/demo-455tps.mp4).*

---

## Benchmarks (Dual AMD MI25, 32 GiB HBM2, 250 W Unlock)

Model: **Qwen4-35B-A3B `UD-Q4_K_XL`** + 12-07 `Q8_0` MTP head (`--mtp auto`), `G9_RSPLIT=0,1`, `G9_KV_HOST=1`, Ubuntu Linux, ROCm 6.3.4 container, **Wave 9** commit `143172f`.

![Decode Progression](charts/progression.png)

| Engine / Build | Workload | Context | Decode (tok/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `llama.cpp` Vulkan (patched, pinned MTP) | Greedy code | 131K | **78.7** | Production `sync_fd` baseline |
| `ruby-gfx900` **Wave 9** (`--mtp 0`, no draft) | Greedy code | 16K | **110.0** | Pure HIP dual-MI25 row-split (`100.7` in Wave 8) |
| `ruby-gfx900` Wave 7 (`77811b2`) | Greedy code / Claude Code edit | 196K | **172.1 / 297.7** | Official SDKs, client wall clock |
| `ruby-gfx900` Wave 8 (`b51577b`) | Greedy code / Claude Code edit | 196K | **197.2 / 409.4** | Official SDKs, client wall clock |
| `ruby-gfx900` **Wave 9** (`143172f`) | **Greedy code / Claude Code edit** | 196K | **230.1 / 452.9** | Official SDKs, client wall clock (**+17% / +11%** over Wave 8) |
| `ruby-gfx900` **Wave 9** (`143172f`) | **Edits, warm server** | 196K | **468.1 / 471.9 / 484.8** | Claude Code `Read→Write` / plain edit / 28K-token numbered edit |
| `ruby-gfx900` **Wave 9** (`143172f`) | **Sampled `t=1`, warm server** | 196K | **203.5 / 166.1 / 165.3** | Code / reasoning / 25K-token prompt |

* **Prefill (`g9-gen`):** `pp512` **`1,505`**, `pp2048` **`1,961`**, `pp4096` **`1,807`**, `pp8192` **`1,741 tok/s`**: 31%, 47%, 55% and 52% over Wave 8 in the same session. (Wave 8 re-ran at `1,166` for `pp4096`, below the `1,269` we published for it; against that figure the gain is 42%.) · **Model load:** `~22 s`
* **Cold code depends on the prompt.** The `179–230` range is two greedy prompts: a 60-token server prompt (`178.8`) and the SDK verifier's (`230.1`). The 60-token prompt did not get faster (`182.5` at 32K in Wave 8, `176.1` now): FP16 prefill rounds differently, so it writes a different answer that drafts less well. Compared on identical text, decode is 7–13% faster.
* **Wave 10–12 Qwen4-35B-A3B deltas (`bench/verification/w10-integration.txt`, `w12-gates.txt`, `w12-track3.txt`):** symmetric P2P (`G9_RS_P2P=2`), 64-block GDN decode (`G9_RS_GDN_P4=1`), and spill-free prefill attention (`G9_PF_ATT=1`) take `g9-gen --mtp auto` from `196.8 → 204.4 tok/s` (**+3.9%**), `--mtp 0` from `109.9 → 113.1 tok/s` (**+2.9%**), and `pp8192` from `1,652 → 1,689 tok/s` (**+2.2%**). Multi-slot `G9_RSPLIT=0,1` scales bit-identically to solo replies up to **238–239 tok/s** aggregate (4 slots, host-KV, no drafts) and **220–228 tok/s** (4 slots, `q8_0` KV + MTP), with accurate per-card `rs_config` VRAM sizing (`15.6 GiB` actual vs `15.9 GiB` estimated for 4 slots + MTP + host-KV) and `G9_R11_PACK=1` prefill fixed.
* **VRAM usage @ 196K host-KV (1 slot):** `14.2–15.1 GiB` / card

### Muse Glimmer 1.5 30B (Dual MI25 · `G9_TSPLIT=0,1` + DFlash-2 · Multi-Slot · 196K Context)

Full `gfx900` support for **Muse Glimmer 1.5 30B** (dense 52-layer QAT INT4 `Q4_K`, GQA 16:1, `[Local SWA=2048 + RoPE, Global NoPE]`, gated attention) with tensor-split across two cards, **multi-slot serving (`--slots 2..8`)**, official **DFlash-2** speculative decoding with **adaptive verify widths** (`G9_GL_DFL_ADAPT=1`), packed-FP16 long-context attention (`k_gl_attn_v2`, `G9_GL_ATTN_V2=1`), double-buffered `k_gl_w4_f16` (`G9_GL_W4_DB=1`), default-on HIP decode & draft graphs, sliding-window KV ring + server checkpoints/chat resume past wrap, aligned prefill tails (`G9_GL_PF_PAD=1`), native ATEM tool & JSON schema grammars + `thinking.budget_tokens`, lossless `G9_LOOKUP_STRIP=1` lookup, and **dual-card GPU ViT-G/14 vision (`G9_VISION_GPU=1`, `G9_VISION_DUAL=1`)**:

| Workload (`G9_TSPLIT=0,1`, dual MI25) | Speed | Notes |
| :--- | ---: | :--- |
| `llama.cpp` Vulkan baseline (250 W) | **25.6 tok/s** | Dense 30B reference on same dual MI25s |
| **Claude Code `Read → Write` edit** (`g9-server`) | **111.8–276 tok/s** | Fixed `G9_LOOKUP_STRIP` + 15-draft single-pass verify (`14.5–16 tok/pass`, **4.4×+ Vulkan**) |
| **Cold code w/ adaptive DFlash-2** (`g9-gen`, ABBA) | **104.7 tok/s** | **+32.9%** over Wave 12 fixed-15 (`78.8 → 104.7 tok/s`; DB=1 + adaptive `W=8`, bit-exact) |
| **Cold chat w/ adaptive DFlash-2** (`g9-gen` / `g9-server`) | **70.1 / 57–63 tok/s** | **+41.9% / +50–55%** over fixed-15 (`49.4 → 70.1` / `38 → 57–63 tok/s`, greedy & seeded bit-exact) |
| **Multi-slot `--slots 4`** (`decode_batch` / e2e `g9-server`) | **132.8 / 97.4 tok/s** | **3.20×** solo plain decode (`0/74` diffs, `0/23` server diffs vs `--slots 1`; fits 4×148K ctx) |
| **60K-context verify (`W=16`) / plain** (`k_gl_attn_v2`) | **42.9 / 34.7 tok/s** | **+22.6% / +4.5%** over legacy attention (`34.95 → 42.85 tok/s`, `0/24` `--check-n` diffs) |
| **Prefill (`pp2402` / `pp354` / `pp1024`)** | **526.6 / 451.8 / 560.0 tok/s** | `G9_GL_PF_PAD=1` (**+43.1%** `pp354`, **+7.8%** `pp2402`), KLD `0.000430` (`48/48` top-1) |
| **Dual-card GPU ViT-G/14 vision** (`G9_VISION_DUAL=1`) | **0.34–1.54 s** | **Up to 339× faster than CPU** (`896²: 1.54 vs 521 s`, **2.1×** over W12, cos `0.99965` / min `0.973`) |

*Wave 13 parity gates (`bench/verification/w13-glimmer.txt`): `--check-n` **0/24 diffs** (1K & 30K), `dgraph_check` **0/219,240** multi-slot & **0/41,314** plain+DFlash-2 differing args, `test_glimmer_slots.py` **0/23 diffs**, `test_glimmer_ckpt.py --mode spec` **0/75 diffs**, grammar & thinking-budget live server `spec=0 == spec=2`, `test_glimmer_state` wrapped `verify=decode` **0/18 diffs**, `test_glimmer_chat` **230/230**, `test_glimmer_api` **79/79**, `test_dflash2` **142/142**.*

### Qwen3.8-27B Dense (Dual MI25 · `G9_TSPLIT=0,1` · Wave 12)

Wave 12 cross-pollinates Glimmer's `gfx900` kernels directly to dense **Qwen3.8-27B (`UD-Q6_K`)** (`bench/verification/w12-track1.txt`, `w12-track3.txt`):

| Optimization (Dual MI25, `G9_TSPLIT=0,1`) | Before | Wave 12 | Gain & Gate |
| :--- | ---: | ---: | :--- |
| **MTP decode (`--mtp auto`, packed FP16 `G9_MV_PK16`)** | `28.5 / 26.8 tok/s` | **41.0–42.0 / 35.3–36.3 tok/s** | **+32% to +46% ABBA** (auto-on w/ MTP; `--check-n` 0/61 diffs) |
| **Prefill `pp2048` (`G9_GEMM_KCG=1` + `k_dqt_v4`)** | `251–261 tok/s` | **315–324 tok/s** | **+22% to +24% ABBA** (`--check-pf` KLD `0.000587`, 99.1% top-1) |
| **Prefill `pp512` (`G9_GEMM_KCG=1` + `k_dqt_v4`)** | `153 tok/s` | **295–300 tok/s** | **+93% to +96%** (`g9-dqtest` Q5_K/Q6_K 196/196 PASS) |
| **Long-context `pp1024 @ 7K` (`G9_PF_FA2=1`, opt-in)** | `294.6 tok/s` | **305.3 tok/s** | **+3.6% ABBA** (opt-in FlashAttention-2 prefill) |
| **Plain decode (`G9_RS_P2P=2` symmetric default)** | `5.79 s` / 128 tok | **5.71 s** / 128 tok | **+1.4% ABBA**, bit-identical (`G9_27B_GRAPH=1` opt-in, 0 diffs) |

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

Extraordinary speed claims on 2017 GPUs deserve **zero-trust third-party proof**. Every measurement below was captured live against `g9-server` (**Wave 9** commit `143172f`, 196K host-KV, dual MI25s) using **official and community-trusted tools** timing strictly on the **client wall clock**—never trusting server-reported `tok/s`. All raw JSONs, verbatim logs, and reproducible scripts are committed in [`bench/verification/`](bench/verification/) and [`docs/verification.md`](docs/verification.md).

![Independent Third-Party Verification](charts/verification.png)

### Side-by-Side: Claim vs. Independent Client-Side Measurement

| Claimed Metric | Verification Tool | Independent Measurement (Client Wall-Clock) | Quality / Validity Check | Raw Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code `Read→Write` (`453–468 tok/s`)** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **452.9 ± 8.4 tok/s** (`460.0` peak, `1,475.1 tok/s` prefill) | `3/3 Python AST+edits PASS`, **identical SHA `2b6c1891a47bfff8`** to unnumbered edit | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Plain File Edit (`466–472 tok/s`)** | Official `anthropic==2.21.0` SDK (`/v1/messages`) | **465.9 ± 10.1 tok/s** (`472.7` peak, `1,722.5 tok/s` prefill) | `3/3 Python AST+edits PASS`, SHA `2b6c1891a47bfff8` | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Greedy Code (`179–230 tok/s`)** | Official `openai==3.71.0` SDK (`/v1/chat/completions`) | **230.1 ± 16.2 tok/s** (`211.7`–`242.1`, 512 out, `temp=0`) | The three runs wrote three different texts; speed varies with the text | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Cold Sampled Code (`189–204 tok/s`)** | Official `openai==3.71.0` SDK (`t=1.0, p=0.95, k=20`) | **189.4 ± 8.5 tok/s** (`196.7` peak, 512 out) | Production sampling parameters | [`sdk_verify.json`](bench/verification/sdk_verify.json) |
| **Community Prose Bench (`tg128` / `pp2048`)** | [`llama-benchy`](https://github.com/eugr/llama-benchy) `0.4.0` (`--no-cache`, 3 runs) | **177.1 ± 2.6 tok/s** (`tg128`) · **1,844.6 tok/s** (`pp2048` honest `e2e_ttft`) | Built-in **Coherence test PASSED** (Sherlock Holmes unseen prose) | [`llama-benchy-depth0.json`](bench/verification/llama-benchy-depth0.json) |
| **Deep Context @ 17K–20K (`158–178 tok/s`)** | `openai==3.71.0` SDK + `llama-benchy 0.4.0` (`depth=16384`) | **178.0 ± 2.9 tok/s** (19.9K prompt, `1,421.2/s` pp) · **158.3 ± 6.9 tok/s** (`llama-benchy d=16K`, `1,567.5/s` pp) | `G9_KV_HOST=1` host-RAM KV, HBM2 max `70.0 °C` | [`llama-benchy-d16384.json`](bench/verification/llama-benchy-d16384.json) |
| **Speculative Parity & API Compliance** | `g9-gen --check-n`, `g9-kld` (vs `llama.cpp`), `g9-api-test` | **0 / 2,732** diffs (`max \|diff\| = 0`) · **KLD 0.0265** decode, **0.0181** prefill (PPL `5.365` / `5.295` vs `5.298`) | **58 / 58 PASS** (`g9-api-test`) · **0** GPU faults during the gates and benchmarks | [`w9-gates.txt`](bench/verification/w9-gates.txt) · [`g9-api-test.log`](bench/verification/g9-api-test.log) |
| **Real `gfx900` Hardware & 16 GiB ReBAR** | `rocminfo`, `lspci -nn`, Linux `sysfs`, `sensors` | `2× gfx900` (`64 CUs`, `16 GiB`), `17,163,091,968 B` visible ×2, `AVFS flips=4` | Peak live SDK temps: HBM2 `70 °C` / Junction `68 °C` / Edge `61 °C` | [`hardware_proof.txt`](bench/verification/hardware_proof.txt) |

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
<summary><b>4. Verbatim Correctness Gates — <code>--check-n</code>, <code>g9-kld</code> &amp; <code>g9-api-test</code></b></summary>

```text
=== check-n (G9_KV_HOST=1/0, G9_HC_CS=5/0) ===
[G9_KV_HOST=1 G9_HC_CS=5] code.txt: check-n: 0 of 45 columns differ from decode() (max |diff| 0) -> PASS
[G9_KV_HOST=1 G9_HC_CS=5] edit_src.py: check-n: 0 of 2732 columns differ from decode() (max |diff| 0) -> PASS
[G9_KV_HOST=0 G9_HC_CS=5] code.txt: check-n: 0 of 45 columns differ from decode() (max |diff| 0) -> PASS
[G9_KV_HOST=0 G9_HC_CS=5] edit_src.py: check-n: 0 of 2732 columns differ from decode() (max |diff| 0) -> PASS
[G9_KV_HOST=1 G9_HC_CS=0] code.txt: check-n: 0 of 45 columns differ from decode() (max |diff| 0) -> PASS
[G9_KV_HOST=1 G9_HC_CS=0] edit_src.py: check-n: 0 of 2732 columns differ from decode() (max |diff| 0) -> PASS
=== g9-api-test ===
PASS: 58 checks, 0 failed
=== g9-kld 4x512, decode (vs frozen llama.cpp UD-Q4_K_XL reference) ===
Mean KLD: 0.026472 +- 0.003219   Same top p: 94.902 %   PPL(ours) 5.3646  PPL(base) 5.2977
=== g9-kld 4x512, --prefill ===
Mean KLD: 0.018088 +- 0.001590   Same top p: 95.098 %   PPL(ours) 5.2947  PPL(base) 5.2977
=== kernel log: page faults, ring timeouts, GPU resets during the gates and the benchmarks ===
0
```
Full logs: [`w9-gates.txt`](bench/verification/w9-gates.txt) · [`w9-kld-prefill.txt`](bench/verification/w9-kld-prefill.txt) · [`g9-api-test.log`](bench/verification/g9-api-test.log)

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
  <img alt="ruby-gfx900 architecture (Wave 12): load, dual-MI25 gfx900 kernels, OpenAI & Anthropic serving" src="docs/architecture-light.svg" width="100%">
</picture>

### Key Additions Over Upstream `ruby-gfx906`

1. **`gfx900` (Vega 10) Backend (Waves 1–12):**
   * Inline GCN assembly `sdot4` emulation (`34e0158`) + `--fp-contract=off` correctness fixes
   * Rolled K-quant / `k_ffn` / `k_hcfn` / `k_q4_hcf` loops + `g9_code_pf` self-prefetch & `g9_lsync` (`d21dd8a`, `4b20eea`) keeping hot kernels under the 32 KiB I-cache with 0 VGPR spills
   * Wave 8 multi-column kernels (`mv_gfx900.hip`, `k_hcw<1..4>`, `rs::k_ffm`, `mmqk_pk.inc`): single-read 1–16 column `Q8_0`/`BF16` matvecs & wide `Q6_K` `lm_head` (`~3,900 → 1,141 µs`), fused side-by-side mixers, exact packed 16-bit MoE decode (`v_pk_mad_u16`/`v_sad_u16`) & prefill (`pp4096` `+25.3%` to `1,269 tok/s`), plus row-split MTP drafting (`61c940a`, `d8bc267`, `66d616a`, `b51577b`)
   * Dual-GPU `rsplit` column-cut exchanges (`G9_RS_FFN_COL`, `G9_RS_KO`) + split `k_hcfn` columns across both cards (`G9_HC_CS=5`)
   * Wave 9 prefill & decode (`0ba9018`..`143172f`): FP16 rocBLAS GEMMs, FP16 cross-card sums, 64-CU FFN/mixer kernels, batched host-KV attention, and per-card HIP decode graphs (`G9_Q4_GRAPH`, see [`docs/dev/decode-graphs.md`](docs/dev/decode-graphs.md))
   * **Wave 10–11:** Symmetric P2P all-reduce (`G9_RS_P2P=2`), 64-block GDN decode (`G9_RS_GDN_P4=1`), spill-free prefill attention (`G9_PF_ATT=1`), and upstream `ruby-gfx906` v2.2.1 sync
   * **Muse Glimmer 1.5 & Wave 12:** Packed FP16 `v_pk_fma_f16` matvecs (`k_gl_w4_f16` for Glimmer, `G9_MV_PK16` + `k_dqt_v4` for Qwen3.8-27B MTP `+32–46%`), grouped FP16 prefill GEMM (`G9_GEMM_KCG=1`, `+22%` 27B `pp2048`), opt-in FlashAttention-2 prefill (`G9_PF_FA2=1`), Glimmer SWA ring + default-on HIP decode/draft graphs (`G9_GL_GRAPH=1`, `G9_DFL_GRAPH=1`) + server checkpoints/chat resume + **GPU ViT-G/14 vision** (`G9_VISION_GPU=1`), **51-unit `mv.hip` build split** (`66 min → 7m 50s`), multi-card `g9-info --fit gpu`, and `mi25-kit/mi25-thermal.sh` watchdog & power-cap tooling
2. **Coding-Agent Acceleration (`G9_LOOKUP_RUN`, `G9_LOOKUP_STRIP`, `NMAX=24`):**
   * `G9_LOOKUP_RUN` (`c565200`): long prompt-lookup matches verify directly without invoking the MTP draft head
   * `G9_LOOKUP_STRIP` (`9aff9be`, on by default): maintains a lossless line-number-stripped shadow of prompt tokens so Claude Code's line-numbered `Read` tool outputs (`  42→  ...`) match verbatim during `Write`/`Edit` tool calls (`~1.1 ms` overhead at 2.5K tokens / `~8.7 ms` at 28K tokens)
   * `NMAX=24` (`0be2596`, 16 since Wave 7): a lookup run checks up to 24 tokens in one pass
   * Anchored lookup (`5208b68`) picks the match back up after an edited line and also strips `grep -n` and `diff` prefixes; MTP drafting (`1f45ea1`) stops on the joint probability of the draft, up to 6 tokens deep
3. **Drop-In Claude Code Compatibility (`/v1/messages`):**
   * Supports `tool_reference`, `output_config.effort` / `reasoning_effort`, `system`/`developer` roles inside `messages[]`, server-tool block handling, and lock-free `GET /slots` telemetry

---

## What Runs on My Vega 10 Card?

You do **not** need a dual-MI25 250 W unlock rig to use `ruby-gfx900`. Any Linux machine with the stock `amdgpu` kernel driver and a `gfx900` GPU can pull the prebuilt container and start serving:

| Hardware (`gfx900`) | Recommended Models & Quants | Key Flags |
| :--- | :--- | :--- |
| **1× 8 GiB** *(RX Vega 56 / 64)* | `Qwen3.5 4B` / `9B`, small `IQ2`/`Q4` quants, `Qwen3-Embedding` / `Reranker` | Single card (`KV=q8_0`); run `g9-info MODEL.gguf --fit gpu` to check exact max context |
| **1× 16 GiB** *(MI25 stock 170 W, WX 9100, Vega FE)* | `Qwen3.8-27B` (`UD-IQ3_XXS`, `~38K` ctx w/ `KV=q8_0`), `Qwen3.5 9B` (multi-slot), `Flint 40B` (exp.), `Clef-2` | Single card, no 250 W unlock or ReBAR required (`KV=q8_0`, `G9_CKPT_VRAM=0` if tight) |
| **2× 16 GiB** *(2× MI25 / WX 9100, 32 GiB HBM2)* | `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 196K ctx) · `Muse Glimmer 1.5 30B` (`Q4_K` + DFlash-2, 196K ctx) · `Qwen3.8-27B` (`UD-Q6_K`) · `Inkling 2 Mini` | `G9_RSPLIT=0,1 G9_KV_HOST=1` (Qwen4) or `G9_TSPLIT=0,1` (Glimmer/27B); check with `G9_RSPLIT=0,1 g9-info MODEL.gguf --fit gpu`; on OCuLink/x4 add `G9_RS_P2P=0` |

## Hardware Tested

| GPU (`gfx900` / Vega 10) | VRAM / Bandwidth | Status | Notes |
| :--- | :--- | :--- | :--- |
| **2× AMD Instinct MI25** *(flashed WX 9100)* | 32 GiB HBM2 (968 GB/s) | **Verified (Primary)** | 250 W unlock + `vega10_avfs_keep` + 16 GiB ReBAR ([`mi25-kit/`](mi25-kit/)); also verified at 95 W cap in [Discussion #2](https://github.com/vega-bench/ruby-gfx900/discussions/2) |
| **AMD Radeon Pro WX 9100** | 16 GiB HBM2 (484 GB/s) | **Verified** | Same Vega 10 XT silicon (`1002:6861`); verified in dual-card OCuLink and single-card setups |
| **AMD Radeon Vega Frontier Edition** | 16 GiB HBM2 (484 GB/s) | **Expected compatible** | Same `gfx900` ISA (64 CUs) — [submit a Hardware Report](https://github.com/vega-bench/ruby-gfx900/discussions/new?category=show-and-tell) |
| **AMD Radeon RX Vega 56 / 64** | 8 GiB HBM2 (410–484 GB/s) | **Expected compatible** | Same `gfx900` ISA — [submit a Hardware Report](https://github.com/vega-bench/ruby-gfx900/discussions/new?category=show-and-tell) |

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
  -e MODEL=Muse-Glimmer-1.5-30B-Q4_K.gguf \
  -e ARGS="--dflash /models/Muse-Glimmer-1.5-DFlash-2.gguf" \
  ghcr.io/vega-bench/ruby-gfx900:latest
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
<summary><b>3. Optional: Build From Source (~8 min Cold Kernel Build on 4 Cores · ROCm 6.3.4 Container)</b></summary>

With Wave 12's 51-unit `src/kernels/mv/*.hip` split, a cold `g9core` compile drops from ~66 min to **~8 min** on a 4-core/8-thread CPU (`ninja -j8`, `ccache` incremental rebuilds in seconds):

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
| [**Technical Write-Up**](https://vega-bench.github.io/ruby-gfx900/) ([Markdown](docs/writeup.md)) | Full engineering story: Dell 5820 ReBAR unlock, the 140 mV AVFS trap, and Waves 1 → 12 |
| [**Independent Verification Report**](https://vega-bench.github.io/ruby-gfx900/verification.html) ([Markdown](docs/verification.md)) | Full `llama-benchy`, official `openai` & `anthropic` SDK results, raw logs, and reproduction guide |
| [**MI25 250 W Unlock Kit**](mi25-kit/README.md) | `vega10_avfs_keep` DKMS module, `mi25-pptable-250w.sh`, 16 GiB ReBAR, and Docker launch script |
| [**Architecture**](docs/architecture.md) · [**Server API**](docs/api.md) | Engine layout + OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and Ollama endpoints |
| [**MTP Head**](docs/mtp-head.md) · [**Long Context (QSA + Host KV)**](docs/qwen4-long-context.md) | Separate 12-07 MTP head setup + how `G9_KV_HOST=1` scales to 196K–250K context |
| [**Troubleshooting**](docs/troubleshooting.md) · [**FAQ**](docs/faq.md) | Common ROCm/Docker fixes, quant selection, and multi-GPU notes |

---

## Support the Next Architecture (Hardware Ladder Goal)

Everything in this repository and the companion MI25 unlock kit is **100% free and open-source (MIT / GPL-2.0)**—no paywalls, no "pro" tier.

If this saved you from buying a $2,000+ GPU—or if you want these exact kernels and Claude Code lookup optimizations ported to the next wave of AMD cards—we're running a transparent **Hardware Fund** to buy the next target cards:

| Milestone | Target GPU | Why It Matters | Goal |
| :--- | :--- | :--- | ---: |
| **1** | **AMD Instinct MI100 (`gfx908`, 32 GiB HBM2)** | Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores (~$800–$950 used) | **$900** |
| **2** | **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)** | Brings Ruby's MoE + MTP + `G9_LOOKUP_STRIP` fast paths to consumer RDNA3 | **$1,800** *(+$900)* |
| **3** | **AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e)** | Single-card 64 GiB / dual-card 128 GiB CDNA2 for 125B+ models | **$4,500** *(+$2,700)* |

* **Donate toward the Hardware Ladder:** [Ko-fi Hardware Goal (`ko-fi.com/vegabench`)](https://ko-fi.com/vegabench)
* **Skip the line with a 30-day GPU loan:** Have a spare MI100, MI210, RX 7900 XTX, or W7900 sitting in a drawer? Open a [Discussion](https://github.com/vega-bench/ruby-gfx900/discussions)—we'll cover return shipping, put your name in the README, and move that architecture straight to the front of the queue.
* **Need custom GPU kernel / local inference consulting?** Reach out via [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions).

---

## License & Credits

* Engine: **MIT License** — Copyright (c) 2026 G0ldd1, with `gfx900` port and Wave 1–12 additions by **vega-bench**.
* `vega10_avfs_keep` kernel module (in companion kit): **GPL-2.0**.
