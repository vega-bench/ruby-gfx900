# ruby-gfx900

**Fast HIP LLM inference for AMD Vega 10 (`gfx900`: Instinct MI25, Radeon Pro WX 9100, Vega 56/64/FE).**

> Built on and forked from [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906) (MIT License). All credit for the Ruby engine architecture, native-quant matvecs, fused Gated DeltaNet layers, split-K attention, and MTP framework goes to **G0ldd1**. Shared improvements (Anthropic `/v1/messages` fixes, `G9_LOOKUP_STRIP`, MTP `eh_proj` matvecs, and `rsplit` column-cuts) are being contributed back upstream.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GPU: gfx900](https://img.shields.io/badge/GPU-MI25%20%2F%20WX%209100%20%2F%20Vega%2010-e11d48.svg)](#hardware-tested)
[![Discussions](https://img.shields.io/badge/Discussions-GPU%20Loans%20%26%20Help-38bdf8.svg)](https://github.com/vega-bench/ruby-gfx900/discussions)

---

## Why This Exists

AMD dropped official ROCm support for `gfx900` (Vega 10) years ago, and `gfx900` lacks hardware `v_dot4` (`dp4a`) and matrix cores (`MFMA`). Yet surplus **AMD Instinct MI25** cards sell for **~$120–$150** with **16 GiB of 484 GB/s HBM2** each. Two of them give you **32 GiB of HBM2 (~968 GB/s aggregate)** for under $300.

`ruby-gfx900` ports Ruby's HIP engine to `gfx900`—with assembly `sdot4` emulation, instruction-fetch-rolled loops, column-cut dual-GPU row-splitting (`G9_RSPLIT`), host-RAM KV cache (`G9_KV_HOST=1` up to 192K+ context), and lossless prompt-lookup acceleration specifically tuned for coding agents like **Claude Code**.

---

## Benchmarks (Dual AMD MI25, 32 GiB HBM2, 250 W Unlock)

Model: **Qwen4-35B-A3B `UD-Q4_K_XL`** + 12-07 `Q8_0` MTP head (`--mtp auto`), `G9_RSPLIT=0,1`, Ubuntu Linux, ROCm 6.3.4 container.

![Decode Progression](charts/progression.png)

| Engine / Build | Workload | Context | Decode (tok/s) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `llama.cpp` Vulkan (patched, pinned MTP) | Greedy code | 131K | **78.7** | Production sync_fd baseline |
| `ruby-gfx900` (`--mtp 0`, no draft) | Greedy code | 32K | **97.1** | Pure HIP dual-MI25 row-split |
| `ruby-gfx900` Wave 6 (`8cd7120`) | Greedy code | 32K / 196K | **159.2 / 155.3** | 138.1 tok/s sampled (`temp=1.0`) |
| `ruby-gfx900` Wave 6 (`8cd7120`) | Claude Code `Read→Write` edit | 32K / 196K | **266.3 / 266.4** | `G9_LOOKUP_STRIP=1` (plain edit **270.9**) |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | Greedy code / Sampled `t=1` | 32K / 196K | **159.4 / 156.7** | **140.7** code `t=1` · **137.1** think · **128.7** @ 18K depth |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | **Claude Code `Read→Write` edit** | 32K / 196K | **311.9 / 309.4** | `NMAX=16` + `G9_HC_CS=5` + `G9_LOOKUP_STRIP=1` (`rlong` **317.2**) |
| `ruby-gfx900` **Wave 7** (`ced33b5`) | **Plain file edit** | 32K / 196K | **320.3 / 320.0** | Up to **13.97** tokens accepted per cycle (`max_apc`) |

* **Prefill (`pp4096`):** `~1,000 tok/s` (`1,002.9 / 998.5`)
* **Model load time:** `~22.0 s` (host mmap + lossless repack)
* **VRAM usage @ 196K host-KV:** `14.5 GiB` / card (`+32 MiB` for `NMAX=16`; fit allows up to `250K` ctx)
* **Verification gates (`ced33b5`):**
  * `g9-gen --check-n --mtp 1 --ctx 8192`: **0 / 2,741 columns differ** (`max |diff| = 0`) for both `G9_HC_CS=5` and `G9_HC_CS=0`
  * Decode KLD (4×512): **0.0265 ± 0.0032** (`94.90%` same top-1, PPL `5.365` vs `5.298` base)
  * `g9-api-test` (`/v1/messages` + `/v1/chat/completions`): **58 / 58 PASS**
  * **45-request churn + midstream-abort stress test @ 196K ctx:** 37 completed + 8 midstream aborts, **0 greedy SHA mismatches**, **0 `rsplit` timeouts**, **0 new `dmesg` faults**

---

## Key Additions Over Upstream `ruby-gfx906`

1. **`gfx900` (Vega 10) Backend:**
   * Assembly `sdot4` emulation (`bad719e`) + `--fp-contract=off` correctness fixes
   * Rolled K-quant / `k_ffn` / `k_hcfn` / `k_q4_hcf` loops to eliminate Vega 10 instruction-fetch stalls (`bef194a` shrinks `rs::k_ffn<*, Q6_K>` from `47.4 → 32.7 KB`, VGPR `128 → 114`, `6 → 0` register spills)
   * Dual-GPU `rsplit` column-cut exchanges (`G9_RS_FFN_COL`, `G9_RS_KO`) reducing cross-card traffic to one exchange per layer, plus split `k_hcfn` columns across both cards for `5..16` columns (`ced33b5`, `G9_HC_CS=5`)
2. **Coding-Agent Acceleration (`G9_LOOKUP_RUN`, `G9_LOOKUP_STRIP`, `NMAX=16`):**
   * `G9_LOOKUP_RUN` (`3f25b8d`): long prompt-lookup matches verify directly without invoking the MTP draft head
   * `G9_LOOKUP_STRIP` (`8cd7120`, on by default): maintains a lossless line-number-stripped shadow of prompt tokens so Claude Code's line-numbered `Read` tool outputs (`  42→  ...`) match verbatim during `Write`/`Edit` tool calls (`~1.1 ms` overhead at 2.5K tokens / `~8.7 ms` at 28K tokens)
   * `NMAX=16` (`647d690`): widens `forward_n` verification from `8 → 16` columns (`+32 MiB` VRAM/card), pushing real Claude Code `Read→Write` edits from **266 → 312 tok/s** (**309.4 tok/s @ 196K ctx**) and plain edits to **320 tok/s** (up to **13.97** tokens accepted per cycle)
3. **Drop-In Claude Code Compatibility (`/v1/messages`):**
   * Supports `tool_reference`, `output_config.effort` / `reasoning_effort`, `system`/`developer` roles inside `messages[]`, server-tool block handling, and lock-free `GET /slots` telemetry

---

## Quickstart (Docker + ROCm 6.3.4)

> **Important for MI25 owners:** Stock WX 9100 VBIOS caps power at 170 W and writing a custom `pp_table` normally disables Vega 10 AVFS (~140 mV penalty). See [`mi25-kit/`](mi25-kit/) for the 56-line `vega10_avfs_keep` kernel module, 250 W unlock script, 16 GiB ReBAR fix, and fan/thermal guardrails.

### 1. Build inside ROCm 6.3.4 container

The stock `rocm/dev-ubuntu-24.04:6.3.4-complete` image has no `cmake`/`ninja`, so build a small image on top of it
first ([`mi25-kit/Dockerfile.build`](mi25-kit/Dockerfile.build)). The GPU target is picked with `-DGPU_TARGETS`
(`CMakeLists.txt` defaults to `gfx906`); check that CMake prints `g9: HIP target gfx900`.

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

The first build takes about 40 minutes: `src/kernels/mv.hip` is one large translation unit that compiles on a single
core.

### 2. Run `g9-server` (Dual MI25, 192K Host-KV Context, Claude Code Ready)

```bash
G9_RSPLIT=0,1 \
G9_KV_HOST=1 \
./build/bin/g9-server \
  --host 127.0.0.1 --port 8080 \
  --ctx 196608 \
  --mtp auto \
  --mtp-file /path/to/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

### 3. Point Claude Code at It

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=local \
claude --model qwen4-35b-a3b
```

---

## Support the Next Architecture (Hardware Ladder Goal)

Everything in this repository and the companion MI25 unlock kit is **100% free and open-source (MIT / GPL-2.0)**—no paywalls, no "pro" tier.

If this saved you from buying a $2,000+ GPU—or if you want these exact kernels and Claude Code lookup optimizations ported to the next wave of AMD cards—we're running a transparent **Hardware Fund** to buy the next target cards:

| Milestone | Target GPU | Why It Matters | Goal |
| :--- | :--- | :--- | ---: |
| **1** | **AMD Instinct MI100 (`gfx908`, 32 GiB HBM2)** | Direct wave64 sibling of Vega + unlocks CDNA1 **MFMA** matrix cores (~$800–$950 used) | **$900** |
| **2** | **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)** | Brings Ruby's MoE + MTP + `G9_LOOKUP_STRIP` fast paths to consumer RDNA3 | **$1,800** *(+$900)* |
| **3** | **AMD Instinct MI210 (`gfx90a`, 64 GiB HBM2e)** | Single-card 64 GiB / dual-card 128 GiB CDNA2 for 125B+ models | **$4,500** *(+$2,700)* |

* **Hardware Ladder Fund:** Ko-fi / GitHub Sponsors links coming soon — follow [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions) for updates.
* **Skip the line with a 30-day GPU loan:** Have a spare MI100, MI210, RX 7900 XTX, or W7900 sitting in a drawer? Open a [Discussion](https://github.com/vega-bench/ruby-gfx900/discussions)—we'll cover return shipping, put your name in the README, and move that architecture straight to the front of the queue.
* **Need custom GPU kernel / local inference consulting?** Open a [Discussion](https://github.com/vega-bench/ruby-gfx900/discussions).

---

## License & Credits

* Engine: **MIT License** — Copyright (c) 2026 G0ldd1, with `gfx900` port and Wave 1–7 additions by **vega-bench**.
* `vega10_avfs_keep` kernel module (in companion kit): **GPL-2.0**.
