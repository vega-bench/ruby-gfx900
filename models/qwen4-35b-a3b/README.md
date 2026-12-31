# Qwen4-35B-A3B on gfx906

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), file
`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (two parts; keep both in the same folder and point Ruby at the first).
Text, MTP speculative decoding (the MTP head is in the file; for Qwen's newer 2026-12-07 MTP head, put
[the separate head file](../../docs/mtp-head.md) next to the model). Seven unsloth UD quants are tested, from UD-IQ2_M to
UD-Q5_K_XL: see [Quants](#quants). Context goes past 2051 tokens with QSA block selection, as in llama.cpp, and up
to 1M tokens with the KV cache in host RAM: see [Context and memory](#context-and-memory).

Several requests at once: up to 8 (`SLOTS=8`), each slot with its own KV cache. Replies written at the same time use MTP or
batched steps, whichever is faster. One card or two: see [docs/multi-gpu.md](../../docs/multi-gpu.md).

All seven files use a set of [faster decode kernels](../../docs/env.md#faster-qwen4-kernels): UD-Q4_K_XL and UD-Q5_K_XL since 2.2.2, the other five since 2.2.3.
`G9_FAST=0` turns them off. The tables below were measured before that. [2.2.2 tests](../../bench/2.2.2.md#faster-qwen4-by-default)

The server warms itself up at load (a second or two), so the first request is as fast as the rest.
`G9_WARMUP=0` skips it.

The code is in [src/models/qwen4-35b-a3b](../../src/models/qwen4-35b-a3b): `qwen4_dec.inc` holds the fused one-token
decode step (mixer, router, fused MoE experts), `qwen4.inc` and `qwen4_host.inc` the layers and the MTP draft and
verify. It shares the Gated DeltaNet and attention code with Qwen3.8-27B and the K-quant MoE prefill kernels in
[src/kernels](../../src/kernels). The per-layer token embeddings (the second file part, 11.5 GB) stay in host memory,
as they do in llama.cpp.

## Results (one MI50 32 GB)

Ruby and upstream llama.cpp (`15dd330`) measured in the same session on the same file, cool GPU (idle, then rested
to a junction of 40 C or less before every run), build 3a2578e, 2026-12-05:

| | llama.cpp | **Ruby** | |
|---|--:|--:|--:|
| Decode, 128 tokens | 59.9 tok/s | **127.2 tok/s** | **2.1×** |
| Decode with MTP depth 1 | 59.9 tok/s | **160.9 tok/s** | **2.7×** |
| Prefill, 512 tokens | 1150 tok/s | **1807 tok/s** | **1.6×** |

- llama.cpp runs with `-ngl 99 -fa 1 -ot per_layer_token_embd=CPU` (the per-layer embeddings on the host, as in Ruby).
- MTP speed depends on how often the draft is accepted, so on the text. An edit repeats much of its input, so MTP drafts more of it.
- llama.cpp wrote at about 67 tok/s in later runs on 5 and 9 December, at 190 W and with other prompts. Its speed hardly changes with the text.

Log: [bench-mi50.txt](bench-mi50.txt).

## Quants

Every quant measured in the same session as llama.cpp on the same file (Ruby build 3a2578e, one MI50 32 GB, GPU
rested before every run, median of 3). The per-layer embeddings (the second file part) stay in host RAM and are
not counted in VRAM. Raw logs for each quant: [quants/](quants).

| Quant | Size (both parts) | Decode | Decode with MTP | llama.cpp decode | Prefill (pp512) | llama.cpp prefill | Max context in VRAM, f16 / q8_0 KV |
|---|--:|--:|--:|--:|--:|--:|--:|
| UD-IQ2_M | 26.6 GB | 80.7 (1.5×) | 111.2 (2.1×) | 52.8 | 1166 (1.2×) | 978 | 868,352 / 1,630,208 |
| UD-IQ3_XXS | 28.7 GB | 104.4 (1.9×) | 133.3 (2.5×) | 54.2 | 1742 (1.8×) | 944 | – / 1,436,672 |
| UD-Q3_K_XL | 30.9 GB | 99.9 (1.8×) | 138.1 (2.4×) | 56.9 | 1767 (1.7×) | 1044 | 660,480 / 1,241,088 |
| UD-IQ4_XS | 32.0 GB | 87.7 (1.5×) | 122.6 (2.1×) | 58.9 | 1649 (1.5×) | 1123 | 612,352 / 1,150,976 |
| UD-Q4_K_M | 35.2 GB | 121.3 (2.0×) | 152.5 (2.6×) | 59.8 | 1748 (1.6×) | 1100 | 459,776 / 863,232 |
| **UD-Q4_K_XL** (headline) | 36.2 GB | 127.2 (2.1×) | 160.9 (2.7×) | 59.9 | 1807 (1.6×) | 1150 | 405,504 / – |
| UD-Q5_K_XL | 43.2 GB | 109.9 (1.8×) | 132.7 (2.2×) | 59.8 | 1606 (1.4×) | 1126 | 265,216 / 497,664 |

- All tokens per second. MTP is depth 1.
- Max context in VRAM is what the fit check allows with the KV cache on the GPU. Longer contexts use the host-RAM
  KV cache (below).
- The IQ quants (IQ2_M, IQ3_XXS, IQ4_XS) decode slower than the K-quants of similar size on gfx906: their weights
  take more work to unpack. llama.cpp shows the same pattern.

## Quality: KL divergence

Qwen4's own quantisation noise is larger than Qwen3.8's: upstream llama.cpp run with its default batch size already
differs from its own one-token reference by a mean KLD of about 0.018. A fixed 0.01 limit would fail llama.cpp
itself, so the gate for this model is relative: Ruby's mean KLD must be within llama.cpp's own run-to-run noise
(upstream default batch vs one-token reference, plus two standard errors), and its same-top rate within 1.5 points.

| 64 × 512 tokens | Mean KLD | Same top |
|---|--:|--:|
| llama.cpp, default batch (the noise floor) | 0.017575 ± 0.000543 | 95.93 % |
| **Ruby decode** | **0.016410 ± 0.000488** | **96.12 %** |
| **Ruby prefill** | **0.017572 ± 0.000545** | **95.95 %** |

Every quant, 16 × 512 tokens (UD-Q4_K_XL: 64 × 512), each against llama.cpp's reference on the same file:

| Quant | llama.cpp noise (default batch) | Ruby decode | Ruby prefill | Same output checks |
|---|--:|--:|--:|---|
| UD-IQ2_M | 0.01116 ± 0.00198 (95.9 %) | 0.01057 (95.9 %) | 0.00908 (95.8 %) | pass |
| UD-IQ3_XXS | 0.01077 ± 0.00034 (95.5 %) | 0.01094 (95.6 %) | 0.01057 (95.6 %) | pass |
| UD-Q3_K_XL | 0.01264 ± 0.00039 (94.9 %) | 0.01295 (94.8 %) | 0.01256 (94.4 %) | pass |
| UD-IQ4_XS | 0.01902 ± 0.00072 (94.4 %) | 0.01854 (94.0 %) | 0.01821 (94.2 %) | pass |
| UD-Q4_K_M | 0.01827 ± 0.00069 (94.8 %) | 0.01665 (95.1 %) | 0.01856 (94.7 %) | pass |
| UD-Q4_K_XL (64 chunks) | 0.01758 ± 0.00054 (95.9 %) | 0.01641 (96.1 %) | 0.01757 (96.0 %) | pass |
| UD-Q5_K_XL | 0.01873 ± 0.00082 (94.6 %) | 0.01762 (95.1 %) | 0.01736 (95.3 %) | pass |

Every quant is within llama.cpp's own noise. Same output checks: the two below, on every quant.

MTP is lossless: `g9-gen --check-n --mtp 1` checks every multi-token column against one-token decode (0 of 2113
columns differ), and greedy text is identical with `--mtp 0`, `1` and `2`. Log: [kld-mi50.txt](kld-mi50.txt).

## Context and memory

Past 2051 tokens Qwen4 attends to a selected set of past blocks (QSA, the model's own sparse attention), the same
selection as llama.cpp. The KV cache lives in one place, chosen when the model loads:

- **In VRAM** (default): up to about 405K tokens on a 32 GB card (UD-Q4_K_XL, f16 KV).
- **In system RAM** (`G9_KV_HOST=1`): the whole KV cache moves to pinned host RAM and VRAM stays at about 26 GB, up to
  1,048,576 tokens. Past about 405K this is the only way. Output is identical either way.

Ruby doesn't move part of the cache once VRAM fills up; set `G9_KV_HOST=1` for contexts bigger than VRAM holds.
Details and gates: [docs/qwen4-long-context.md](../../docs/qwen4-long-context.md).

Measured on UD-Q4_K_XL, one MI50 32 GB (single runs, 128 tokens decoded after the prompt). System RAM is what Ruby
itself uses: the per-layer embeddings (11.5 GB, in system RAM in both modes) plus the KV cache when it's on the host.

| Context | KV in VRAM: VRAM | System RAM | Decode | KV in system RAM: VRAM | System RAM (KV + embeddings) | Decode |
|--:|--:|--:|--:|--:|--:|--:|
| 32K | 25.9 GB | 11.5 GB | 115.1 tok/s | 25.8 GB | 12.3 GB (0.8 + 11.5) | 110.2 tok/s |
| 64K | 26.6 GB | 11.5 GB | 109.6 tok/s | 25.8 GB | 13.0 GB (1.5 + 11.5) | 104.0 tok/s |
| 128K | 28.2 GB | 11.5 GB | 99.9 tok/s | 25.9 GB | 14.5 GB (3.0 + 11.5) | 96.4 tok/s |
| 256K | 31.3 GB | 11.5 GB | 90.6 tok/s | 26.0 GB | 17.5 GB (6.0 + 11.5) | 88.5 tok/s |
| 1M | too big for 32 GB | – | – | 26.6 GB | 35.7 GB (24.2 + 11.5) | 57.8 tok/s |

- The host KV cache grows by about 0.75 GB every 32K tokens (24.2 GB at 1M), so for any other length: system RAM ≈
  11.5 GB + 0.75 GB × (context / 32K). 512K, for example, needs about 23.6 GB (an estimate from that rule; not measured).
- UD-Q5_K_XL's embeddings are 15.4 GB: add 3.9 GB to every system RAM figure.
- Without MTP. MTP adds about 0.7 to 1.3 GB of VRAM, and about 10 % more host RAM for the KV cache.
- Leave room for the OS and anything else running: for 1M, a machine with 48 GB or more.
- Prefill gets slower with length: a 1M-token prompt takes 29.6 minutes (590 tok/s); 256K takes under 5.
- Server (Docker): `--ulimit memlock=-1 -e CTX=524288 -e G9_KV_HOST=1`; tested to 796K tokens, and a chat's follow-up turn reuses
  the conversation (1 s to start at 482K tokens). For native `g9-gen`, set `G9_KV_HOST=1` and pass `--ctx 1048576`. Details:
  [docs/qwen4-long-context.md](../../docs/qwen4-long-context.md#use).

## Reproduce

1. Build Ruby (see the [quickstart](../../docs/quickstart.md)); the binaries land in `build/bin`.
2. Build upstream llama.cpp (ROCm, gfx906) for the baseline.
3. Download both parts of `Qwen4-35B-A3B-UD-Q4_K_XL`.
4. Speed (about 20 minutes, most of it cool-down):
   ```bash
   ./bench.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
   ```
5. Quality: `../kld.sh` as for the other models, with `--chunks 64`; compare against llama.cpp's own default-batch
   KLD on the same text, as above.

Run on an idle GPU. Speed depends on cooling and the power cap: `bench.sh` prints both before every run, and never
changes them.
