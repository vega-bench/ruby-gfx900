# Inkling 2 Mini on gfx906

[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), file `Inkling-2-Mini-UD-Q4_K_XL.gguf`.
Text and still images, up to 8 requests at once (`SLOTS=8`). For images, download `mmproj-BF16.gguf` from the same page
and set `MMPROJ` (`--mmproj`). There is no MTP for this model. With one chat, g9-server copies draft tokens from the context when the reply repeats it (rewrites, proofreading, code edits); `G9_INK_SPEC=0` turns that off.

The code is in [src/models/inkling-2-mini](../../src/models/inkling-2-mini): `inkling.hip` holds the depth attention
residuals, the short convs with state, the relative-bias attention with a sink logit, the sigmoid-routed MoE and
the looped core layers, with decode and chunked prefill through the same kernels. Decode runs the selected experts
in grouped launches without a host sync; prefill groups the tokens by expert and runs each expert's matrices once
for all its tokens (`mv_mmq.inc` in [src/kernels](../../src/kernels)).

## Optional expert reuse

When two to eight chats are generating tokens together, [Abe Indoria’s #77](https://github.com/G0ldd1/ruby-gfx906/pull/77) lets writers that select the same expert share weight reads. This applies to supported NVFP4 and Q8_0 matrices with eight experts selected out of 128. Other matrices use the usual path.

For Docker, add `-e G9_INK_GROUP_MASK=3` for both projections, `1` for gate/up only or `2` for down only. Leave it unset or set it to `0` to disable reuse. Group size defaults to two with two writers and up to four otherwise. `G9_INK_GROUP=2` or `4` overrides the size without enabling reuse.

## Results (one MI50 32 GB)

Ruby and upstream llama.cpp measured in the same session on the same file, 190 W power cap, cool GPU (idle, then
rested to a junction of 40 C or less before every run), main `740df2a`, 2026-12-04:

| | llama.cpp | **Ruby** | |
|---|--:|--:|--:|
| Decode, 128 tokens | 28.1 tok/s | **84.1 tok/s** | **2.99×** |
| Prefill, 1,556-token prompt | 444.6 tok/s | **691.1 tok/s** | **1.55×** |

- Ruby's numbers are the mean of three runs: decode 83.5 / 84.4 / 84.4, prefill 681.2 / 697.7 / 694.4.
- llama.cpp is upstream, built for gfx906 (`llama-bench -fa 1`, 3 repetitions).

Log: [bench-mi50.txt](bench-mi50.txt).

## Quality: KL divergence

Same method as [Qwen3.8-27B](../qwen3.8-27b#quality-kl-divergence): mean KLD of Ruby against upstream llama.cpp on
the same file, 4 × 512 tokens, decode and prefill, release build `740df2a`. Gate: at most 0.01, same top token at
least 95 %.

| File | Decode KLD (same top) | Prefill KLD (same top) |
|---|--:|--:|
| [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 0.00589 (97.2 %) | 0.00541 (97.1 %) |
| [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 0.00532 (96.4 %) | 0.00479 (96.8 %) |
| [Caveling 2 Mini Q4_K_M](https://huggingface.co/caveman-so/caveling-2-mini-GGUF) | 0.00461 (97.8 %) | 0.00463 (97.5 %) |

At 128K context (UD-Q4_K_XL, one 131,072-token window scored at its end): decode 0.00278 (99.1 %), prefill 0.00284
(99.2 %). Log: [kld-mi50.txt](kld-mi50.txt).

## Fine-tunes

These Inkling 2 Mini files pass the same KLD gate, a decode speed check against upstream llama.cpp on the same file,
and a 10-minute server run with no failed requests (or share their weight types with a file that passed it):

| File | KLD (same top) | Decode, Ruby vs llama.cpp | Server run |
|---|--:|--:|---|
| [Abiray Uncensored Q4_K_M](https://huggingface.co/Abiray/Inkling-2-Mini-Uncensored-GGUF) | 0.00525 (96.4 %) | 77.8 vs 30.2 (2.58×) | 94 requests, 0 failed |
| [nokeepai Unbound v3.1 Q4_K_M](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | 0.00551 (97.1 %) | 77.3 vs 29.8 (2.59×) | same weight types as Abiray |
| [AtomicChat Uncensored AD Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | 0.00577 (97.2 %) | 74.4 vs 30.2 (2.47×) | 83 requests, 0 failed |
| [caveman-so Caveling 2 Mini Q4_K_M](https://huggingface.co/caveman-so/caveling-2-mini-GGUF) | 0.00452 (98.4 %) | 66.5 vs 28.6 (2.33×) | 89 requests, 0 failed |

Measured on the build of 2026-12-03. Caveling also passes the release gate above (0.00461 on the v1.0 build).
Method and notes: [docs/fine-tunes.md](../../docs/fine-tunes.md).

The fine-tunes run on the same kernels and backend as the base model. Their smaller speed-ups mean the weight
types they use haven't had the model-specific tuning the main files have had, not that they take a different code
path.

## Reproduce

1. Build Ruby (see the [quickstart](../../docs/quickstart.md)); the binaries land in `build/bin`.
2. Build upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) for gfx906 (`-DGGML_HIP=ON -DGPU_TARGETS=gfx906`).
3. Download `Inkling-2-Mini-UD-Q4_K_XL.gguf`.
4. Speed (about 15 minutes, most of it cool-down):
   ```bash
   ./bench.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Inkling-2-Mini-UD-Q4_K_XL.gguf
   ```
5. Quality (writes a 1 GB reference once, then runs the gate):
   ```bash
   ../kld.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Inkling-2-Mini-UD-Q4_K_XL.gguf TEXT.txt
   ```
   Any English text of at least 2,048 tokens works; KLD varies a little with the text.

Run on an idle GPU. Speed depends on cooling and the power cap: `bench.sh` prints both before every run, and never
changes them.
