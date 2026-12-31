# Qwen3.8-27B on gfx906

[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), file `Qwen3.8-27B-UD-IQ3_XXS.gguf`.
Text and images, MTP speculative decoding (the MTP head is in the file), context up to 262K.

The code is in [src/models/qwen3.8-27b](../../src/models/qwen3.8-27b): `qwen35.hip` holds the Gated DeltaNet layers,
the full-attention layers (split-K decode attention), the MLP, the MTP head and batched prefill. It uses the shared
decode matvecs and int8 prefill GEMMs in [src/kernels](../../src/kernels).

## Results (one MI50 32 GB)

Ruby and llama.cpp-gfx906 measured in the same session on the same file, 190 W power cap, cool GPU (idle, then
rested to a junction of 40 C or less before every run), main `9b00c09`, 2026-12-04:

| | llama.cpp-gfx906 | **Ruby** | |
|---|--:|--:|--:|
| Decode, 128 tokens | 30.3 tok/s | **38.9 tok/s** | **1.28×** |
| Decode with MTP depth 1, prose prompt | 30.3 tok/s | **57.6 tok/s** (98.5 % accepted) | **1.90×** |
| Decode with MTP depth 1, code prompt | 30.3 tok/s | **55.1 tok/s** (88.2 % accepted) | **1.82×** |
| Prefill, 512 tokens | 234.6 tok/s | **336.0 tok/s** | **1.43×** |
| Prefill, 8192 tokens, sustained (second run) | 193.2 tok/s | **289.2 tok/s** | **1.50×** |

- llama.cpp-gfx906 is llama.cpp with the gfx906 kernels from
  [mi50-playground](https://github.com/G0ldd1/mi50-playground). Its MTP drafts nothing on this file (`draft None` in
  `bench-mi50.txt`), so its plain decode is the comparison for both MTP rows.
- MTP speed depends on how often the draft is accepted, so on the text. The prose prompt is the best case here.
- Long prefill is power-bound on the MI50: the card drops below its 190 W cap as it heats (`bench-mi50.txt` logs
  the power, clocks and junction). The second run is the warmed-up number.

Log: [bench-mi50.txt](bench-mi50.txt).

## Quality: KL divergence

Each file is run through llama.cpp and through Ruby on the same text. At every position both give a probability for
every token in the vocabulary; the KL divergence (KLD) measures how far Ruby's are from llama.cpp's (0 is identical).
The gate is a mean KLD of at most 0.01 with the same top token at least 95 % of the time, for decode (one token at
a time) and prefill (whole 512-token chunks). Reference: llama.cpp-gfx906, 4 × 512 tokens, release build `740df2a`.

| File | Decode KLD (same top) | Prefill KLD (same top) |
|---|--:|--:|
| [unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00052 (98.0 %) | 0.00049 (98.4 %) |
| [GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00033 (98.8 %) | 0.00034 (99.1 %) |
| [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00045 (98.0 %) | 0.00045 (98.3 %) |
| Huihui abliterated UD-DW-Q4_K_M | 0.00045 (99.2 %) | 0.00047 (98.7 %) |

At 128K context (UD-IQ3_XXS, one 131,072-token window scored at its end): decode 0.00311 (98.9 %), prefill 0.00315
(98.6 %).

MTP is lossless: `g9-gen --check-n --mtp 1` runs several tokens in one pass and checks every column against
one-token decode, 0 of 2,113 columns differ. Log: [kld-mi50.txt](kld-mi50.txt).

## Fine-tunes

These Qwen3.8-27B files pass the same KLD gate, a speed check against llama.cpp-gfx906 on the same file, and a
10-minute server run with no failed requests (or share their weight types with a file that passed it):

| File | KLD (same top) | Decode, Ruby vs llama.cpp | MTP decode | 8K prompt, Ruby vs llama.cpp |
|---|--:|--:|--:|--:|
| [0bserverx RVN-Q4_K_M-mtp](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 0.00050 (98.7 %) | 35.4 vs 31.7 (1.12×) | 39.9 (68 % accepted) | 265.8 vs 215.7 (1.23×) |
| [peculiar-ragdoll Dirk UD-Q4_K_M](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) | 0.00080 (98.3 %) | 35.5 vs 30.5 (1.16×) | 42.6 (63 % accepted) | 285.9 vs 217.2 (1.32×) |
| [unsloth UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00080 (98.3 %) | 35.5 vs 30.5 (1.16×) | 45.0 (73 % accepted) | same weight types as Dirk |

RVN was measured on the v1.0 build, the other two on the build of 2026-12-03. Method and notes: [docs/fine-tunes.md](../../docs/fine-tunes.md).

The fine-tunes run on the same kernels and backend as the base model. Their smaller speed-ups mean the weight
types they use haven't had the model-specific tuning the main files have had, not that they take a different code
path.

## Reproduce

1. Build Ruby (see the [quickstart](../../docs/quickstart.md)); the binaries land in `build/bin`.
2. Build the baseline: llama.cpp-gfx906 from [mi50-playground](https://github.com/G0ldd1/mi50-playground)
   (`llama.cpp/README.md` there), or upstream llama.cpp to compare against stock.
3. Download `Qwen3.8-27B-UD-IQ3_XXS.gguf`.
4. Speed (about 30 minutes, most of it cool-down):
   ```bash
   ./bench.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Qwen3.8-27B-UD-IQ3_XXS.gguf
   ```
5. Quality (writes a 1 GB reference once, then runs the gate):
   ```bash
   ../kld.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Qwen3.8-27B-UD-IQ3_XXS.gguf TEXT.txt
   ```
   Any English text of at least 2,048 tokens works; KLD varies a little with the text.

Run on an idle GPU. Speed depends on cooling and the power cap: `bench.sh` prints both before every run, and never
changes them.
