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

## Two MI50 cards (Q8_0, Q4_K_M, Q4_K_XL)

Measured by [@iskyun](https://github.com/iskyun) in one session on two MI50 32 GB cards (ROCm 7.11), 2026-12-29: stock Ruby 2.2.4 (`26383db`)
against the changes of [#125](https://github.com/G0ldd1/ruby-gfx906/pull/125) ("this branch" below). Fixed 4007-token prompt (4033 tokens), temperature 1.0, `max_tokens 128`,
1 warm-up + 3 runs; prefill / decode in tok/s from the same runs. Log: [dual-mi50.txt](dual-mi50.txt).

Files: `Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf` (Q8_0), `Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf` (Q4_K_M),
`Qwen3.8-27B-UD-Q4_K_XL.gguf` (Q4_K_XL).

| Model | Build | Single card† | Layer split* | Tensor split fp32 | Tensor split bf16 |
|---|---|--:|--:|--:|--:|
| Q8_0 | stock 2.2.4 | 486.3 / 49.37 | 862.7 / 51.37 | 553.0 / 82.94 | – |
| Q8_0 | **this branch** | 481.0 / 56.23 | 859.3 / 51.03 | 556.2 / 87.57 | **619.9 / 90.15** |
| Q4_K_M | stock 2.2.4 | 333.3 / 54.23 | 474.5 / 55.67 | 433.9 / 68.77 | – |
| Q4_K_M | **this branch** | 333.8 / 50.06 | 474.8 / 55.42 | 437.1 / 76.82 | **477.5 / 81.26** |
| Q4_K_XL | stock 2.2.4 | 328.2 / 50.22 | 471.6 / 51.25 | 427.5 / 65.33 | – |
| Q4_K_XL | **this branch** | 329.6 / 47.86 | 471.8 / 52.42 | 433.7 / 74.98 | **474.5 / 77.80** |

Prefill / decode, tok/s.

- **Single card†**: `G9_ATTN_PF_Q8=1`, `--ctx 16384 --kv q8_0 --mtp 4 --mtp-gap 2 --mtp-file none` on
  `HIP_VISIBLE_DEVICES=0` (branch adds `G9_ATTN_PF_MAX=0`, no effect at 4033 tokens). Prefill is the same on both
  builds within 1 %; single-card decode varies about ±10 % between runs with random draft acceptance (1.6 to 2.0
  drafts a cycle at temperature 1.0), and the branch has no single-card change below 4096 tokens.
- **Layer split***: `G9_SPLIT=0,1:32 G9_PCHUNK=192 G9_ATTN_PF_Q8=1`, `--ctx 65536 --kv q8_0 --mtp 3 --mtp-gap 2`. Stock
  2.2.4 accepts this same configuration; this branch adds `G9_ATTN_PF_MAX=0`, which does not act on a 4033-token prompt
  (cap 4096) and only matters past 4096. The two builds are the same within run noise (< 1 %); the gain over Ruby
  defaults is the configuration (stock 2.2.4 with the automatic K=35 gave 618.0 prefill on Q8_0; 2.2.3 gave 768.4 / 53.3).
- **Tensor split** (`--ctx 262144 --kv q8_0 --mtp 4 --mtp-gap 2 --mtp-file none`): stock 2.2.4 uses `G9_TSPLIT=0,1
  G9_ATTN_PF_Q8=1 G9_ATTNQ_Q8=1` (fp32 exchange); this branch's fp32 column adds `G9_TS_KB=4096 G9_DRAFT_SHORTLIST=1
  G9_ATTN_PF_MAX=0`; the bf16 column adds `G9_TS_EXCH=bf16` on top. Against stock 2.2.4, the bf16 column gives
  +12.1 % / +10.1 % / +11.0 % prefill and +8.7 % / +18.2 % / +19.1 % decode on Q8_0 / Q4_K_M / Q4_K_XL.
- The exchange is the tensor split's largest cost: `G9_TS_EXCH=bf16` cuts the per-layer all-reduce from 8 to 6 bytes
  an element and adds about 11-12 % prefill (Q8_0 556.2 -> 619.9, Q4_K_M 437.1 -> 477.5, Q4_K_XL 433.7 -> 474.5) on
  top of the shortlist / `G9_TS_KB` gains. `G9_TS_EXCH=i8` (2.1 bytes an element, per-32 group scale) passes the KLD
  gate but measures 538 t/s prefill on Q8_0 (compute-bound on gfx906); `G9_TS_EXCH=f16` measures 574 t/s.
- Q8_0 8.2K-token prompt with tensor split bf16: prefill 603.2 t/s, decode 82.04 t/s.

Quality on the tensor split (Q8_0, same KLD gate as above; `g9-kld --chunks 4`):

| Exchange | Mean KLD (same top) |
|---|--:|
| fp32 (default) | 0.000456 (99.314 %) |
| f16 | 0.000503 (98.824 %) |
| bf16 | 0.000415 (99.118 %) |
| i8 | 0.000957 (98.529 %) |

`tests/tsum_check.sh` runs `g9-vbench --check` for all four exchange modes: every width checked is bit-identical to
one-token decode (0 columns differ). `tests/qwen38_ts_opts.sh` checks the greedy text stays identical with
`G9_ATTN_PF_MAX=0`, `G9_DRAFT_SHORTLIST=1` and `G9_ATTNQ_Q8=1`, and gates f16 / bf16 / i8 with `g9-kld`.

Two chats at once on the tensor split: `tests/qwen38_ts_conc.py` sends two identical greedy chats together and checks
both match one chat alone; both streams overlap (neither waits for the other to finish), and a streaming chat keeps
writing while a ~1.7K-token prompt is read on the other slot (the read yields between chunks). With the scheduler
fix in this branch, two 60-token chats finish together in 2.07 s (before, the second waited for the first to finish
at 0.85 s and started at 1.27 s).

Reproduce:

```bash
# layer split (prefill-oriented)
G9_SPLIT=0,1:32 G9_PCHUNK=192 G9_ATTN_PF_Q8=1 G9_ATTN_PF_MAX=0 ./build/bin/g9-server Qwen3.8-27B-Q8_0.gguf \
  --port 8020 --ctx 65536 --kv q8_0 --mtp 3 --mtp-gap 2 --slots 2 --batch-max 4 --alias qwen38 --api-key KEY
# tensor split (decode-oriented)
G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 G9_TS_KB=4096 G9_DRAFT_SHORTLIST=1 G9_ATTNQ_Q8=1 G9_ATTN_PF_MAX=0 G9_TS_EXCH=bf16 \
  ./build/bin/g9-server Qwen3.8-27B-Q8_0.gguf --port 8030 --ctx 262144 --kv q8_0 --mtp 4 --mtp-gap 2 \
  --mtp-file none --slots 2 --batch-max 4 --alias qwen38 --api-key KEY
# checks (from the repository root)
tests/tsum_check.sh build/bin Qwen3.8-27B-Q8_0.gguf --widths 1,2,4
TS_KLD_BASE=qwen38.kldbase tests/qwen38_ts_opts.sh build/bin Qwen3.8-27B-Q8_0.gguf
RUBY_API_KEY=KEY python3 tests/qwen38_ts_conc.py http://127.0.0.1:8030 qwen38
```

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
