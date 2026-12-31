# Fine-tunes

Ruby runs fine-tunes of its base models when they use the same architecture and weight types it already
supports. The table lists the Qwen3.8-27B and Inkling 2 Mini files that passed every check. Other files may work too, but they are not tested.

**Checks**, run per file against llama.cpp on the same GGUF file and in the same session (llama.cpp-gfx906 for
Qwen, upstream llama.cpp for Inkling):

- **Accuracy:** mean KLD of Ruby's next-token distribution against llama.cpp's over 4 x 512 tokens (gate: KLD at most
  0.01 and the same top token at least 95 % of the time). For Qwen also: several tokens in one pass give the same
  tokens as one at a time.
- **Speed:** decode of 128 tokens; for Qwen also MTP decode and an 8K prompt.
- **Stability:** a 10-minute server run with 0 failed requests. Speed of 8K prompts and the stability run are
  measured once per set of weight types: a file that shares its types with a file above it is covered by that run.

| Model | File | KLD (same top) | Decode tok/s, Ruby vs llama.cpp | MTP decode | 8K prompt tok/s | Stable |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 0bserverx / RVN-Q4_K_M-mtp | 0.000498 (98.7 %) | 35.4 vs 31.7 (1.12x) | 39.9 (68 % accepted) | 265.8 vs 215.7 (1.23x) | yes, 40 requests |
| Qwen3.8-27B | peculiar-ragdoll / Dirk-Qwen3.8-27B-UD-Q4_K_M | 0.000796 (98.3 %) | 35.5 vs 30.5 (1.16x) | 42.6 (63 % accepted) | 285.9 vs 217.2 (1.32x) | yes, 55 requests |
| Qwen3.8-27B | unsloth / UD-Q4_K_M | 0.000796 (98.3 %) | 35.5 vs 30.5 (1.16x) | 45.0 (73 % accepted) | same types as Dirk | same types as Dirk |
| Inkling 2 Mini | Abiray / Uncensored-Q4_K_M | 0.005249 (96.4 %) | 77.8 vs 30.2 (2.58x) | - | - | yes, 94 requests |
| Inkling 2 Mini | nokeepai / Unbound-v3.1-Q4_K_M | 0.005508 (97.1 %) | 77.3 vs 29.8 (2.59x) | - | - | same types as Abiray |
| Inkling 2 Mini | AtomicChat / Uncensored-AD-Q4_K | 0.005769 (97.2 %) | 74.4 vs 30.2 (2.47x) | - | - | yes, 83 requests |
| Inkling 2 Mini | caveman-so / Caveling-2-Mini-Q4_K_M | 0.004518 (98.4 %) | 66.5 vs 28.6 (2.33x) | - | - | yes, 89 requests |

Measured on 2026-12-03 and 2026-12-04 on one MI50 32 GB at a 190 W power cap. RVN was measured on the v1.0 build; the
other files on the build of 2026-12-03, before the last Qwen change (GDN alpha / beta of any weight type). The sweep
did not run llama.cpp's MTP on these files: compare the MTP column with llama.cpp's plain decode.

Seven more Qwen3.8-27B fine-tunes were tested before that change and failed only because the build did not yet take
their GDN weight types. Their accuracy passed. I have not run them again since, so they are not in the table.

The fine-tunes run on the same kernels and backend as the base model. Their smaller speed-ups mean the weight
types they use haven't had the model-specific tuning the main files have had, not that they take a different code
path.

To check a file yourself, see [troubleshooting](troubleshooting.md) and the KLD gate in [CONTRIBUTING](../CONTRIBUTING.md).
