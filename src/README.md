# Source

| Folder | What it holds |
|---|---|
| [`models/qwen3.8-27b/`](models/qwen3.8-27b) | Qwen3.8-27B forward pass: Gated DeltaNet, attention, MTP, tensor split, decode graphs, images |
| [`models/qwen4-35b-a3b/`](models/qwen4-35b-a3b) | Qwen4-35B-A3B QSA, host KV, row split, HIP decode graphs, DFlash-2, PLE checkpoints |
| [`models/muse-glimmer/`](models/muse-glimmer) | Muse Glimmer 1.5 30B forward pass: SWA ring, tensor split, HIP graphs, DFlash-2, GPU ViT-G/14 vision |
| [`models/inkling-2-mini/`](models/inkling-2-mini) | Inkling 2 Mini forward pass: convs, depth attention, MoE |
| [`models/flint/`](models/flint), [`models/clef/`](models/clef) | The experimental Flint 40B and Clef-2 |
| [`models/gemma4/`](models/gemma4) | Gemma 4 26B-A4B forward pass: sliding and global attention, MoE beside a dense FFN, its MTP drafter |
| [`models/qwen3-embed/`](models/qwen3-embed) | Qwen3 embedding and reranker models |
| [`kernels/`](kernels) | Shared GPU kernels: matvec dispatch (`mv.hip`), 51 parallel matvec units (`mv/*.hip`, `mv_row.inc`, `mv_fast.inc`, `mv_generic.inc`), `gfx900` multi-column/packed-FP16 matvecs (`mv_gfx900.hip`), MoE expert kernels (`mv_mmq.inc`), FP16/int8 prefill GEMMs (`gemm.hip`) |
| [`core/`](core) | GGUF reader, model config, lossless weight repacking, memory fit check and planner, state checkpoints, device helpers |
| [`text/`](text) | Tokenizer, chat templates and sampler (through llama.cpp's CPU code), and the CPU image encoder |

The programs that use them (server, KLD gate, command-line generation, tests) are in [`../tools/`](../tools).
Results per model, and how to reproduce them, are in [`../models/`](../models).
