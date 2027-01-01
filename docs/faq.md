# FAQ

Something broken? See [troubleshooting](troubleshooting.md) first.

- [Which model file should I download?](#which-model-file-should-i-download)
- [Does it work on my GPU?](#does-it-work-on-my-gpu)
- [Can I use two or more GPUs?](#can-i-use-two-or-more-gpus)
- [Can it offload to system RAM?](#can-it-offload-to-system-ram)
- [Which apps work with it?](#which-apps-work-with-it)
- [Will my fine-tune work?](#will-my-fine-tune-work)
- [Docker or native?](#docker-or-native)
- [How were the numbers measured?](#how-were-the-numbers-measured)
- [How does it compare with llama.cpp?](#how-does-it-compare-with-llamacpp)

## Which model file should I download?

For several agents on a 16 GB card, see [Qwen3.5 9B and 4B](../models/qwen3.5/README.md). Both passed eight-worker tests with a 16 GiB software limit.

| Card | Model | File |
|---|---|---|
| 32 GB | **Qwen4-35B-A3B** | UD-Q4_K_XL, both parts (36 GB on disk: 24.5 GB goes on the GPU, the 11.5 GB of per-layer embeddings stay in system RAM) from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): 161 tok/s decode with MTP, 2.7x llama.cpp |
| 16 GB | Qwen3.8-27B | `Qwen3.8-27B-UD-IQ3_XXS.gguf` (11 GB) from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), with `--kv q8_0` |
| 32 GB | Qwen3.8-27B | The same UD-IQ3_XXS, or Q4_K_M (16.6 GB) for a little more quality |
| 32 GB | Inkling 2 Mini | UD-Q4_K_XL (17.6 GB) |

- UD-IQ3_XXS is the file most numbers in this repo use, and it includes the MTP head that makes decoding faster.
- On a 16 GB card, UD-IQ2_S (8.4 GB) leaves room for more context, at some cost in quality.
  [Troubleshooting](troubleshooting.md#16-gb-and-32-gb-cards) has the context that fits each one.
- For images with Qwen3.8-27B, also download the vision projector (`mmproj-Qwen3.8-27B-BF16.gguf`) and pass it
  with `--mmproj` (Docker: `MMPROJ`).
- To check a file before you load it, run `g9-info MODEL.gguf`. It shows the architecture, whether the MTP head is
  there, and any matrix in a quant type Ruby can't run.

## Does it work on my GPU?

`ruby-gfx900` is built for **AMD Vega 10 (`gfx900`)**: Instinct MI25, Radeon Pro WX 9100, Radeon Vega Frontier Edition, and RX Vega 56 / 64. For `gfx906` (Instinct MI50 / MI60 / Radeon VII), use upstream [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906). Other AMD GPUs (RDNA, CDNA 1/2/3) and NVIDIA GPUs are not supported yet — use `llama.cpp`.

Results from WX 9100, Vega FE, and RX Vega 56 / 64 are welcome in
[Discussions (Hardware Report)](https://github.com/vega-bench/ruby-gfx900/discussions/new?category=show-and-tell).

## Can I use two or more GPUs?

Two, yes. Check exact per-card fit first with `g9-info MODEL.gguf --fit gpu` and your split env vars:
- **Row split (`-e G9_RSPLIT=0,1 -e G9_KV_HOST=1`):** recommended for **Qwen4-35B-A3B** on dual 16 GiB MI25 / WX 9100 (both cards work on every token, up to 196K+ host-KV context and 4 slots).
- **Row / Tensor split (`-e G9_RSPLIT=0,1,2,3` / `-e G9_TSPLIT=0,1,2,3`):** supports **2, 4, or 8 cards** for **NemoChonk-Nano-95B** (100% HBM2 on 4× MI25), **2 or 4 cards** for **Muse Glimmer 1.5 30B** (+ DFlash-2) and **Qwen3.8-27B**, and **2 cards** for **Qwen4-35B-A3B**.
- **Layer / Pipeline split (`-e G9_SPLIT=0,1,2` or `0,1,2,3`):** supports **2 to 8 arbitrary cards** (including **3-card** and mixed 16 GiB + 8 GiB rigs) with automatic balanced layer cuts; replies are byte-identical to one card.
- **Multi-card replicas (`--cards '0,1;2,3'`):** runs independent multi-GPU replicas behind one `g9-server` for parallel throughput.
See [multi-gpu.md](multi-gpu.md).

## Can it offload to system RAM?

No. The weights, the KV cache and the work buffers all stay on the GPU. Decoding reads every weight once a token,
and PCIe is far slower than the card's memory, so offloading would cost most of the speed. Ruby checks the model
fits before it loads and tells you what to change if it doesn't. If you need offload, llama.cpp has it.

## Which apps work with it?

Any app that speaks the OpenAI chat API. Point it at `http://127.0.0.1:8080/v1`.
[docs/clients.md](clients.md) has tested settings for Open WebUI, SillyTavern, pi and the OpenAI SDK, and lists the
parts of the API that aren't there.

## Will my fine-tune work?

Any GGUF of a Qwen3.8-27B or Inkling 2 Mini fine-tune should work, as long as it keeps the architecture and uses
quant types Ruby supports. `g9-info MODEL.gguf` checks both. Fine-tunes measured so far are in
[bench/README.md](../bench/README.md), for example Caveling 2 Mini and a Huihui Qwen3.8-27B Q4_K_M.

Qwen4-35B-A3B needs two 16 GB cards (`G9_RSPLIT=0,1`) or a 32 GB card; 7 of its UD quants are tested (see its page). [Qwen3.5 9B and
4B](../models/qwen3.5/README.md) work too. [Muse Glimmer 1.5 30B](muse-glimmer.md) supports text and still images on one or two cards. [NemoChonk](../models/nemochonk/README.md), [Nemotron Cascade-3](../models/nemotron-cascade3/README.md), and [Gemma 4 26B-A4B](../models/gemma4/README.md) are also supported. [Flint 40B](../models/flint/README.md) and
[Clef-2](../models/clef-2/README.md) are experimental. Other architectures are not supported.

## Docker or native?

Docker, unless you already have ROCm 6.3.4 installed natively. Official ROCm 6.4+ dropped gfx900; the prebuilt GHCR Docker image (`docker pull ghcr.io/vega-bench/ruby-gfx900:latest`) bundles ROCm 6.3.4, so the host only needs the stock Linux `amdgpu` kernel driver. Building from source tunes the CPU side for your own CPU and takes ~8 min for the kernels on 4 cores thanks to Wave 12's 51-unit `mv.hip` split.

Ruby is developed on Linux. Windows and WSL are untested.

## Why does going back to an earlier chat read the whole prompt again?

Ruby reuses the part of a prompt that the slot already holds: a follow-up turn in the same chat, or a regenerated
reply, starts where the shared part ends. A slot holds one conversation at a time, and a Qwen model's saved state
keeps its recurrent layers, so once another chat has used the slot the earlier chat is read again from the start.

Since 2.1, `--chat-resume MB` (Docker: `-e G9_CHAT_RESUME_MB=4096`) fixes that for Qwen models: when a slot moves to
another conversation, the one it leaves is kept in up to MB of host RAM, and going back to it restores it instead of
reading it again (a 12K-token Qwen4 chat: 13.4 s -> 0.9 s to the first word). Each kept chat costs host RAM (the
server logs how much, e.g. about 1.4 GB for a 16K-token Qwen3.8-27B chat); the oldest goes first when the budget is
full. `--sys-checkpoint` (`G9_SYS_CHECKPOINT=1`) helps new chats that share a long system prompt and tools.
`--base-cache MB` keeps those apart from the chats, on the disk too ([Base prompts](base-prompts.md)).
Chat resume is off with `G9_KV_HOST=1`, a two-card split and image prompts. On a layer split `G9_SPLIT_RESUME=1` turns it
on ([env.md](env.md)).

More slots also keep chats warm: `-e SLOTS=4` (or `--slots 4`), and a request goes to the slot whose conversation
matches it the longest. Each slot needs its own KV cache, so less context fits. A reply goes on while another slot
reads its prompt: on Qwen4 side by side (`G9_READ_CUS`), else in turns (`G9_DECODE_SHARE`, see [env.md](env.md)). MTP stays on while
one reply is being written; several at once use it or batched steps, whichever is faster.

## How were the numbers measured?

The headline results are rows in [bench/results.csv](../bench/results.csv): the date, the commit, the file, the power cap,
the KLD against llama.cpp, and a llama.cpp baseline on the same file. The 2.2.0 release checks are in [bench/2.2.0.md](../bench/2.2.0.md).
The README's tables are measured on the same cards and files.
[bench/README.md](../bench/README.md) lists the results and the method: an idle GPU, a cool-down, one warm-up run,
then two measured runs. [CONTRIBUTING.md](../CONTRIBUTING.md) has the full protocol.

The published speeds come from a cool card. A card that runs hot for a long time clocks down; see
[troubleshooting](troubleshooting.md#it-is-slower-than-expected).

## How does it compare with llama.cpp?

On Qwen4-35B-A3B (UD-Q4_K_XL, one MI50 32 GB) upstream Ruby 2.2.2 writes at 257 tok/s with MTP, 3.7×
llama.cpp, and 139 tok/s without, 2.0× (see [README.md](../README.md) for MI25 `gfx900` measurements). Ruby loads the same GGUF files. Every kernel has to pass a KLD check against a llama.cpp reference on the same file
before it ships, so the output should match llama.cpp's closely. The speed-ups are in
[bench/README.md](../bench/README.md).

Use llama.cpp for other models, other GPUs or CPU offload. Use `ruby-gfx900` for Qwen4-35B-A3B, Muse Glimmer 1.5 30B, NemoChonk, Nemotron Cascade-3, Gemma 4 26B-A4B, Qwen3.8-27B, Qwen3.5, or Inkling 2 Mini on single or dual AMD Vega 10 (`gfx900`) cards.
