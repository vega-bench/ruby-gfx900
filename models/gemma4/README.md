# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/5dd96eb166059660ed1ee413/WtA3YYitedOr9n02eHfJe.png" alt="Google" width="20" height="20" align="absmiddle"> Gemma 4 26B-A4B

One MI50 at 150 W, unsloth's UD-Q4_K_XL, all measured on the same evening. tok/s:

| | Ruby | llama.cpp | llama.cpp for MI50 (furnace) |
|---|---|---|---|
| **Writing, MTP head** (six prompts, total) | **216.4** | 135.0 | 117.6 |
| prose | 156.1 | 101.4 | 88.5 |
| code | 191.5 | 128.9 | 109.5 |
| rewriting a text | 282.8 | 148.9 | 129.8 |
| maths | 229.9 | 148.0 | 128.3 |
| tool call | 156.0 | 111.5 | 99.1 |
| JSON | 213.5 | 130.3 | 116.4 |
| **Writing, no head** (six prompts, total) | **118.9** | 80.8 | 79.7 |
| **Reading** about 512 tokens | **1,543** | 1,319 | 1,398 |
| **Reading** about 8,192 tokens | **1,933** | 1,153 | 1,206 |
| **Reading** 102,800 tokens | **886** | | 582 |
| **Reading** 255,112 tokens | **471** | | 311 |

Reading 512 and 8,192 tokens: Ruby's is five requests to a warm server (518 and 8,358 tokens), the other two are `llama-bench` pp512 and pp8192
with `-ub 512`, five runs. Both long prompts hide three codes, and Ruby and furnace find all three.

## Run it

Download `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` and `mtp-gemma-4-26B-A4B-it.gguf` from
[unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) into one folder.

```bash
build/bin/g9-server ./gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 8080 --ctx 131072
# with pictures
build/bin/g9-server ./gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --mmproj ./mmproj-F16.gguf --host 127.0.0.1 --port 8080 --ctx 131072
```

The head beside the model is found by itself: up to 5 drafts a cycle, and a chain stops at a draft that leads the second choice by less than
2. Where the reply repeats an earlier stretch of the chat (a file being edited, a tool result), the next 7 tokens are drafted from there
instead, at no cost. How far the head goes is learnt as the reply is written: one or two drafts in prose, all of them in
code. `--mtp N` (1 to 7) is the most it may draft, `--mtp-gap X` the lead a draft needs, `--mtp 0` turns all drafts off. The model's authors suggest `temperature` 1.0, `top_k` 64 and `top_p` 0.95.

[`ruby plan`](../../docs/planning.md) and `g9-info MODEL.gguf --fit` show the context that fits before you load it. The whole 262,144 tokens take
about 25 GB with the head.

## Files tried

| File | Size | Context that fits | VRAM at 262,144 tokens | Writing without the head | Prose and code with it |
|---|---|---|---|---|---|
| UD-Q4_K_XL | 17.0 GB | 262,144 | 22.9 GiB | 125 tok/s | 144 and 231 |
| UD-Q6_K_XL | 23.3 GB | 262,144 | 28.8 GiB | 92 tok/s | 105 and 148 |

`g9-gen`, 300 tokens, greedy, one MI50 at 150 W. The 6-bit file reads 40 % more bytes a token and writes 26 to 36 % slower, so the 4-bit one
is the one measured everywhere else on this page. Q8_0 (26.9 GB) was not tried: it leaves no room for the whole context.

## What works

- Chat, thinking, tool calls and JSON schemas, through every API Ruby has.
- Pictures, with `--mmproj` and the model's `mmproj-F16.gguf` (1.2 GB): several in a message, and a chat about them goes on without reading
  them again. The encoder runs on the card when there is room (0.2 to 0.35 s a picture; about a minute on the CPU), `G9_VISION_GPU=0` puts
  it on the CPU.
- The model's whole context, 262,144 tokens, on one 32 GB card: 24.6 GB with the MTP head, 25.9 GB with the vision encoder on the card too.
- The next turn of a chat reads the last reply and the new message, no more: the server keeps a checkpoint where the reply starts. Ten short
  messages after a text of 3,300 tokens waited 1.5 s in all, against 2.3 s with the checkpoints the other one-chat engines use.
- Replies are the same with and without the MTP head at temperature 0, and for the same seed.
- One request runs at a time. Others wait their turn.
- Fine-tunes of the 26B-A4B, with gate and up experts in one tensor or two.

## Limits

- One 32 GB card, one slot, f16 KV cache. It can't be split over two cards.
- Without `--mmproj` a picture is refused with an error. No audio or video. A picture takes at most 1,024 rows (mtmd's default is 280).
- The 26B-A4B only. E2B and E4B (per-layer embeddings) and the dense 12B and 31B are refused when the file is opened.
- A reply can be worded differently when the chat goes on from the kept state than when the whole chat is read again: large and small prompt
  batches round differently.
- Short prompts are read slower: 343 tok/s at 26 tokens, 485 at 39, 947 at 100 (75, 81 and 106 ms), as a batched pass has a fixed cost.

## How it works

`src/models/gemma4/gemma4.hip`. The reference is llama.cpp's `gemma4.cpp`.

- **Sliding layers** (25 of 30) keep a ring of the 1,024-token window and 64 spare rows. It is the state a checkpoint copies, 223 MB at any context.
  Only the 5 global layers grow with the context, 21.25 KiB a token.
- **A decode step** is about 15 launches a layer in one graph. The kernels that work on whole rows (norms, residuals, the experts' sum, the next
  layer's q8_1 input) hold a row in registers from the first load to the last store.
- **Small kernels are latency-bound.** A wave runs an instruction in about 6 ns whatever the rest of the card does, and a launch costs about
  2 us. So the row kernels take a block a slice of 256 values: each block works out the row's sums and packs only its slice (writing
  without the head went from 110 to 119 tok/s). A prompt pass keeps a block a row: its rows fill the card anyway. Lanes trade values by DPP inside 16 lanes and by `v_readlane` beyond: `__shfl_xor` waits 45 ns for the block's LDS unit. Loads
  that follow each other wait about a microsecond each, so the router's eight scales come in one.
- **Decode attention** reads each key once for the 2 or 8 q heads that share it, 64 keys at a time: a lane a key for the scores, then a lane two
  values of every 128 for the sums. Pieces are cut by the position alone, so a check of several tokens has decode's bits in every column.
- **Prompt passes** are 1,024 tokens. Attention is two batched fp16 GEMMs a layer, a kv head a batch; sliding layers go in bands of 256 tokens, each with
  the keys it can see. Experts are sorted and go through the MMQ items. `ffn_down_exps` is Q5_1 in unsloth's file, for which there was no such
  kernel: `k_g4_q51_items` is one.
- **The MTP head** (`gemma4-assistant`, four layers) has no cache of its own. It reads the K and V of the model's last sliding and last global
  layer, from the same position for every draft of a chain.

- **Drafts from the text** use `SuffixIndex` (`src/core/suffix_ctl.h`): a match of 10 tokens to start with, 6 to 32 as they are kept or turned down.
- **Top-k** above 2 takes the 8 best of each of 64 interleaved blocks and sorts those by counting. When a block might have had a ninth, it falls
  back to K rounds, so the result is always exact.

- **Pictures** enter as the projector's rows, one position each and without a token's scale, in one pass of their own. As llama.cpp
  reads this model's pictures, every row sees the whole picture in the sliding layers and only the rows before it in the global ones.

## Quality

16 chunks of 512 tokens against upstream llama.cpp with `-ub 1`, on the same file:

| | Mean KLD | Same top token |
|---|---|---|
| llama.cpp with `-ub 512` | 0.354 ± 0.025 | 85.3 % |
| Ruby, decode | 0.317 ± 0.021 | 85.9 % |
| Ruby, prompt passes | 0.373 ± 0.025 | 85.2 % |

The usual gate (0.01) does not fit this model: on this text llama.cpp is that far from itself when only the batch size changes. Ruby stays at that
noise.

Pictures, against llama.cpp with the same `mmproj-F16.gguf`: the log-probabilities of the five likeliest first tokens of the reply, three
pictures made for the test (shapes, a line of text, a bar chart).

| Picture | Ruby | llama.cpp |
|---|---|---|
| shapes | Green 0.00, green -10.82, " Green" -18.75 | Green 0.00, green -10.85, " Green" -18.30 |
| text | 3 0.00, $ -18.88, " " -19.95 | 3 0.00, $ -18.81, " " -20.14 |
| chart | Thu 0.00, thu -15.39, Thursday -16.51 | Thu 0.00, thu -15.18, Thursday -16.01 |

The replies to five questions about them were the same word for word. `tests/gemma4_images.py PORT` checks a server with `--mmproj`.

`build/bin/g9-gemma4-test MODEL.gguf` checks the engine against itself, bit for bit: prompts in passes of 16 against one token at a time (past the
window, and past where the ring wraps), a checkpoint put back, checks of 2, 5 and 8 tokens and what `keep` leaves, and top-k against a sort of the logits. With `TEXT N` it compares the
batched passes with the decode kernels after N tokens.
