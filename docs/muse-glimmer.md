# Muse Glimmer 1.5 30B

| File | Role |
| --- | --- |
| `Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | Required text model |
| `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | Optional projector for still images |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | Optional DFlash-2 drafter |

The model and projector are from [ggml-org](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF). The drafter is from [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF).

## Docker example

This example expects the three GGUFs in `~/models` and exposes the API on loopback. It starts at a 4,096-token context on a card with enough free VRAM.

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:2.2.5
docker run --pull=never --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models:ro \
  -e MODEL=Muse-Glimmer-1.5-30B-Q4_K_M.gguf -e CTX=4096 \
  -e MMPROJ=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  -e 'ARGS=--dflash-file /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf' \
  ghcr.io/g0ldd1/ruby-gfx906:2.2.5
```

In a second terminal, send a text request. The default API model ID is the GGUF basename.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-Q4_K_M.gguf","messages":[{"role":"user","content":"What causes the seasons?"}],"max_tokens":256,"enable_thinking":false}'
```

For image requests, use a base64 `data:` URL in an `image_url` content part. Glimmer accepts still images only, up to 16,384 pixels a side and 100 million pixels in all. Omit `MMPROJ` for text-only serving, and omit `ARGS` to leave out the drafter.

## Images on the GPU

The image encoder runs on the first card and takes about 4 GB there. If the card has no room for it, the log says so and
images go through the CPU. `-e G9_VISION_GPU=0` always uses the CPU, whose results can differ slightly. With a little less room, the encoder is copied to the card layer by layer for each image. An image that was sent before
isn't encoded again.

The CPU is slow at this. On my server one 448x448 picture took about 50 seconds, and a small test picture took 105 to 130 seconds. Sending the same
picture again is immediate, because it comes from the cache.

## Going back in a chat

Ruby keeps checkpoints of a chat in system RAM, up to 4 GB for all slots (`G9_CKPT_HOST_MB`). When you edit or regenerate an earlier message, it goes on from the last checkpoint
before the change and doesn't read the whole chat again. `--chat-resume MB` (Docker: `-e G9_CHAT_RESUME_MB=4096`) also keeps chats that lost
their slot to another one.

## New chats with the same system prompt

`--base-cache MB` keeps the system prompts of your agents, so that a new chat reads only its own words: [Base prompts](base-prompts.md).

## Runtime limits

- Ruby runs one chat at a time by default and queues concurrent requests. `--slots N` (up to 8) keeps N chats, each with
  its own KV cache of `--ctx` tokens, so memory for the cache grows with N. Chats that write at the same time share each
  decode pass, and a chat's reply is the one it would get alone. Files with Q8_0 attention, such as Q4_K_M, give each chat a pass in turn
  unless you set `G9_GL_BATCH_Q8_ATTN=1` on one card. The KV cache uses f16 unless you ask for `--kv f16-q8_0` or `--kv q8_0`
  (or `G9_KV`): smaller, and a little less exact. They work with several chats, chat resume and two cards.
- With several slots, a new chat that starts with the same tokens as a chat in another slot (one long system prompt for
  several agents, a conversation that forks) normally reads those tokens again. `G9_GL_PREFIX_SHARE` lets it copy them
  from the other slot's cache on the cards instead. It is off by default, because a copy shows: the reply starts sooner
  and its cache count (`timings.cache_n`, `cache_read_input_tokens`) includes the copied tokens, so a client can find out that another chat starts like its prompt. See
  [Sharing a prompt prefix between slots](#sharing-a-prompt-prefix-between-slots).
- On two cards, add `-e G9_TSPLIT=0,1` before the image name. These are visible HIP device indices. This splits the model tensors across both cards. The drafter stays on the first card.
- The selected layout must fit the model, KV cache and working buffers, plus the drafter if enabled. With `CTX` omitted, the server starts from 32,768 tokens and lowers the context to fit available VRAM. An explicit context that exceeds available VRAM produces a fit error.
- The entrypoint passes `MODEL` as the positional GGUF, `CTX` as `--ctx`, and `MMPROJ` as `--mmproj`. `--dflash-file` takes an explicit container path. DFlash-2 drafts up to 15 tokens per cycle by default. Set `MTP=0` to disable DFlash-2.
- ATEM renders chat and tool calls. A grammar holds the reply to them: a call names one of the request's tools and gives its required parameters (not checked for a tool with more than 6 of them), `tool_choice: required` ends in a call, and with `response_format` the answer is JSON of the schema. Reasoning stays free text. `response_format` together with tools is a 400.
- A parameter value that itself holds ATEM markup, such as `</atem:parameter>`, can't be written in the format. The grammar is then dropped for that reply and the call comes out cut off, not altered.
- A reply cut off by `max_tokens` can still end inside a call or inside the JSON.

## Thinking budget

`reasoning_budget_tokens` on a chat request, or `thinking.budget_tokens` on an Anthropic request, limits the reasoning tokens of a reply. At the limit Ruby adds a closing sentence and the model goes on to its answer or tool call. `reasoning_budget_message` replaces the sentence for one request.

The sentence counts towards `max_tokens`. When too few tokens are left for it and an answer, the reasoning goes on. With at least 128 output tokens available, a request's budget is also lowered where needed to leave room for the answer. Requests for log probabilities have no budget.

## Optional settings

Pass these with `-e` in Docker.

| Setting | Default | What it does |
|---|---|---|
| `G9_GL_DATE` | Today | The date in the system prompt, fixed when the server starts. Empty leaves it out |
| `G9_GL_SPEC` | 2 | Drafting: `0` none, `1` prompt lookup only, `2` lookup and DFlash-2 |
| `G9_GL_W4_DOT4` | 1 | The faster decode kernel. Same replies. `0` is the one from 2.2.2 |
| `G9_GL_W4_WAVES` | 4 | Waves a block of that kernel in passes of 6 to 16 columns. `8` is slower and gives the same bits |
| `G9_GL_REC` | 1 | The kernels that write the q8_1 activations also write `k_gl_w4`'s records. `0`: a pack launch before every product, as before. Same bits |
| `G9_GL_PF_SMT` | 1 | Prompt attention: the softmax works in place on scores laid out as the second GEMM reads them. `0`: the transpose, as before |
| `G9_GL_TRPAD` | 1 | Prompt attention: pads the scores and probabilities so that a column is not on one memory channel. Same bits. `0`: no padding |
| `G9_GL_W4_DISP` | 0 | `1`: the decode kernel is launched as the tree before 2.2 did on two MI50s: small matrices as twice as many half-size blocks, the weights asked for ahead by matrix and width, and up to 32 columns a launch (`G9_GL_W4_WIDE`, 16 to 32). Needs `G9_GL_W4_DOT4=1`. Replies can differ from the default's in the last bits of a sum (a different order), the same way for every width. `G9_GL_W4_P2=0` keeps the default order. Off by default |
| `G9_GL_GRAPH` | 0 | Decode and draft checks as captured HIP graphs, on one card. Same replies. Off until its speed is measured |
| `G9_GL_DRAFT_ADAPT` | 1 | With a DFlash-2 drafter: check only the drafts that are expected to pay for their time, and decode plainly for up to 4 passes, or 16 when several chats share the pass, when drafting clearly doesn't pay. Replies are the same. `0` checks every draft |
| `G9_GL_DRAFT_LEN` | 1 | With `G9_GL_DRAFT_ADAPT` and one chat in the pass: the drafter works out 3 to 15 drafts, by how many the last passes took. Replies are the same. `0` always works out all of them |
| `G9_GL_BATCH` | 1 with `--slots` above 1 | Chats that write at the same time share each decode pass. `0` gives each chat a pass in turn |
| `G9_DECODE_SHARE` | 0.35 | With several slots: the share of GPU time, 0 to 0.95, that writing chats keep while another chat's prompt is read |
| `G9_GL_CKPT_BG` | 1 | With one slot on one card: a chat's checkpoint goes to system RAM in the background, over a copy on the card as large as one checkpoint (the log names its size). Replies are the same. `0`: each request waits for the copy |
| `G9_GL_SLOT_KEEP` | 50 | A new request takes over a slot's chat when it keeps at least this percentage of that slot's tokens. `0` always takes the slot with the longest shared start |
| `G9_GL_CKPT_FORK` | 1 | New chats with the same long start, such as a system prompt: the second one reads it again and leaves a checkpoint where it parts from the first, and the ones after it start there. `0` keeps none |
| `G9_GL_PREFIX_SHARE` | off | With several slots: copy a prompt prefix from another slot's cache instead of reading it again. `session`: only between requests of one [`X-Ruby-Session`](prompt-cache.md); a request without one shares with nobody. `all`: also between all requests without a session, for a server whose clients may see each other's prompts. Any other value is off |
| `G9_GL_PREFIX_SHARE_MIN` | 512 | The fewest tokens a copy must save. Below that the tokens are read |
| `G9_GL_DRAFT_CARRY` | 1 | With several chats writing: a chat whose drafter is paused reuses its last DFlash-2 draft for more drafts |
| `G9_GL_PF_PIPE` | 0 (off) | Two cards only (`G9_TSPLIT`): prompts of at least this many tokens are read as a pipeline, the first card running the lower half of the layers of each piece while the second runs the upper half of the piece before. Faster for long prompts, and the result is the same. Each card then also holds the other card's half of its layers, about 4.8 GB more on each for the UD-Q4_K_XL file, loaded at the first long prompt. Without that room the server says so and reads prompts as before |
| `G9_GL_PF_PIPE_KEEP_MB` | 1024 | VRAM, in MiB, that must stay free on each card after the pipeline's extra weights are loaded |
| `G9_GL_PF_TS16` | 0 (off) | Two cards only (`G9_TSPLIT`): while a prompt is read, the partial sums the cards exchange cross as fp16 instead of fp32, which halves the bytes on the link. A reply can differ from the default path's by that rounding. Decode is unchanged |
| `G9_GL_TS_OVERLAP` | 0 (off) | Needs `G9_GL_PF_TS16=1` and exchange buffers in host memory: 1 to 16 cuts each exchanged block into that many pieces, so a card sends its next piece while it adds the peer's last one. Same bits as `G9_GL_PF_TS16=1` alone |
| `G9_TOOL_GRAMMAR` | 1 | `0`: tool calls without a grammar, so `tool_choice: required` isn't enforced. `response_format` keeps its grammar |
| `G9_THINK_ROOM` | Unset | Unset: a request's own thinking budget holds. `1`: every reply also keeps room for the answer, closing the reasoning at three quarters of the output tokens, or earlier on short replies. `0`: no budgets. On Qwen, a request's budget needs `1` |
| `G9_THINK_WRAP` | A short sentence | The sentence that closes the reasoning at its budget |
| `G9_GL_IMAGE_MAX_TOKENS` | 1024 | Most tokens for one image, 16 to 4096. Fewer is faster and less detailed |
| `G9_GL_VTHREADS` | Automatic | CPU threads for the image encoder |
| `G9_GL_VCACHE_MB` | 1024 | System RAM, in MiB, for encoded images, so a repeated image isn't encoded again |
| `G9_DFL_COMPACT` | 1 | Compact DFlash-2 body and head, packing only the drafted rows |
| `G9_GL_IQ2_ROW` | 0 | `1`: another memory layout for the medium IQ2_S and IQ2_XS matrices. Replies can be worded differently |
| `G9_GL_IQ3_LM_V4` | 0 | `1`: another memory layout for a large IQ3_S output head, which saves some VRAM. Replies can be worded differently |
| `G9_GL_ATTN_V2` | 0 | `1`: other attention kernels for writing, meant for long contexts, with one chat or several. It needs the F16 KV cache and turns `G9_GL_GRAPH` off. Replies can be worded differently. On one MI50 with one chat I measured little or no gain: 31.0 tok/s instead of 30.3 at 5K tokens, and the same speed at 15K |
| `G9_GL_TS_LM` | 0 | Two cards only (`G9_TSPLIT`): `1` splits the output head (`output.weight`) across both cards instead of keeping it on card 0. Same replies, bit for bit. Frees half of the output head on card 0 and halves its compute time |
| `G9_DFL_TS` | 0 | Two cards only (`G9_TSPLIT` with `G9_GL_TS_LM=1`): `1` splits the DFlash-2 drafter's weights, rings and draft pass across both cards instead of keeping the drafter on card 0. Frees roughly half of the drafter's VRAM on card 0 and speeds up drafting |
| `G9_GL_NCH` | 128 (256 on two cards) | Most pieces a token's attention is split into. With `G9_GL_ATTN_V2=1` it is 128 on two cards too |

### Image encoder on the GPU

The image encoder runs on the first card by default.

| Setting | Default | What it does |
|---|---|---|
| `G9_VISION_GPU` | 1 | `0` runs the image encoder on the CPU. If the card has no room, the server says so and uses the CPU |
| `G9_VISION_DUAL` | 0 | `1` shares larger images between the two cards of `G9_TSPLIT=a,b`. Not with `G9_VISION_GPU=0` |
| `G9_VISION_RESIDENT` | Automatic | `1` keeps the encoder's weights in VRAM (3.9 GB), `0` streams them for every image |
| `G9_VISION_SPARE_MB` | 1024 | VRAM, in MiB, to leave free when choosing whether to keep the weights in VRAM |
| `G9_VISION_PROF` | 0 | `1` logs where each image's encoding time went. This slows encoding a little |

With `G9_VISION_DUAL=1`, each card encodes about half of the image and the cards swap keys and values before every global attention layer. They copy directly between cards when both can reach each other's memory, and through system RAM otherwise or with `G9_RS_P2P=0`. Images under 1,024 patches (about 256 image tokens) stay on the first card. So does everything if the second card has no room; the startup log says which cards are in use.

```bash
-e G9_TSPLIT=0,1 -e G9_VISION_DUAL=1
```

On two MI25 cards, an 896x896 image took 1.54 s instead of 2.81 s on one.

The context fit doesn't reserve VRAM for the encoder. If it ends up on the CPU, or on one card, lower `CTX`.

`--dflash-n-max N` in `ARGS` sets the most DFlash-2 drafts a cycle, from 1 to 15.

## Sharing a prompt prefix between slots

`G9_GL_PREFIX_SHARE=session` or `all`, with `--slots` above 1. Off by default.

What it does: a request whose prompt starts as the chat in another slot does takes that start from the other slot. The
K and V rows are copied on the cards, slot to slot, in one turn between two passes, also while the other slot is reading
or writing. The copy covers text up to the prompt's first image and never the prompt's last token. It is made only when
it saves `G9_GL_PREFIX_SHARE_MIN` tokens over what the request's own slot and the chat-resume archive already hold.

Who shares with whom:

| Value | A request may copy from |
|---|---|
| off (default) | no other slot |
| `session` | a slot that holds a chat of its own session. A request without a session copies from nobody, and nobody copies from it |
| `all` | the same, and requests without a session copy from each other's slots. Every such client can then learn, from reply time and the cache count, whether another one's chat starts like its own prompt. Use it for one person or one trusted group only |

A session is the one of [Session-scoped prompt reuse](prompt-cache.md): the `X-Ruby-Session` header with server
authentication, together with `prompt_cache_key` when it is sent, until `prompt_cache_reset`. Only the APIs named there
read the header; requests through the others have no session.

A slot that a request may not copy from is not looked at: not its tokens, its length or its checkpoints. Whether a copy is
made and how long that takes depend only on the slots the request may copy from. The server's log names the slot and the
number of tokens of a copy, never text.

This setting adds no sharing to what a slot already does for the next request that takes it (prefix reuse, checkpoints,
`--chat-resume`).

What the copy is: the copied rows are the other slot's rows, byte for byte. The sliding-window layers keep only a
window, so the state at the end of the prefix comes from the other slot's window when that still reaches back to the
prefix, and otherwise from the other slot's longest checkpoint inside it (the end of an earlier prompt, or the end of
the system prompt with `--sys-checkpoint`); without one the prompt is read as before. It needs checkpoints
(`G9_GL_CKPT` not 0). The drafter's context is copied along.

The copy ends where one of the other slot's read passes ended, so a prefix that slot read as a prompt gives the same greedy
reply as reading it again. A prefix that includes its reply can give another wording, as when a slot reuses its own.

`g9-gen --check-copy` copies a prefix from one sequence to another and compares the rows and the logits that follow.

Thanks to Bryan Smith ([@brabsmit](https://github.com/brabsmit)) for the Glimmer engine and tensor split (#60), DFlash-2 (#61), ATEM chat (#62), CPU vision support (#63), accuracy tests (#89), checkpoints and chat resume (#90), images on the GPU (#91, #106), and tool call and lookup fixes (#98, #99). Thanks to [@randomdreft](https://github.com/randomdreft) for the faster kernel (#100), adaptive drafts (#101), several chats at once (#102) and the two-card prompt pipeline (#103).
