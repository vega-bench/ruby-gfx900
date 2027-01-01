# Base prompts

An agent sends the same system prompt and tools with every new chat, often 10,000 tokens or more. `--base-cache MB` keeps them, so
that a new chat reads only its own words. Chats never push them out, only other base prompts do, the one unused longest first.

```sh
g9-server MODEL.gguf --base-cache 2048 --base-dir ~/ruby-base
```

Seconds to the first word of a new chat with a known prompt, after other clients had every slot (one MI50 at 200 W):

| Model | Prompt | without | from RAM | from the disk, after a restart |
|---|---:|---:|---:|---:|
| Muse Glimmer UD-Q4_K_XL, `G9_PCHUNK=2048` | 11,808 tokens | 40.8 | 0.69 | 0.83 |
| Qwen3.8-27B UD-IQ3_XXS, `--kv q8_0` | 3,477 tokens | 11.4 | 0.28 | 0.45 |
| Qwen4-35B-A3B UD-Q4_K_XL | 12,316 tokens | 5.4 | 0.20 | 0.42 |

It works with Qwen models and Muse Glimmer. The other engines can't copy a chat's tokens out of the card yet.

## Options

| Option | Default | What it does |
|---|---|---|
| `--base-cache MB` | 0 (off) | system RAM for base prompts. Turns `--sys-checkpoint` on |
| `--base-dir DIR` | none | also keeps them on the disk, so they outlive a restart. One server a directory |
| `--base-disk MB` | 8192 | the most the files take, at least as much as `--base-cache` |
| `--base-card MB` | 0 | also keeps a copy on the card, as large as in RAM. Saves about 0.2 s a chat. Not when a model is split over two cards |
| `--base-card-idle S` | 600 | the card's copy is freed after so many seconds without use (0: never) |
| `--base-ram-idle S` | 0 (never) | the same for system RAM, for prompts that are on the disk |

System prompts below 1,024 tokens are read again (`G9_BASE_MIN`). With `--cards A,B` each card has its own store and half of the budgets.

## Memory

By default it takes none of the card's memory: only system RAM, and the disk with `--base-dir`. A prompt takes the same number of bytes in each
place: a fixed part and a part for each token. Measured from the driver's own counters and the size of the files:

| Model and settings | Fixed | Each token | 5,000 tokens | 14,000 tokens |
|---|---:|---:|---:|---:|
| Muse Glimmer, default | 142 MiB | 13.0 KiB | 206 MiB | 320 MiB |
| Muse Glimmer, `G9_PCHUNK=2048` | 201 MiB | 13.0 KiB | 264 MiB | 379 MiB |
| Muse Glimmer, `--kv q8_0` | 97 MiB | 6.9 KiB | 131 MiB | 191 MiB |
| Qwen3.8-27B, f16 | 155 MiB | 68.0 KiB | 487 MiB | 1,085 MiB |
| Qwen3.8-27B, `--kv q8_0` | 155 MiB | 36.1 KiB | 332 MiB | 649 MiB |
| Qwen3.8-27B, `--kv tq4` | 155 MiB | 18.1 KiB | 243 MiB | 402 MiB |
| Qwen4-35B-A3B, f16 | 66 MiB | 25.4 KiB | 190 MiB | 414 MiB |
| Qwen4-35B-A3B, `--kv q8_0` | 66 MiB | 15.1 KiB | 140 MiB | 273 MiB |

- **16 GB cards:** leave `--base-card` at 0. Then the card keeps all its memory for the model and the context.
- **Little system RAM:** give `--base-cache` room for your largest prompt, and `--base-dir`. The other prompts come from the disk, about 0.2 s
  later. A prompt larger than `--base-cache` isn't kept. `--base-ram-idle 600` gives the RAM back between uses.
- The RAM is pinned for the card. Container limits (`--memory`, systemd's `MemoryMax`) don't count it, so leave room for it on the host.

## What to know

- A kept prompt is used only when the new one has the same tokens from the start to the end of the system prompt and tools. Clients
  need no setting and can't get each other's prompt by mistake. What changes from chat to chat, such as the time, belongs behind the system prompt.
- The files hold the prompts as token ids. The directory must belong to the user of the server and be closed to others (`chmod 700`),
  otherwise the server says so and keeps the prompts in RAM only.
- A file is used only by the same program with the same model, adapters, KV type and `G9_` settings, and only when its checksum is right. Others are deleted.
- As with `--sys-checkpoint`, the prompt is read in two parts, which can change the wording of a reply. From the cache or read whole, the reply is the same.
- Text prompts. Requests with an `X-Ruby-Session` don't use it: a client could learn from the time whether a prompt is known.
- Two cards: only Muse Glimmer (`G9_TSPLIT`). Qwen on two cards or with `G9_KV_HOST=1` reads the prompt again.

Checks: `g9-base-test` (a card, no model), `tests/base_prompt_server.py` (a model) and `tests/base_prompt_lora.py` (a Qwen model).
