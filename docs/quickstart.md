# Quickstart: your first model in 2 minutes

This gets `ruby-gfx900` answering on OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`, drop-in Claude Code), and Ollama APIs using the prebuilt GHCR Docker image — no host ROCm install or local compile required.

## 1. What you need

- An **AMD Vega 10 (`gfx900`)** GPU: Instinct MI25 (16 GiB), Radeon Pro WX 9100 (16 GiB), Radeon Vega Frontier Edition (16 GiB), or RX Vega 56 / 64 (8 GiB). Single-card and dual-card (`G9_RSPLIT=0,1`, `G9_TSPLIT=0,1`, `G9_SPLIT=1,0`) setups are supported.
- Linux with the stock `amdgpu` kernel driver and Docker. No ROCm install is needed on the host: the container bundles ROCm 6.3.4 (the last ROCm release with full `gfx900` support).

Check that the card is visible:

```bash
ls /dev/kfd && cat /sys/class/drm/card*/device/vendor   # /dev/kfd exists, 0x1002 = AMD
```

## 2. Get the image

```bash
docker pull ghcr.io/vega-bench/ruby-gfx900:latest
docker tag ghcr.io/vega-bench/ruby-gfx900:latest ruby
```

The prebuilt image runs on any x86-64 CPU with AVX. Prebuilt Linux `x86_64` ROCm 6.3.4 binary tarballs (`g9-server`, `g9-gen`, `g9-info`, `g9-kld`, `tune/`) are also attached to every [GitHub Release](https://github.com/vega-bench/ruby-gfx900/releases/latest).

To tune the CPU side for your own CPU (`-march=native`), build from source (~8 min cold kernel build on 4 cores thanks to the 51-unit `mv/*.hip` split):

```bash
git clone https://github.com/vega-bench/ruby-gfx900.git
cd ruby-gfx900
docker build -t ruby .
```

## 3. Download a model

**Shortcut:** `mkdir -p ~/models && docker run --rm --user $(id -u):$(id -g) -v ~/models:/models ruby pull qwen3.8-27b`
picks the best file for your cards, downloads it and prints the command for step 4 (`--user` keeps the files yours;
without `mkdir`, Docker creates `~/models` owned by root); `ruby serve` serves several models from one endpoint. See
[models.md](models.md). By hand:

Any Qwen3.8-27B GGUF works. Unsloth's UD-IQ3_XXS (11 GB) is the one most numbers in this repo use, it fits a
16 GB card, and it has the MTP head that makes decoding faster:

```bash
mkdir -p ~/models
curl -L -o ~/models/Qwen3.8-27B-UD-IQ3_XXS.gguf \
  https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ3_XXS.gguf
```

| Card(s) | Good starting file | Key flags & context that fits |
|---|---|---|
| 1× 8 GiB (Vega 56 / 64) | Qwen3.5 4B / 9B or small IQ2/Q4 | `KV=q8_0`; preview with `g9-info MODEL.gguf --fit gpu` |
| 1× 16 GiB (MI25 / WX 9100 / Vega FE) | Qwen3.8-27B `UD-IQ3_XXS` (11 GB) | `KV=q8_0` (~38K ctx; ~20K f16 KV; no 250 W unlock required) |
| 2× 16 GiB (2× MI25 / WX 9100) | **Qwen4-35B-A3B `UD-Q4_K_XL`** + 12-07 MTP head | `G9_RSPLIT=0,1 G9_KV_HOST=1 CTX=196608` (up to 4 slots) |
| 2× 16 GiB (2× MI25 / WX 9100) | **Muse Glimmer 1.5 30B `UD-Q4_K_XL`** + DFlash-2 | `G9_TSPLIT=0,1 CTX=196608` + `--dflash-file` (+ optional `--mmproj` GPU vision) |
| 2× 16 GiB (2× MI25 / WX 9100) | **Qwen3.8-27B `UD-Q6_K`** | `G9_TSPLIT=0,1` (~103K f16 KV / ~194K `q8_0` KV) |

Preview exact per-card fit before launching any model:

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) -v ~/models:/models:ro \
  -e G9_RSPLIT=0,1 -e G9_KV_HOST=1 --entrypoint g9-info ruby \
  /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --fit gpu
```

For Qwen4-35B-A3B, download both parts of the model into `~/models`, and also the MTP head file with Qwen's
2026-12-07 MTP update (873 MiB): Ruby finds it next to the model and drafts faster with it. Where to get it, and how
to check or build it: [mtp-head.md](mtp-head.md). Download it from
[Goldd1/Qwen4-35B-A3B-MTP-GGUF](https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF); `ruby pull qwen4` fetches it for you.

For eight agents on a smaller model, see [Qwen3.5 9B and 4B](../models/qwen3.5/README.md).

## 4. Run it

```bash
docker run --rm -it --name ruby \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models \
  -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf \
  ruby
```

Loading takes about a minute. It's ready when it prints `g9-server: ... on http://0.0.0.0:8080`. The warning
about listening with no API key refers to the inside of the container: with `-p 127.0.0.1:8080:8080` only this
machine can reach it.

Ruby checks the model fits before loading it and prints one line with the result, for example:

```
fit: weights 11.9 GB + buffers 3.8 GB + KV 36 KiB a token x 32768 tokens: 16.9 of 17.2 GB free (most that fits: --ctx 38912)
```

With no `CTX` set it uses a 32K context, or the most that fits if 32K doesn't. If the model can't fit at all,
it says so and suggests a smaller file.

## 5. Talk to it

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about old GPUs."}]}'
```

Point any OpenAI-compatible app at `http://127.0.0.1:8080/v1` (any API key works unless you set one).
[docs/clients.md](clients.md) has tested settings for Open WebUI, SillyTavern, pi and the OpenAI SDK.

## Settings

Set these with `-e NAME=value` on `docker run`:

| Variable | Default | What it does |
|---|---|---|
| `MODEL` | (required) | GGUF file name in the mounted `/models` folder |
| `CTX` | 32768, lowered to fit | Context length |
| `MTP` | auto | Draft depth. `0` disables it. With `auto`, a matching head file can set the depth. With a built-in head, Qwen4-35B-A3B defaults to 2 and Qwen3.8-27B to 3 (gap 2). Without a head, MTP stays off. [Head files and defaults](mtp-head.md) |
| `KV` | f16 | `q8_0` halves the KV cache: about twice the context and faster decoding in long chats. Recommended on 16 GB cards and for long chats |
| `MMPROJ` | none | Vision projector GGUF in `/models` (e.g. `mmproj-Qwen3.8-27B-BF16.gguf`) to accept images |
| `SLOTS` | 1 | Concurrent requests (`--slots`). Qwen4-35B-A3B, Qwen3.5 4B and 9B, Qwen3.8-27B and Inkling 2 Mini were tested with 8 slots. The server can schedule more slots than it decodes in one batch. A reply goes on, with MTP, while another slot reads its prompt; replies written at the same time share the GPU with MTP or in batched steps, whichever is faster. Agent frameworks: give each concurrent agent its own slot, or the agents evict each other's prompt cache and re-prefill it every step. Measure your own mix: [agent benchmark](agent-benchmark.md) |
| `PORT` | 8080 | Port inside the container |
| `API_KEY` | none | Require `Authorization: Bearer <key>`. Set one if the port is reachable from other machines. |
| `ALIAS` | file name | Model name shown on `/v1/models` |
| `ARGS` | none | Extra `g9-server` arguments |
| `G9_KV_HOST` | unset | Qwen4-35B-A3B: `1` keeps the KV cache in host RAM, for contexts bigger than VRAM holds (up to 1M; set `CTX` too). RAM needed: [Context and memory](../models/qwen4-35b-a3b/README.md#context-and-memory). Add `--ulimit memlock=-1` to `docker run` |

`GET /metrics` gives Prometheus metrics (token counts and speed, requests running and waiting, context, VRAM),
with llama-server's metric names, so dashboards made for llama.cpp work. With `API_KEY` set it needs the key.

To make it reachable from other machines on your network, publish `-p 8080:8080` instead of
`-p 127.0.0.1:8080:8080`, and set `API_KEY`.

## Upgrading

```bash
docker pull ghcr.io/vega-bench/ruby-gfx900:latest
```

If your command uses the local name `ruby`, repeat `docker tag ghcr.io/vega-bench/ruby-gfx900:latest ruby` first.
Recreate the container with the same settings. Each release is also tagged by number
(`ghcr.io/vega-bench/ruby-gfx900:latest`). [`ruby update`](utilities.md#update) can do the swap for you, and undo it.

From a clone: `git pull`, then `docker build -t ruby-gfx900 .` again. Models and settings stay as they are. Since 2.1.2, `G9_KV_HOST=1` and `G9_PLE_LOCK=1` need
`--ulimit memlock=-1` on `docker run`.

If you used `ruby pull qwen4` with 2.0.x, run it again once: it downloads only the new MTP head (0.9 GB) and updates the
entry in `ruby-models.json`, so `ruby serve` drafts with it. Files already there are not downloaded again.

## Troubleshooting

- **`no /dev/kfd`**: the `--device` flags are missing, or the host has no `amdgpu` driver loaded.
- **`hipErrorNoBinaryForGpu` or no device found**: the card isn't gfx906, or the `--group-add` flags are missing
  (the container user needs the `video` and `render` groups).
- **`out of GPU memory` or `does not fit`**: lower `CTX`, set `KV=q8_0`, or use a smaller file.
- Anything else: open a thread in [Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions) with the
  full log.
