# Models: `ruby pull`, `ruby list`, `ruby serve`

Ruby picks the quant and the settings for you. `ruby pull` looks at your `gfx900` (Vega 10) cards, picks the best tested file
of a model for them, downloads it from Hugging Face (resumable, sha256 checked) and prints the exact server
command. `ruby serve` then serves every model you pulled from one OpenAI-compatible endpoint, loading each one when
a request asks for it.

In the Docker image these are subcommands. Make an alias once:

```bash
mkdir -p ~/models
alias ruby="docker run --rm -it --user $(id -u):$(id -g) -v ~/models:/models ghcr.io/vega-bench/ruby-gfx900:latest"
```

`pull`, `list`, `add` and `remove` need no GPU access and no port: they read the cards from `/sys`. With `--user` the
files are yours, and `ruby list` works while a server holds port 8080. `ruby serve` needs the GPU flags and the port
(see [Serve several models](#serve-several-models)).

From a clone of this repo, `python3 scripts/ruby.py` does the same with `~/models` (or `--models-dir`).

## Local GGUF models (Muse Glimmer 1.5, NemoChonk, Flint 40B, Clef-2)

- **Muse Glimmer 1.5 30B** (dense 52-layer QAT INT4, `G9_TSPLIT=0,1` on dual 16 GiB `gfx900`): `ruby pull glimmer`, or mount the GGUF, optional DFlash-2 drafter (`--dflash-file`), and optional ViT-G/14 vision projector (`--mmproj`, GPU-accelerated by default via `G9_VISION_GPU=1`). Check per-card context fit with `G9_TSPLIT=0,1 g9-info Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --fit gpu --dflash-file dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`. `--slots N` (2 to 8) serves N requests at once, each with its own `--ctx` tokens: replies being written together share one pass over the weights, and one that is alone uses DFlash-2 and lookup drafts. Add `--slots N` to the `g9-info` line to see what fits.
- **NemoChonk-Nano-95B** (53.4 GB MoE, `G9_RSPLIT=0,1` on two 16 GiB cards, `0,1,2,3` on four): `ruby pull nemochonk`, or mount the GGUF (both parts) with `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` next to it. Text only, one request at a time. `G9_KV=rotor4` is the smallest KV cache and leaves the most VRAM for experts.
- **[Flint 40B](../models/flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](../models/clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

- **[NemoChonk Nano 95B-A7B](../models/nemochonk/README.md)** runs on 1–2× 16 GB MI25 cards (with host expert offload & HBM2 cache) or one 32 GB card, with its MTP head. Thanks to @akashskypatel for the engine in [#112](https://github.com/G0ldd1/ruby-gfx906/pull/112).
- **[Nemotron-Labs-Cascade-3 30B-A3B](../models/nemotron-cascade3/README.md)** runs on 2× 16 GB MI25 cards (pipeline split) or one 32 GB card. Thanks to @akashskypatel for the engine in [#111](https://github.com/G0ldd1/ruby-gfx906/pull/111).
- **[Gemma 4 26B-A4B](../models/gemma4/README.md)** runs one chat, text and pictures, with its MTP head (needs ~17–25 GB VRAM for UD-Q4_K_XL, or smaller quants on 16 GB cards). Thanks to @slvragon for the engine in [#144](https://github.com/G0ldd1/ruby-gfx906/pull/144).
- **[Flint 40B](../models/flint/README.md)** (experimental) runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](../models/clef-2/README.md)** (experimental) scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.

Use the linked commands (or the [README Quickstart](../README.md#quickstart-prebuilt-docker--rocm-634)) with local GGUFs. For a Glimmer, NemoChonk, Cascade-3 or Gemma 4 file of your own, use [`ruby add`](#see-what-you-have).

## Pull a model

```bash
ruby pull qwen4 --dry-run     # the plan: quant, layout, context, files, command; downloads nothing
ruby pull qwen4               # download and record it
```

For [Qwen3.5 9B and 4B](../models/qwen3.5/README.md), mount the GGUF directly. These models have no `ruby pull` alias yet.

Models: `qwen4` (Qwen4-35B-A3B), `qwen3.8-27b` (Qwen3.8-27B), `inkling` (Inkling 2 Mini), `glimmer` (Muse Glimmer 1.5 30B), `nemochonk` (NemoChonk-Nano-95B). What it picks:

| Cards | qwen4 | qwen3.8-27b | inkling |
|---|---|---|---|
| 1 x 16 GB | does not fit | UD-IQ3_XXS, q8_0 KV, context up to 32K | GSQ-RCO IQ3_S, context up to 32K |
| 1 x 32 GB | UD-Q4_K_XL, 128K context | UD-IQ3_XXS, 128K | UD-Q4_K_XL, 128K |
| 2 x 16 GB | UD-Q4_K_XL, row split, KV cache in system RAM (`G9_RSPLIT=0,1 G9_KV_HOST=1`), 192K | UD-IQ3_XXS on one card, q8_0 KV | GSQ-RCO IQ3_S on one card |
| 2 x 32 GB | UD-Q4_K_XL on one card, 128K | UD-IQ3_XXS on one card, 128K | UD-Q4_K_XL on one card, 128K |
| 3 x 16 GB | UD-Q4_K_XL, layer split (`G9_SPLIT=0,1,2`), 192K | as 2 x 16 GB | as 2 x 16 GB |
| 4 x 16 GB | two copies of the 2 x 16 GB plan (`G9_CARDS='0,1;2,3'`) | as 2 x 16 GB | as 2 x 16 GB |
| 8 x 16 GB | four copies (`G9_CARDS='0,1;2,3;4,5;6,7'`) | as 2 x 16 GB | as 2 x 16 GB |

| Cards | glimmer | nemochonk |
|---|---|---|
| 1 x 16 GB | does not fit | needs two cards or more |
| 1 x 32 GB | UD-Q4_K_XL, 192K | needs two cards or more |
| 2 x 16 GB, 3 x 16 GB | UD-Q4_K_XL, tensor split (`G9_TSPLIT=0,1`), 192K | UD-Q4_K_XL, row split (`G9_RSPLIT=0,1`), `rotor4` KV, 64K; about 30 GB of system RAM for the experts that do not fit |
| 2 x 32 GB | UD-Q4_K_XL on one card, 192K | UD-Q4_K_XL, row split, `rotor4` KV, 64K |
| 4 x 16 GB | two copies of the 2 x 16 GB plan | UD-Q4_K_XL over all four (`G9_RSPLIT=0,1,2,3`), every expert in VRAM, 192K |
| 8 x 16 GB | four copies | two copies of the 4 x 16 GB plan |

The plans for 3, 4 and 8 cards follow [multi-gpu.md](multi-gpu.md#3-to-8-cards) and have not been measured on that many cards yet, nor have
Glimmer and NemoChonk on 32 GB cards. Copies share one endpoint: each answers requests of its own. `ruby serve` gives a model two cards
at most, so there it runs the 2 x 16 GB plan; the command `ruby pull` prints uses every card.

These are the headline quants of the [README](../README.md#speed-on-the-mi50) tables: the fastest tested file that fits. On
two 32 GB cards a model that fits one card stays there (a layer split is slower), so the other card is free for a second model.
A mix of a 32 GB and a 16 GB card gets the 1 x 32 GB pick (NemoChonk: the 2 x 16 GB one). Qwen4 also needs about 12 GB of system RAM for its
per-layer embeddings (17 GB with the KV cache of the row split), and for the Qwen models and Glimmer the vision projector is downloaded too (`--no-vision` skips it).
For Qwen4-35B-A3B, `ruby pull` also fetches the separate MTP head, `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` (Qwen's
2026-12-07 MTP update, 0.9 GB, sha256 checked), into the same folder; g9-server loads it from there with `--mtp auto` (the image's default).
If the head can't be downloaded, the model is recorded without it and a warning says so; pull again later to add it. `--no-mtp-head` skips the download (a head already in the folder is still loaded;
`--mtp-file none` turns it off). It comes from [Goldd1/Qwen4-35B-A3B-MTP-GGUF](https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF);
`scripts/mtp-head.py build OUT --like MODEL` builds the same file from upstream ([mtp-head.md](mtp-head.md)). One head serves every Qwen4 quant.
Glimmer's DFlash-2 drafter and NemoChonk's MTP block are files of their own too and come with the pull (`--no-mtp-head` skips them).
"Up to 32K" means Ruby's fit check lowers the context to what fits the card.

Options: `--quant UD-IQ3_XXS` (another tested quant), `--ctx N`, `--kv q8_0`, `--name NAME` (the name to serve it
under), `--vram 16,16` (plan for other cards), `--offline` (never download; use what is in the folder), `--force`
(replace a different file of the same name). Gated repositories need `-e HF_TOKEN=...`; the token goes to Hugging
Face only, never to the download host it redirects to.

A download that stops resumes where it was on the next `ruby pull`. A file that fails its sha256 check is kept as
`NAME.bad` and nothing is recorded. Files already in the folder are checked once and not downloaded again.

## See what you have

```bash
ruby list
```

It shows the cards found, the models recorded in `~/models/ruby-models.json` (and whether they fit), other GGUF
files in the folder, and what `ruby pull` would pick for each model. A GGUF of your own (a fine-tune) can be served
too:

```bash
ruby add mymodel My-Finetune-Q4_K_M.gguf --ctx 32768      # also --mmproj, --kv, --slots, --mtp, --split, --cards, --draft, --env
ruby add myqwen4 My-Qwen4-Q4_K_M.gguf --arch qwen4 --cards 2 --ctx 196608     # the row split with the KV cache in system RAM
ruby add myglimmer My-Glimmer-Q4_K_XL.gguf --arch glimmer --draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
ruby add mynemo My-NemoChonk-00001-of-00002.gguf --arch nemochonk --ctx 65536
ruby remove mymodel                                        # forgets it; the files stay
```

`--arch` is read from the file name when it says `glimmer`, `nemochonk`, `qwen4` or `inkling`. Glimmer and NemoChonk are split over the
cards found (`--cards N` sets the number, `--vram 16,16` plans for others); `--split` is the split over two cards.

## Serve several models

```bash
docker run --rm -it --name ruby --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -v ~/models:/models ghcr.io/vega-bench/ruby-gfx900:latest serve
```

(`python3 scripts/ruby.py serve` from a clone, with `g9-server` on the `PATH` or `--server-bin`.)

One endpoint on port 8080 (`--port`), every recorded model under its name:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Hi"}]}'
```

- The request's `model` picks the model. The first request for a model starts its `g9-server` (on 127.0.0.1
  inside the container) and waits until it is ready. Streaming, tool calls, images and the other routes pass
  straight through; any request with a JSON `model` field is routed (OpenAI, Anthropic and Ollama style bodies,
  and `name:latest` works). `GET /api/tags` and `/api/version` answer from the list of recorded models, before any
  is loaded, so Ollama clients see every model.
- Ruby plans which models fit together from the measured VRAM numbers of each quant, card by card: on two 32 GB
  cards, Qwen4 on one card and Qwen3.8 on the other both stay loaded. When a model doesn't fit next to the loaded
  ones, the least recently used idle models are unloaded first, only as many as needed. A model that is answering
  a request is never unloaded; the new request waits.
- `GET /v1/models` lists every recorded model, with its state (`unloaded`, `loading`, `ready`, `failed`) under
  `ruby`. `GET /health` is the router's own health. `POST /ruby/load` and `POST /ruby/unload` with
  `{"model": NAME}` load or unload by hand; `GET /ruby/status` shows the cards and what is planned on each.
- `--preload qwen4` loads a model at start; `--idle-unload 30` unloads a model idle for 30 minutes.
- `-e API_KEY=...`: clients must send `Authorization: Bearer KEY` (or `x-api-key: KEY`).
- Each model's server log is `/tmp/ruby-serve/NAME.log` in the container (`RUBY_LOG_DIR`).

The printed commands mount the models folder you pulled into, keep the server on this machine (`127.0.0.1`), and pick
the card with `HIP_VISIBLE_DEVICES` when it is not GPU 0 (another AMD GPU in the machine, or a 16 GB card before a 32 GB
one). Switches, each `0` for 2.1.2's behaviour: `RUBY_DOCKER_CMD` (those printed commands), `RUBY_HIP_MAP` (card numbers
count every AMD GPU ROCm sees, in its order), `RUBY_MTP_AUTO` (pulled entries run `--mtp auto`, as the image does),
`RUBY_HEAD_OPTIONAL` (a failed MTP head download doesn't stop the pull), `RUBY_SERVE_OLLAMA` (`ruby serve` answers
`/api/tags` and `/api/version` itself).

Other settings: `RUBY_LOAD_TIMEOUT` (seconds a model may take to load, default 900), `RUBY_QUEUE_TIMEOUT` (seconds a
request waits for busy models to free a card, default 600), `RUBY_REQUEST_TIMEOUT` (seconds of silence from a model
before the request is dropped, default 3600), `RUBY_DEFAULT_MODEL` (the model for a request without one; default:
the only loaded one, else the first recorded), `RUBY_BACKEND_PORT` (first port of the per-model servers, default
39100). A model's own server settings (`G9_KV_HOST=1` and so on) go in its entry in `ruby-models.json` under `env`
(`ruby add ... --env G9_KV_HOST=1`). `G9_VRAM_LIMIT_GB` caps what the router plans on each card; it is not passed
to the model servers.

## Embeddings and reranking

`ruby pull qwen3-embedding` (Qwen3-Embedding-0.6B) and `ruby pull qwen3-reranker` (Qwen3-Reranker-0.6B), each
0.6 GB, record an embedding or reranker model (`type` `embed` / `rerank` in `ruby-models.json`; a file of your own:
`ruby add NAME FILE --type embed --embed-ctx 8192`). `ruby serve` runs each in its own `g9-server --embed FILE` /
`--rerank FILE` and routes by `model`:

- `POST /v1/embeddings` (OpenAI format) goes to an embedding model; `POST /v1/rerank` (also `/rerank`,
  `/reranking`, `/v1/reranking`; Jina or TEI bodies) to a reranker. Without `model`, the only one of that type.
- They load on first use and stay loaded beside the chat model when they fit (they need about 2 GB); they unload
  after `RUBY_EMBED_IDLE_MIN` idle minutes (default 15), or earlier when a chat model needs the room.
- No such model recorded: HTTP 501 `not_supported_error`. A chat model named on `/v1/embeddings`, or an embedding
  model on a chat route: HTTP 400. `GET /v1/models` marks them with `meta.kind` `embedding` / `rerank`.

`--ctx` on `ruby pull` / `ruby add` of these models is their `--embed-ctx` (the most tokens a text; default 8192,
capped at the model's training context).

The VRAM numbers are estimates from each quant's fit check (for the embedding and reranker models, from the file
size: not measured yet). `g9-server` still runs its own fit check on every load,
and a model that fails to load answers with the tail of its server log.
