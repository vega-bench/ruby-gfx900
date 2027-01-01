# The `ruby` commands

Commands that help you choose a model, set up a server, connect an app and see how it is doing. They need only Python, use no GPU,
and send nothing anywhere except to the server you name.

| Command | What it does | What it changes |
|---|---|---|
| [`ruby catalog`](#catalog) | the tested models: quants, sizes, what fits which cards | nothing |
| [`ruby inspect`](#inspect) | what a GGUF is, whether Ruby runs it, the most context that fits | nothing |
| [`ruby configure`](#configure) | picks layout, context, KV cache and MTP for your cards; prints the server command | only with `--save` or `--write` |
| [`ruby doctor`](#doctor) | checks the machine, the models folder and a running server, and says what to change | only with `--fix`: `ruby-models.json` |
| [`ruby client`](#client) | sets up pi, opencode, Codex, Claude Code or Hermes for a server | that app's config file |
| [`ruby bench`](#bench) | a short speed test of a running server, ready to paste into a discussion | takes a slot: a chat kept there is read again |
| [`ruby top`](#top) | slots, speeds, VRAM and temperature in the terminal | nothing |
| [`ruby transcript`](#transcript) | keeps a chat's messages in a file, and has a server read them again | its own folder |
| [`ruby profile`](#profile) | shares a model's settings as a small data file | only with `import`: `ruby-models.json` |
| [`ruby library`](planning.md#model-library) | the models you have, missing parts, and what a download would add | only with `register`: `ruby-models.json` |
| [`ruby compare`](planning.md#compare-before-applying) | two sets of settings side by side | only with `--apply`: `ruby-models.json` |
| [`ruby update`](#update) | moves a Docker container to another Ruby image, or back | only with `--apply`: that container |

`ruby plan` does the memory sums of `configure` from JSON, [for scripts](planning.md#json-contract). `ruby --version` prints the version.

`pull`, `list`, `add`, `remove` and `serve` are in [models.md](models.md).

## How to run them

From a checkout, with `python3 scripts/ruby.py` in place of `ruby`:

```bash
python3 scripts/ruby.py inspect ~/models/Qwen3.8-27B-UD-IQ3_XXS.gguf
```

In Docker, make the `ruby` alias from [models.md](models.md) once, then:

```bash
ruby inspect Qwen3.8-27B-UD-IQ3_XXS.gguf
```

- `doctor`, `client`, `bench` and `top` talk to a server. In Docker, add `--network host` to the alias so they can reach it.
- Run `client` and `transcript` from a checkout. They write into your home folder, and a container's home folder is gone afterwards.

### Options they share

| Option | Used by | Meaning |
|---|---|---|
| `--url URL` | `doctor`, `client`, `bench`, `top`, `transcript` | The server. Default: `$RUBY_URL`, else `http://127.0.0.1:8080` |
| `--key-env NAME` | the same | The environment variable that holds the server's API key. Default: `RUBY_API_KEY`. You give the variable's name, never the key |
| `--models-dir DIR` | `catalog`, `inspect`, `configure`, `doctor`, `profile` | The models folder. Default: `$RUBY_MODELS`, `/models`, then `~/models` |
| `--registry FILE` | `inspect`, `configure`, `doctor`, `profile` | The model list. Default: `ruby-models.json` in the models folder |
| `--vram 32`, `--vram 16,16`, `--vram 2x32` | the same | Plan for these cards, in GB, instead of the ones in this machine |
| `--yes` | every command that asks | Answers yes |
| `--json` | `catalog`, `inspect`, `doctor`, `transcript show` | Output for a script |

Before a file is replaced, it is copied to `FILE.ruby-backup-DATE`.

## From nothing to a working agent

```bash
ruby pull qwen4                                   # download the file that suits your cards
ruby configure qwen4 --slots 2 --save qwen4       # two requests at once, recorded for ruby serve
ruby doctor                                       # anything wrong before I start?
```

Start the server with `ruby serve`, or with the command that `configure` printed. Then, in a second terminal:

```bash
ruby doctor --url http://127.0.0.1:8080           # and now that it runs?
ruby client codex --url http://127.0.0.1:8080     # point Codex at it
ruby top                                          # watch it work
```

## catalog

`ruby catalog` lists the models with a `ruby pull` name. `ruby catalog NAME` shows one model's quants, their sizes and which cards each fits.

```
$ ruby catalog
NAME             MODEL                  TYPE    QUANTS                     MTP              IMAGES
qwen4            Qwen4-35B-A3B          chat    UD-IQ2_M to UD-Q5_K_XL (7) head file        yes
qwen3.8-27b      Qwen3.8-27B            chat    UD-IQ3_XXS to UD-Q4_K_M (2) built in         yes
...
```

Models that run from a local file only, such as [Muse Glimmer](muse-glimmer.md), [Qwen3.5](../models/qwen3.5/README.md),
[NemoChonk](../models/nemochonk/README.md), [Nemotron Cascade-3](../models/nemotron-cascade3/README.md), [Gemma 4](../models/gemma4/README.md), [Flint](../models/flint/README.md) and [Clef-2](../models/clef-2/README.md), aren't in this list. The speeds are the 2.2.2
ones from the [README](../README.md#models). A `-` means I have no such figure for that file.

## inspect

Reads the header of a GGUF and says what it is, whether Ruby runs it and how much context fits. It doesn't load the model.

```
$ ruby inspect Qwen3.8-27B-UD-IQ3_XXS.gguf --vram 16,16
Qwen3.8-27B-UD-IQ3_XXS.gguf: a chat model of a kind Ruby runs
  qwen35 (Qwen3.8-27B), 10.9 GB, 866 tensors, GGUF v3
  ...
                       MTP         f16 KV       q8_0 KV   weights + buffers a card
    one 16 GB card     on             18K           34K   11.9 + 3.8 GB
    one 16 GB card     off            24K           46K   11.6 + 3.8 GB
    two 16 GB cards    on            221K          256K   6.5 + 3.0 GB, second from layer 36
```

The table uses the same fit formula as the server, so it is what you get when the server starts on an idle card. `--slots N` plans for N
requests at once, each with the full context. The file can be a path, or the name of a model you recorded.

## configure

Works out one good way to run a model on your cards and prints the command, for Docker and for a native build.

```bash
ruby configure Qwen3.8-27B-UD-IQ3_XXS.gguf                # for the cards here
ruby configure Qwen3.8-27B-UD-IQ3_XXS.gguf --vram 16      # for another machine
ruby configure qwen4 --slots 2 --save qwen4-agents        # two requests at once, for ruby serve
```

```
$ ruby configure Qwen3.8-27B-UD-IQ3_XXS.gguf --vram 16
GPUs: 1 gfx906 card: card 0 16 GB (given)
Qwen3.8-27B-UD-IQ3_XXS.gguf
  layout: one card (card 0)
  context: 34K tokens, q8_0 KV cache (most that fits this way: 34K)
  MTP: on (built-in head)
  q8_0 because an f16 cache would hold less than that; --kv f16 keeps f16
  card 0: 17.0 GB of 17.0 GB free: weights 11.9, buffers 3.8, KV 1.3

Server (Docker):
  docker run --rm -it --device=/dev/kfd ... -e CTX=34816 -e KV=q8_0 -e MTP=auto ...
```

**How it chooses.** Without `--ctx` it aims for 131,072 tokens, or what the model was trained for if that is less. It tries one card before
a layer split over two, and an f16 cache before q8_0. If nothing reaches the goal, it takes the first way that holds 32K, and otherwise the longest.

| Option | Meaning |
|---|---|
| `--ctx N` | This context |
| `--slots N` | Requests at once, each with the full context |
| `--kv f16`, `--kv q8_0` | This KV cache |
| `--one-card`, `--split` | Only one card, or only a layer split over two |
| `--no-mtp` | Without speculative decoding |
| `--mmproj FILE`, `--no-vision` | Another vision projector, or none. Default: the model's own when it is in the folder |
| `--free-now` | Plan with the VRAM that is free right now, not with idle cards |
| `--name NAME` | The model name in the printed command |
| `--save NAME` | Record it in `ruby-models.json`, for `ruby serve` |
| `--write FILE.sh` | Write the Docker command to a script |

It doesn't plan the row split (`G9_RSPLIT`), the tensor split (`G9_TSPLIT`), the 4-bit KV cache or a LoRA adapter. Add those to the command
yourself: [two GPUs](multi-gpu.md), [settings](env.md), [adapters](adapters.md).

## doctor

Run this first when something is wrong. It prints one line for each check, with what to change.

| Part | What it checks |
|---|---|
| Machine | `/dev/kfd` and its permissions, the cards found, power cap, temperature, how much VRAM the PCIe bus can see, and any `G9_*` variables set in your shell |
| Models folder | Free space, leftover downloads, a readable `ruby-models.json`, missing files, and whether every recorded model still fits with its settings |
| Server | Whether it answers, its version and settings, failed and waiting requests, VRAM left, throttling, and known messages in its log |

```bash
ruby doctor                                                  # everything here
ruby doctor --server-only --url http://192.168.1.20:8080     # a server on another machine
ruby doctor --fix                                            # offer the safe repairs
```

- `--fix` only touches `ruby-models.json`, and asks first. It can lower a context that no longer fits, record a model's real VRAM need, and
  drop a projector or MTP head that is missing.
- The exit code is 1 when a check failed, so you can use it in a script.

## client

Points a coding agent at your server. It asks the server for the model's name and context, shows the change, and writes after you agree.

```bash
ruby client pi --url http://192.168.1.20:8080 --dry-run      # show the change only
ruby client claude-code --url http://127.0.0.1:8080
```

| App | File it writes | How to start the app |
|---|---|---|
| `pi` | `~/.pi/agent/models.json` (adds a provider) | `pi --provider ruby --model NAME` |
| `opencode` | `~/.config/opencode/opencode.json` (adds a provider) | `opencode --model ruby/NAME` |
| `codex` | `~/.codex/ruby.config.toml` (a file of its own) | `codex --profile ruby` |
| `claude-code` | `~/.claude/ruby-settings.json` (a file of its own) | `claude --settings ~/.claude/ruby-settings.json` |
| `hermes` | `~/.hermes/config.yaml` | `hermes` |

- **Keys.** Your logins and keys are never read or written into a file. If the server wants a key, put it in an environment variable and name it:
  `--key-env RUBY_KEY`. The config then refers to the variable.
- **Claude Code with a key.** Start it exactly as the command prints: `ANTHROPIC_AUTH_TOKEN="$RUBY_KEY" claude --settings ...`. Without
  that variable, Claude Code would send your own account's token to the server.
- **Your normal setup.** Codex and Claude Code get a separate file, so plain `codex` and `claude` still work as before.
- **Files it won't rewrite.** A JSON file with comments, and a Hermes YAML file that is already there. For Hermes it prints the commands to run instead.
- **Context.** Hermes needs 64,000 tokens or more. Claude Code compacts at 100,000 at the earliest, so give it a longer context for long tasks.
- **Reply length.** For pi and opencode, the most tokens a reply may use is set to a quarter of the context, up to 32,768.

`--model`, `--ctx` and `--vision` replace what the server says. `--path FILE` writes to another file. The folders follow
`PI_CODING_AGENT_DIR`, `XDG_CONFIG_HOME`, `CODEX_HOME`, `CLAUDE_CONFIG_DIR` and `HERMES_HOME` when they are set.

Settings for other apps are in [clients.md](clients.md).

## bench

Measures a running server the way an app sees it: prose, code, an edit, and reading prompts of about 2K and 8K tokens.

```bash
ruby bench                                # 16 requests, a minute or two
ruby bench --runs 5 --out result.md       # more runs, and a file to share
```

It prints the card, power cap, temperature, Ruby version, model file, settings and a table that you can paste into
[Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions). Fill in your cooling yourself.

- It won't start while the server is busy with other requests.
- `--runs N` is 1 to 10 (default 3) and `--tokens N`, the most tokens a reply, is 64 to 2,048 (default 400).
- `--model NAME` picks a model when `ruby serve` has several.
- These are server figures. `models/*/bench.sh` measures with `g9-gen`, which is another test, so don't compare the two.

## top

Shows what the server is doing now, refreshed every second. `--interval S` changes that, and `--once` prints one reading and stops.

| Part | What it shows |
|---|---|
| Top line | Model file, context, slots and MTP |
| One line a card | VRAM used, how busy it is, clock, temperature and power cap |
| Requests | Running, waiting, done and failed, and the tokens read, reused and written so far |
| One line a slot | Idle, reading or writing, the prompt's progress, tokens reused and written, and the speed now |

`REUSED` is the part of the prompt that the slot already held. If it stays near zero in a long chat, another request may be taking the slot:
start the server with more `SLOTS`.

## transcript

Keeps the messages and tools of a chat in a file. Later it can have a server read them again before your next question.

```bash
ruby transcript save bugfix request.json     # a chat request as JSON, or a Ruby-Harness session; - reads standard input
ruby transcript list
ruby transcript show bugfix                  # --json prints the whole request
ruby transcript restore bugfix               # the server reads it again
```

- **It isn't a saved KV cache.** The server reads every token again on `restore`. To go back to earlier chats without that, use
  [chat resume](faq.md#why-does-going-back-to-an-earlier-chat-read-the-whole-prompt-again).
- The file is plain text with everything that was said. It is kept in `~/.local/state/ruby/transcripts` (`RUBY_STATE` changes that), and the folder has to be private to you.
- It keeps the model name, messages, tools and `chat_template_kwargs`, up to 64 MB.
- Ruby-Harness keeps its own chats: `ruby-harness -c` continues the last one.

## profile

Shares the settings that worked for you as a small JSON file, and checks someone else's before you use it.

```bash
ruby profile export qwen4 --about "Two agents on one MI50" --out qwen4-agents.json
ruby profile check qwen4-agents.json                      # does it suit my file and my cards?
ruby profile import qwen4-agents.json --name qwen4-agents
```

A profile holds the model's file name and size, its context, KV cache, slots, MTP and split, and a few switches in fixed ranges:
`G9_SPEC_ADAPT`, `G9_NGRAM`, `G9_MTP_GAP`, `G9_MTP_VOCAB`, `G9_DECODE_SHARE`, `G9_OVERLAP`, `G9_CHAT_RESUME_MB`, `G9_PCHUNK` and the
[Qwen4 kernels](env.md#faster-qwen4-kernels) R3, R5, R6, R8 and R9. It can't hold a command, a path or code, and anything else in it is refused.
R5 and R6 together are refused too.

`import` checks that you have the same file and that the settings fit your cards, shows them, and asks. A speed written in a profile is its
author's word: run `ruby bench` before and after.

## update

Moves a container to another Ruby image with the same settings, and moves back if the new one doesn't start. Run it from a clone, on the Linux
machine that runs Docker.

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
python3 scripts/ruby.py update ruby --image ghcr.io/g0ldd1/ruby-gfx906:latest                     # shows what would change
python3 scripts/ruby.py update ruby --image ghcr.io/g0ldd1/ruby-gfx906:latest --apply --drained   # does it
python3 scripts/ruby.py update ruby --rollback --apply --drained                                  # and back
```

`ruby` after `update` is the container's name. `--drained` says that nobody is using it: running replies would be cut.

- It keeps your settings, folders and devices. The old container stays as `NAME.previous`, stopped, until you remove it.
- If the new container isn't healthy within three minutes, the old one is started again.
- It handles containers started with `--label io.ruby.managed=1`, one port on `127.0.0.1` and ordinary folders (`-v`), without `--rm`.
  Compose, `--network host` and anything else: update them the way you made them.
- It downloads nothing and deletes nothing. Ask the model something before you let people back in.
