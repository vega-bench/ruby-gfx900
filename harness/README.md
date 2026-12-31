# Ruby-Harness

Ruby-Harness is the terminal chat of the [Ruby](https://github.com/G0ldd1/ruby-gfx906) gfx906 inference engine: it ships
in Ruby's Docker image and lives in Ruby's repository, and it works just as well on its own. A small terminal chat with
tools, for any OpenAI-compatible server (Ollama, llama.cpp's `llama-server`, LM Studio,
vLLM, OpenAI, OpenRouter) and Anthropic's API. It streams the reply (thinking dimmed), shows the speed after every
reply, and gives the model tools for the folder it runs in: you watch every call it makes, and nothing that writes
or runs anything happens before you say `y`.

Standard-library Python 3.8 or newer: no dependencies, no GPU, nothing else to install. It works best with
[Ruby](https://github.com/G0ldd1/ruby-gfx906), the gfx906 inference engine (the speed line then shows the prompt
cache, MTP drafts and GPU throttling, and `/issue` writes a full bug report), but needs nothing from it.

## Install

```sh
pipx install "git+https://github.com/G0ldd1/ruby-gfx906#subdirectory=harness"
```

or `pip install .` in this folder, or one file with no install at all:

```sh
python3 build_pyz.py                 # writes dist/ruby-harness.pyz
python3 dist/ruby-harness.pyz        # Linux, macOS and Windows; ./ruby-harness.pyz works too on Linux and macOS
```

In Ruby's Docker image it is already there: `docker exec -it ruby ruby-harness` (or `chat`).

## Quick start

| Server | |
|---|---|
| **Ollama** | `ruby-harness --url http://localhost:11434 --model qwen3:8b` |
| **llama.cpp** | `llama-server -m model.gguf --jinja --port 8080`, then `ruby-harness` |
| **LM Studio** | start the local server, then `ruby-harness --url http://localhost:1234` |
| **OpenAI** | `API_KEY=sk-... ruby-harness --url https://api.openai.com --model gpt-5-mini` |
| **OpenRouter** | `API_KEY=... ruby-harness --url https://openrouter.ai/api --model qwen/qwen3-coder` |
| **Anthropic** | `API_KEY=... ruby-harness --url https://api.anthropic.com --model claude-sonnet-5-5` |
| **Ruby** | `ruby-harness` (the server's default port is 8080 too) |

Tool calling needs a model and server that support it (llama.cpp: `--jinja`). Without `--model` the harness takes
the first chat model the server lists.

## Settings

Strongest first: the flags; `RUBY_URL` and `API_KEY`; the project's `.ruby-harness/config.json`; then
`~/.config/ruby-harness/config.json`:

```json
{
  "url": "https://api.openai.com",
  "api_key": "$OPENAI_API_KEY",
  "model": "gpt-5-mini",
  "think_format": "openai",
  "max_tokens": 8192
}
```

`"$NAME"` reads the key from that environment variable, so the file need not hold it. Other keys: `provider`
(`openai` or `anthropic`; default: anthropic when the URL is api.anthropic.com), `think`, `max_steps`, `root`,
`allow_run`, `system`, `frames`, `vision`, `native_video`, `embed_model`, `rerank_model`. A module may read its own keys from `h.cfg`.

**Thinking** is switched in the way the server understands (`think_format`, else guessed from the server):

| think_format | sends | for |
|---|---|---|
| `chat-template` | `chat_template_kwargs.enable_thinking` | Ruby, llama.cpp, vLLM |
| `openai` | `reasoning_effort` | OpenAI |
| `openrouter` | `reasoning.enabled` | OpenRouter |
| `none` | nothing; reasoning the model sends is still shown | Ollama, LM Studio, others |

With Anthropic, `--think` turns on extended thinking (the thinking blocks go back with tool results, as the API asks).

## Tools

| Tool | Runs |
|---|---|
| `list_dir`, `read_file`, `search` (grep) | freely: they only read |
| `retrieve` (search by meaning) | freely; only when the server has an embedding model (`/v1/embeddings`; a reranker is used when there is one) |
| `write_file`, `edit_file`, `run_command` | only after you answer `y`; file changes are shown as a diff first, commands in full |

`--root DIR` keeps the file tools inside DIR and turns `run_command` off (unless `--allow-run`). It stops mistakes,
not a hostile model: a container is the real boundary. `-p "question"` asks once and exits, and refuses every tool
that would need a `y`.

## Commands

| Command | |
|---|---|
| `/think` | thinking on or off |
| `/model [NAME]` | list the chat models or switch |
| `/reset`, `/retry`, `/undo` | new conversation; ask the last question again; drop the last question |
| `/resume` | pick a saved conversation of this folder (`--continue` resumes the last one) |
| `/index [DIR]` | (re)build the index `retrieve` searches |
| `/note TEXT`, `/issue` | remember a finding; write a bug report file (below) |
| `/help`, `/quit` | |

## Attachments: `@file`

`@path` in a message attaches that file (paths that are not files stay as they are):

| | |
|---|---|
| **Pictures** (`.png .jpg .webp .gif .bmp`) | sent as images; with Pillow installed, pictures over 1280 px are downscaled first (else a warning for big ones) |
| **Text and code** (`.md .csv .json .py`, any UTF-8 file) | inline, in `<file name="...">` |
| **Documents** | `.html` as its text; `.docx`, `.xlsx`, `.pptx` read with the standard library; `.pdf` through `pdftotext` (poppler-utils) or, failing that, `pypdf` |
| **Video** (`.mp4 .mov .mkv .webm .avi`) | 8 frames (`--frames N`), evenly spaced, or one a second for a clip shorter than N seconds, each after its time (`<1.5 seconds>`), plus the subtitle track if there is one. Needs `ffmpeg`. A server that says it takes video (Ruby: `meta.video` on `/v1/models`; others: `"video"` in a model's capabilities) gets the file as a `video_url` instead, with `--frames` as `max_frames` |

Documents may take about half the context; a longer one is cut, and when the server has an embedding model the
harness points you to `/index` so `retrieve` can search all of it (`/index` reads `.pdf`, `.docx` and the others too).

Pictures (and video frames) go only to a model that can see: Ruby says so on `/v1/diag` (a projector loaded), other
servers through `capabilities` on `/v1/models`, the config through `"vision": true` or `false`. When nothing says,
the harness tries; if the server refuses, it says why and leaves pictures out for that model.

## Context, sessions

- `AGENTS.md` (or `CLAUDE.md`) in `~/.config/ruby-harness/`, then in every folder from `/` down to the working one,
  is added to the system prompt. `--system FILE` replaces the built-in prompt.
- Conversations are saved per folder under `~/.local/state/ruby-harness/` (`--no-session`: don't).
- `RUBY_HARNESS_HOME` and `RUBY_HARNESS_STATE` move the two folders.

## Modules

Everything above is built from modules, and you can add your own: a `.py` file in `~/.config/ruby-harness/modules/`
with a `register(h)` function. It can add tools, commands, providers and hooks:

```python
def register(h):
    @h.tool(safe=True)                       # safe: runs without asking
    def weather(city: str):
        """The current weather in a city.
        city: the city name"""
        return "sunny, 21 C"

    @h.command("standup", "TEXT draft a standup note")
    def standup(h, args):
        return "Write a three-line standup note from: " + args   # returned text is sent as a message

    h.on("before_tool", lambda h, name, args: {"block": "no network here"} if name == "fetch" else None)
```

| API | |
|---|---|
| `@h.tool(safe=False, preview=None, name=None)` | a tool; the docstring describes it (`arg: text` lines describe the arguments), type hints give the schema. `preview(args)` returns text shown before the `y/N` |
| `@h.command("name", "help")` | `/name`: `f(h, args)` returns None, or text to send as a message |
| `h.add_provider("name", Class)` | a backend, chosen with `--provider name` (see `providers.py` for the interface) |
| `h.on("before_request", f)` | `f(h, req)`: change `req` (`model`, `messages`, `tools`, `think`) before it is sent. Replace a message rather than editing it, or the change stays in the conversation |
| `h.on("before_tool", f)` | `f(h, name, args)`: `None`, `{"block": "reason"}` (the model gets the reason) or `{"args": {...}}` |
| `h.on("after_tool", f)` | `f(h, name, args, result)`: None, or a new result |
| `h.on("on_reply", f)` | `f(h, msg, stats)`: None, or a list of extra parts for the speed line |
| `h.on("connect", f)` | `f(h)`: after the server answered (`h.models`, `h.ruby`, `h.provider.label`) |
| `h.on("user_message", f)` | `f(h, msg)`: None, or a new message: what you typed, before it joins the conversation (attachments are this hook) |
| `h.banner_rows.append((label, text))` | a line beside the banner |
| `h.cfg`, `h.messages`, `h.tools`, `h.model`, `h.resolve(path)`, `h.get("/path")` | the settings, the conversation, the tools, the model, a path under `--root`, a GET to the server |

Hooks run in the order they were added, and the built-in `y/N` approval runs after all `before_tool` hooks: a
hook sees every call first, and a block skips the question. Two complete examples are in [modules/](modules):
`guard.py` (blocks risky shell commands and secrets files, trims long tool output) and `clock.py` (a tool, a
command, a `before_request` and an `on_reply` hook).

**Prompt files:** a Markdown file in `~/.config/ruby-harness/prompts/` becomes `/NAME`, in pi's format:

```markdown
---
description: review a file
---
Review $1 for bugs. Focus on ${2:-error handling}.
```

`$1`, `$2`: arguments (quote one with spaces); `$@` or `$ARGUMENTS`: all of them; `${1:-default}`.

**A project's own** config, modules and prompts go in `.ruby-harness/` in the working folder. They load only after
you answer `y` once for that folder (remembered in `~/.config/ruby-harness/trusted.json`), or with `--trust` for one
run, because modules run code. With `-p` and `--issue` they are skipped unless `--trust` is given.

## Speed line

After every reply: tokens, tok/s, time to the first token, prompt tokens (and how many came from the cache), MTP
drafts accepted per cycle and the context used, as far as the server reports them. With Ruby 2.0 and later,
`throttled` appears when the server saw its GPU clock or power cap drop.

## Bug reports: `/issue`

`/note garbage after ~3K tokens` records a finding. `/issue` (or `ruby-harness --issue`, also when the server is
down) asks for a description and collects the harness and Python versions, the server and model, your notes and the
last request's speed; from a Ruby server with `/v1/diag` also the Ruby version, GPUs, settings and the server's
recent log. It **removes** keys, home paths, your user and host names and IP addresses, shows the whole report, and
only then asks to save it as `ruby-issue-<time>.md`. It sends nothing anywhere. The last exchange and a failing tool
call are included only if you say yes.

## Options

`--url`, `--model`, `--api-key`, `--provider`, `--think`, `--think-format`, `--frames`, `--max-steps`, `-p`, `--system`,
`-c/--continue`, `--no-session`, `--root`, `--allow-run`, `--trust`, `--issue`, `--version`: `ruby-harness --help`.

The gem banner needs a terminal of 100 columns or more with colour; otherwise (or with `NO_COLOR`) there is a
one-line header.

MIT license.
