# Using Ruby with your apps

Ruby's server speaks the OpenAI, Ollama, Anthropic and Gemini APIs on one port ([server API](api.md)), so most apps work once you give them its
address. The API key can be anything unless you started the server with one.

| Your app speaks | Address |
|---|---|
| OpenAI (chat or Responses) | `http://127.0.0.1:8080/v1` |
| Ollama, Anthropic or Gemini | `http://127.0.0.1:8080` |

Use your machine's address if the app runs elsewhere, and [set an API key](../SECURITY.md) in that case.

**The quick way for coding agents:** `ruby client NAME` writes the settings for `pi`, `opencode`, `codex`, `claude-code` or `hermes`. It shows the
change first and asks. [How it works](utilities.md#client)

| App | Tested with | What was checked |
|---|---|---|
| [Open WebUI](#open-webui) | Qwen3.8-27B | Chat, streaming, the thinking section, code blocks, its built-in tools, title and follow-up generation |
| [SillyTavern](#sillytavern) | Qwen3.8-27B | Model list, character chat, streaming, reasoning shown separately |
| [pi](#pi-coding-agent) | Qwen3.8-27B | Multi-step tool use (writes a file, runs it, reports the result), prompt reuse between turns |
| [Claude Code](#claude-code) | Qwen4-35B-A3B on 2.1.3 | Writing, running and editing files, images, plan mode |
| [Codex](#codex) | scripted replies ¹ | Writing files, running commands, continuing a session |
| [opencode](#opencode) | scripted replies ¹ | The same |
| [Gemini CLI](#gemini-cli) | scripted replies ¹ | The same |
| [Hermes](#hermes) | not run | The settings follow its documentation |
| [Continue](#continue) | not run | The settings follow its documentation |
| [OpenAI Python SDK](#openai-sdk-and-scripts) | Qwen3.8-27B | 15 request shapes, see below |
| [Anthropic, Google and Ollama SDKs](#other-sdks) | scripted replies ¹ | Streaming, tools and errors |

¹ The real app talks to Ruby's real server, but a script writes the replies in place of a model. This checks that the two understand each other, not how
well a model does the work. pi and Claude Code are checked this way too.

## Open WebUI

Admin settings > Connections > OpenAI API: add `http://127.0.0.1:8080/v1` with any key. The model shows up as
the GGUF file name, or whatever you passed with `ALIAS` / `--alias`.

With Docker on the same machine:

```bash
docker run -d --network host -e PORT=3000 -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=none \
  -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

The model's thinking appears as a collapsible "Thought for N seconds" section.

## SillyTavern

API Connections > Chat Completion > Source: **Custom (OpenAI-compatible)**. Set the Custom Endpoint to
`http://127.0.0.1:8080/v1`, press Connect, and pick the model.

Thinking is on by default, and it uses tokens before the reply starts. For quick roleplay replies, turn it off
in the connection's additional body parameters:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

## pi coding agent

`ruby client pi` does this for you. By hand, add a provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "ruby": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": { "supportsDeveloperRole": false, "supportsStore": false, "maxTokensField": "max_tokens" },
      "models": [{ "id": "ruby", "name": "Qwen3.8-27B (Ruby)", "reasoning": true, "input": ["text"],
                   "contextWindow": 32768, "maxTokens": 8192 }]
    }
  }
}
```

Start the server with `--alias ruby` (Docker: `-e ALIAS=ruby`) so the id matches, and set `contextWindow` to
the context the server prints at startup.

## Claude Code

Claude Code uses the Anthropic API. `ruby client claude-code` writes a settings file of its own, so plain `claude` keeps using your account. By hand, start the
server with `--alias ruby` (Docker: `-e ALIAS=ruby`), then:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=none
export ANTHROPIC_DEFAULT_HAIKU_MODEL=ruby
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=140000
claude --model ruby
```

**Set the compaction window.** Claude Code does not know how much context your server has, so a long session can grow until
the server answers 400 (`prompt is too long`). `CLAUDE_CODE_AUTO_COMPACT_WINDOW` tells it when to compact: pick a number some
way below the context the server prints at startup (140000 above is for a context of 163840). Its minimum is 100000, so with
a smaller context, run `/compact` yourself before it fills up. This is Claude Code's own setting; I have not yet
tested it over a long session.

## Codex

Codex uses the [Responses API](api.md#openai-responses-v1responses). `ruby client codex` writes `~/.codex/ruby.config.toml` for you. By hand:

1. Start the server with `--alias ruby` (Docker: `-e ALIAS=ruby`).
2. Save [this profile](ruby.config.toml) as `~/.codex/ruby.config.toml` (or in `$CODEX_HOME`).
3. Set its two context limits to match your server. The file assumes 32,768 tokens.
4. If your server has a key, put it in the environment variable `RUBY_API_KEY`. If not, remove the `env_key` line. Don't write a key into the file.

```bash
codex --profile ruby
```

To check the connection without changing anything:

```bash
codex exec --profile ruby --ephemeral --sandbox read-only "Do not use tools. Reply with exactly RUBY_OK."
```

- **Context.** Codex sends the whole chat every time, with the descriptions of all its tools. Turn off integrations you don't need when your context is short.
- **"Model metadata not found".** Codex then offers no `apply_patch` tool, but the model can still edit files through the shell. To get the tool, copy an entry from
  `codex debug models --bundled` into a file `{"models": [...]}`, set its `slug` to `ruby` and its `apply_patch_tool_type` to `"freeform"`, and name
  the file in `model_catalog_json`. Ruby passes the patch on as the model wrote it. Codex checks and applies it.
- **Structured output.** `codex exec --output-schema` works on Qwen and Inkling: Codex can still call its tools, and the answer follows the schema
  ([Structured output](api.md#structured-output)).
- **Optional extras.** The profile needs none of them, but Ruby also has [session history](responses-state.md), [WebSocket](responses-websocket.md) and
  [compaction](responses-compaction.md) for the Responses API.

## opencode

`ruby client opencode` adds this to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "ruby": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ruby",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "none" },
      "models": { "ruby": { "name": "Ruby", "limit": { "context": 131072, "output": 32768 } } }
    }
  }
}
```

Start it with `opencode --model ruby/ruby`: the provider, then the model's name (here from `--alias ruby`). Set `context` to what the server prints at startup.
With a key, use `"apiKey": "{env:RUBY_API_KEY}"`.

## Gemini CLI

Start the server with `--alias ruby`, then:

```bash
export GEMINI_API_KEY=none                             # your server's key, if it has one
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8080
gemini -m ruby
```

If it asks how to sign in, choose the API key. [More on the Gemini API](gemini.md)

## Hermes

`ruby client hermes` writes `~/.hermes/config.yaml`. If you already have one, it prints the commands to run instead:

```bash
hermes config set model.provider custom
hermes config set model.base_url http://127.0.0.1:8080/v1
hermes config set model.default ruby
hermes config set model.context_length 131072
```

Hermes needs a context of 64,000 tokens or more.

## Continue

Use its Ollama provider, which also gives you autocomplete in the editor:

```yaml
models:
  - name: Ruby
    provider: ollama
    model: ruby
    apiBase: http://127.0.0.1:8080
    roles: [chat, edit, autocomplete]
```

Autocomplete sends a request at every pause in typing. Give it a slot of its own, or it pushes your chat out: `SLOTS=2` for one chat.
[More on autocomplete](fim.md)

## OpenAI SDK and scripts

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = c.chat.completions.create(model="ruby", messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

What the server supports:

| Feature | Supported |
|---|---|
| `stream`, `stream_options.include_usage` | Yes |
| Thinking | On by default. `reasoning_content` in responses and stream deltas. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`, or for the whole server with `--no-think`. |
| Tool calls (`tools`, `tool_choice`, streamed or not, tool results sent back) | Yes |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Yes (defaults 0.6 / 0.95 / 20 / 0) |
| `max_tokens`, `max_completion_tokens`, `stop` | Yes |
| `presence_penalty`, `frequency_penalty`, `repeat_penalty` | Yes, off by default. On Qwen, MTP stays on for a request with one |
| Images (`image_url` content parts, data URLs) | Yes, when the server is started with `--mmproj` |
| Video (`video_url` content parts) | Yes, on the Qwen models with `--mmproj` ([docs/video.md](video.md)) |
| Fields sent as `null`, and fields Ruby doesn't use (`n`, `user`, `logit_bias`, `metadata`) | Ignored safely |
| `response_format` (`json_object`, `json_schema`) | Yes, enforced by the grammar ([docs/api.md](api.md#structured-output)) |
| `logprobs`, `top_logprobs` | Yes ([docs/api.md](api.md#logprobs)) |
| `n` > 1 | Not supported |
| `/v1/responses` | Yes ([docs/api.md](api.md#openai-responses-v1responses)) |
| `/v1/completions` | Yes: plain text, with `suffix` for [autocomplete](fim.md) |

### Sampling defaults

A request that leaves out `temperature`, `top_p`, `top_k` or `min_p` gets Qwen's recommended values (0.6 / 0.95 / 20 / 0). To change them for every request that doesn't send its own, set server-wide defaults on the container, for example `ARGS="--top-k 40 --min-p 0.05"` (llama-server's defaults); a value a request sends still wins. Qwen4-35B-A3B at 4-bit sometimes switches language for a word in non-English replies (in German: a Chinese or Russian word in about 1 short answer in 15 at temperature 0.7, measured). Upstream llama.cpp does the same with the same file, and `min_p` 0.05 does not remove it: these are likely words to the model, not sampling noise.

### Other SDKs

```python
import anthropic
c = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
r = c.messages.create(model="ruby", max_tokens=1024, messages=[{"role": "user", "content": "Hello"}])
print("".join(b.text for b in r.content if b.type == "text"))
```

```python
import ollama
c = ollama.Client(host="http://127.0.0.1:8080")
print(c.chat(model="ruby", messages=[{"role": "user", "content": "Hello"}]).message.content)
```

For Google's SDK, see the [Gemini API](gemini.md).

### Thinking budgets

On Qwen and Muse Glimmer, start the server with `G9_THINK_ROOM=1` to
ask the model to wrap up its reasoning before it runs out of output tokens. With 2,048 tokens available,
Ruby starts closing the thinking block after 1,536 reasoning tokens at the latest. The closing text also
uses tokens. A smaller `reasoning_budget_tokens` value on a chat request or `thinking.budget_tokens` on
an Anthropic request with thinking enabled brings that point forward. This still counts towards the
request's total output limit. Requests for log probabilities skip this mechanism.

On Qwen3.5 4B, thinking with structured JSON output reserves space by default. On Muse Glimmer, explicit
client budgets (`reasoning_budget_tokens` / `thinking.budget_tokens`) are honoured by default without
setting `G9_THINK_ROOM=1`. Set `G9_THINK_ROOM=0` to disable the reserve and budgets for all requests.

### Many requests with the same system prompt

For a batch of short requests that share a long system prompt or tool list,
start a Qwen model with `--sys-checkpoint` (Docker: `-e G9_SYS_CHECKPOINT=1`). The shared part is then read once and each
request reads only its own messages. It is off by default because Qwen4's replies can differ in a few tokens from a server
without it. Text prompts only, and the shared part has to be at least 256 tokens ([env.md](env.md)).

### Timings

Each response also carries a `timings` object (prompt and decode speed, MTP drafts accepted a cycle). When a reply was
drafted, `timings.draft` says how: `max_depth` (most drafts a cycle), `gap` (how sure the head must be to draft one more; 0:
no limit) and `vocab` (token ids the draft head scores; 0: all, or chosen as the reply goes), then `cycles`, `drafted` and
`accepted` for each drafter that was used: `mtp` (the MTP head), `lookup` (text repeated from the prompt or the reply) and
`dflash`.
