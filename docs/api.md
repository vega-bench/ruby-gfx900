# Server API

`g9-server` speaks these APIs on one port: OpenAI (chat completions and Responses), Ollama, and Anthropic Messages. All go
down the same path inside the server: the model's chat template, tool calls constrained by the tool-call grammar,
thinking, images, and prefix reuse. A request gives the same reply whichever API it comes in through (the gate checks
this at temperature 0).

Base URLs (default port 8080):

| Client speaks | Base URL |
|---|---|
| OpenAI | `http://HOST:8080/v1` |
| Ollama | `http://HOST:8080` (in place of `http://localhost:11434`) |
| Anthropic | `http://HOST:8080` (the SDK adds `/v1/messages`) |

With `--api-key KEY`, every route except `/health` needs `Authorization: Bearer KEY` or `x-api-key: KEY`. A missing
or wrong key gets 401 in the API's own error format.

The server runs one model. The `model` field of a request is not checked: any name reaches the loaded model (Gemini puts the
name in the path, where it must be the server's alias).

## Optional features

Off, or without effect, until you use them. Each page has an example.

| Page | What it gives you | Turn it on | Through `ruby serve` |
|---|---|---|---|
| [Autocomplete in an editor](fim.md) | `/v1/completions` and Ollama `suffix`: code between two pieces of code | always there | yes |
| [Gemini API](gemini.md) | Google's SDKs and clients | always there | yes |
| [Several tool calls](tool-batches.md) | a reply's calls sent all together or not at all | `G9_TOOL_BATCH=1` | yes |
| [Strict tool arguments](strict-tools.md) | calls that match their schema or are not sent | `G9_STRICT_TOOLS=1` | yes |
| [Prompt cache by session](prompt-cache.md) | people who share a server never share a prompt cache | the `X-Ruby-Session` header | with `RUBY_BACKEND_KEY=1` |
| [Responses history](responses-state.md) | `previous_response_id`: the server remembers the chat for 15 minutes | `G9_RESPONSES_STATE=1` | with `RUBY_BACKEND_KEY=1` |
| [Responses over WebSocket](responses-websocket.md) | one open socket in place of many requests | `G9_RESPONSES_WS=1` | no |
| [Responses compaction](responses-compaction.md) | old tool output cut down to excerpts | `G9_RESPONSES_COMPACT=1` | with `RUBY_BACKEND_KEY=1` |
| [Runtime snapshots](native-runtime.md) | slots, cache and counters as JSON | an API key | with `RUBY_BACKEND_KEY=1` |
| [Model list and loading](model-management-api.md) | which models there are and which are loaded | an API key; loading: `RUBY_MODEL_ADMIN=1` | yes |

`ruby serve` starts its model servers without a key by default, so it drops the keyed options (`G9_RESPONSES_STATE`, `G9_RESPONSES_COMPACT`)
and says so in its log; `RUBY_BACKEND_KEY=1` gives each model server a private key and forwards it on every backend request (see
[router.md](router.md)). WebSocket is still not available through the router.

## Endpoints

| Method and path | API | Notes |
|---|---|---|
| `GET /`, `GET /health` | - | `{"status":"ok"}` |
| `GET /metrics` | Prometheus | llama.cpp metric names where one exists |
| `GET /v1/models` | OpenAI, Anthropic | the one model, with the fields both SDKs read |
| `POST /v1/chat/completions` | OpenAI | streamed (SSE) or not |
| `POST /v1/responses` | OpenAI | streamed (SSE events) or not; nothing is stored. See [Responses](#openai-responses-v1responses) |
| `POST /v1/responses/input_tokens` | OpenAI | the prompt's token count for the same body, without generating |
| `POST /tokenize` | llama-server | `{"content": "...", "add_special": false, "with_pieces": false}` -> `{"tokens": [...]}` (`with_pieces`: `[{"id", "piece"}]`) |
| `POST /detokenize` | llama-server | `{"tokens": [...]}` -> `{"content": "..."}` |
| `POST /api/chat` | Ollama | streamed (NDJSON, the default) or `"stream": false` |
| `POST /api/generate` | Ollama | as chat with one user turn; `raw: true` skips the template |
| `GET /api/tags`, `GET /api/ps` | Ollama | the one model |
| `POST /api/show` | Ollama | details, context length, capabilities |
| `GET /api/version` | Ollama | reports `0.13.0`, so clients that check the version accept the server |
| `POST /v1/messages` | Anthropic | streamed (SSE events) or not |
| `GET /slots` | llama-server | what each slot is doing, for dashboards: prompt tokens read so far, tokens written |
| `POST /v1/messages/count_tokens` | Anthropic | the prompt's token count, images included |

## OpenAI: `/v1/chat/completions`

| Field | Supported |
|---|---|
| `messages` (system, user, assistant, tool), `stream`, `stream_options` | Yes |
| `tools`, `tool_choice` (`auto`, `none`, `required`, or `{"type": "function", "function": {"name": ...}}`), `parallel_tool_calls` | If you omit `parallel_tool_calls`, Ruby follows the chat template. Pass `false` for at most one call. A named function: only that tool is offered and a call is required. `required` is enforced: after any thinking the reply is a tool call at once (Qwen: the template's tool-call grammar from the first answer token; Inkling: a text block, or a second thinking block, becomes a tool block, and that block follows the tools' schemas, one call a reply). |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Yes (defaults 0.6 / 0.95 / 20 / 0; the server's `--temp`, `--top-p`, `--top-k`, `--min-p` change them) |
| `presence_penalty`, `frequency_penalty` (-2 .. 2), `repeat_penalty` / `repetition_penalty` (> 0), `repeat_last_n` | Yes, on the reply's own tokens (llama.cpp's penalties; `repeat_last_n` default 64, `-1` the whole reply). Off by default; `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`, `--repeat-last-n` set server defaults. On Qwen models a request with a penalty keeps its MTP drafts (`G9_PEN_MTP=0`: it decodes without MTP, as before v0.17). |
| `max_tokens`, `max_completion_tokens`, `stop` (string or list) | Yes. Without one, a reply stops at 8192 tokens (thinking included): agents that write whole files should send a larger `max_tokens`. A reply cut inside a tool call ends with `finish_reason: "length"` and no call (`G9_CUT_CALL`). On Inkling a stop string ends the reply only in its answer, not in thinking or a tool call; on Qwen models it is matched in the reasoning too, as llama-server does. |
| `response_format`: `text`, `json_object`, `json_schema` | Yes, enforced by the grammar. See [Structured output](#structured-output). |
| Thinking: `chat_template_kwargs.enable_thinking`, `enable_thinking`, `reasoning_effort` | Yes. Reasoning comes back in `reasoning_content`. `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) maps to the nearest level the model's template takes (Qwen4: `low` / `high` / `xhigh`, Qwen3.8: `low` / `medium` / `xhigh`); `none` turns thinking off, any other level turns it on, and `enable_thinking` saying the opposite is a 400. Inkling takes its own levels as before. |
| `reasoning_budget_tokens`, `reasoning_budget_message` | With [the Qwen thinking reserve](clients.md#thinking-budgets) active, lower the reasoning budget or change the sentence that ends it. |
| Images (`image_url` parts with base64 `data:` URLs) | With `--mmproj` |
| `logprobs`, `top_logprobs` (0 .. 20) | Yes. See [Logprobs](#logprobs). |
| `n` > 1, `logit_bias`, `user`, `metadata` | Ignored |

Errors: `{"error": {"message", "type", "code"}}` with status 400 (bad request), 401, 404, or 500.
A prompt longer than the context is a 400 with `code: "context_length_exceeded"` (Anthropic: `prompt is too long: N tokens > M maximum`), before any stream starts (`G9_CTX_400`).
With `G9_CTX_ROOM=N` the same 400 comes as soon as the prompt leaves fewer than N tokens for the reply (or fewer than `max_tokens`, when that is smaller). When `G9_CTX_ROOM` is unset or `0`, `/v1/messages` still reserves min(`max_tokens`, 20000, a quarter of the context) tokens for the reply so Claude Code's compaction summary fits in what M leaves.

### Structured output

On Qwen, Inkling, Muse Glimmer, NemoChonk, Nemotron Cascade-3 and Gemma 4, with `response_format` `{"type": "json_schema", "json_schema": {"schema": {...}}}`, the answer is sampled under a
grammar made from the schema by llama.cpp's `json_schema_to_grammar`. This is the same grammar engine the tool calls
use. `json_object` allows any JSON object. Ollama's `format` (`"json"` or a schema) maps to the same thing.

- The JSON grammar starts after `</think>`. On Qwen3.5 4B, Ruby automatically reserves room for the JSON answer when thinking is on. Set `G9_THINK_ROOM=0` to disable the reserve.
- The schema features are llama.cpp's: types, `properties`, `required`, `additionalProperties`, `enum`, `const`,
  `items`, `minItems` / `maxItems`, string `pattern` and `format` (subset), `anyOf` / `oneOf`, `$ref` within the schema.
  A schema that cannot be converted gets 400. A minimum above 2000 (`minLength`, `minItems`) is enforced; a maximum above
  2000 isn't, if the minimum is 2000 or less. If a grammar still does not load, the reply is not constrained. The reply says so in the
  `X-Ruby-Warning` header, and in `warnings` on `/v1/chat/completions` (with `stream`, in the last chunk). With `strict: true` the request gets 400 instead.
- A reply cut off by `max_tokens` is incomplete JSON (`finish_reason: "length"`).
- Not with `tools` in the same request (400).
- Inkling: its answer is a `<|content_text|>` block after its thinking blocks, so the grammar starts at that block
  and ends with it; the thinking blocks are free.

### Logprobs

`"logprobs": true` adds `choices[0].logprobs.content`: one entry for each generated token, with `token`, `logprob`,
`bytes`, and the `top_logprobs` most likely alternatives.

- The values are the model's own log-probabilities: a log-softmax of the raw logits at temperature 1, before the
  sampler settings and before any grammar. At temperature 0 the chosen token is the first of `top_logprobs`, unless
  a grammar (tool call, `response_format`) refused it.
- Every generated token is listed, reasoning and tool-call tokens included, in order, so the list matches
  `usage.completion_tokens`. A token cut by a stop string is still listed.
- Streamed, the list comes in one chunk just before the final one, because the stream's deltas are parsed text,
  not tokens.
- With MTP (`--mtp`), only accepted tokens are listed. Each value comes from the verify pass of the main model
  (the same logits that accepted the draft), never from the draft head. Greedy output and its log-probabilities are
  then the same as without MTP, up to rounding.
- A token holding part of a UTF-8 character shows U+FFFD in `token`; `bytes` has the exact bytes.
- It costs one copy of the logits row to the host for each token, only on requests that ask for it.
- Ollama's and Anthropic's endpoints do not return log-probabilities.

## OpenAI Responses: `/v1/responses`

For Codex CLI and the OpenAI SDKs' `responses.create`. The request becomes a chat request, so templates, tool grammar, thinking and prefix reuse are those of `/v1/chat/completions`.

**Nothing is stored.** Send the whole conversation in `input` each time. `previous_response_id`, `conversation`, `prompt`, `background: true` and `item_reference` items get 400, and the reply always says `"store": false`.

| Field | Supported |
|---|---|
| `input` (a string or a list of items), `instructions` | Yes. Items: messages (`user`, `assistant`, `system`, `developer`), `reasoning`, `function_call`, `custom_tool_call` and their outputs. Items left by OpenAI's hosted tools (`web_search_call` and so on) are skipped. |
| Images (`input_image` parts of a user message) | With `--mmproj`, as base64 `data:` URLs. An image in a tool's output is replaced by a short note. |
| `tools` | `function`, `custom` (freeform: offered as a function with one string `input`; its grammar is told to the model, not enforced) and `namespace`. Hosted tools (`web_search`, `file_search`, ...) are left out, and the log says so. |
| `tool_choice`, `parallel_tool_calls` | `auto`, `none`, `required`, or one named function or custom tool |
| `max_output_tokens` | Yes, a positive integer. Without it there is **no 8192-token default** as on `/v1/chat/completions`: the context is the limit. |
| `temperature`, `top_p` | Yes; the server's defaults when left out |
| `reasoning.effort` | As `reasoning_effort` above (`none`: thinking off) |
| `text.format`: `text`, `json_object`, `json_schema` | As `response_format`. See [Structured output](#structured-output). |
| `stream` | SSE: `response.created`, `response.in_progress`, `response.output_item.added` / `.done`, the text, reasoning and tool-call deltas, then `response.completed`, `response.incomplete` or `response.failed` |

- A reply cut by the token limit has `status: "incomplete"` with `incomplete_details.reason: "max_output_tokens"`. A tool call cut in its arguments never gets its `done` events, so a client does not run half a call.
- `usage.input_tokens` is the whole prompt; `input_tokens_details.cached_tokens` is the part reused from an earlier request.
- While a long prompt is read, the stream carries a real event, `event: keepalive` with `{"type":"keepalive"}`, after every `G9_SSE_PING` seconds of silence (15). Codex counts events, not comment lines, and gives up on a stream that has none for five minutes. It has no `sequence_number`; clients ignore it.
- `POST /v1/responses/input_tokens` takes the same body and returns the count in `input_tokens`.

## Ollama: `/api/chat`, `/api/generate`

| Field | Maps to |
|---|---|
| `messages[].content`, `.images` (base64), `.thinking`, `.tool_calls`, `.tool_name` | the same chat as OpenAI |
| `tools` | OpenAI tools (same format) |
| `options.temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `repeat_last_n` | the sampler |
| `options.num_predict` | `max_tokens` (`-1` and `-2`: the server's limit) |
| `options.stop` | `stop` |
| `format`: `"json"` or a JSON schema | `response_format` |
| `think`: `true`, `false`, `"low"` / `"medium"` / `"high"` | thinking on or off; a level is the `reasoning_effort` (above) |
| `stream` (default `true`) | NDJSON lines; the last has `done: true`, `done_reason`, and the counts and durations |
| `system`, `prompt`, `images`, `raw` (generate) | a system turn and a user turn; `raw` tokenizes the prompt as is |
| `options.num_ctx`, `keep_alive`, `context`, `template` | ignored (the context is the server's `--ctx`) |
| `suffix` | 400 (no fill-in-the-middle) |

Replies: `message.content`, `message.thinking` (the reasoning), `message.tool_calls` with `arguments` as an object.
A streamed tool call arrives whole, in one line before the final one, as Ollama sends it. `/api/generate` with no
prompt answers `done_reason: "load"`, as Ollama does when it loads a model.

Not supported (501 with `{"error": ...}`): `/api/pull`, `/api/push`, `/api/create`, `/api/copy`, `/api/delete`,
`/api/embed`, `/api/embeddings`. Errors: `{"error": "message"}` with the HTTP status.

## Anthropic Messages: `/v1/messages`

| Field | Supported |
|---|---|
| `system` (string or text blocks), `messages` with string or block content | Yes |
| Blocks: `text`, `image` (base64 source), `tool_use`, `tool_result` (text content, `is_error`), `thinking` | Yes. `redacted_thinking` is dropped; `document` blocks, image URLs and images inside a `tool_result` get 400. |
| `tools` (client tools with `input_schema`) | Yes. Server tools (web search and so on) are left out, and the log names each type once. A tool with `defer_loading: true` (Claude Code's ToolSearch) is not in the prompt's tool list: its definition is written once, where a `tool_reference` first loads it, so the start of the prompt, and the state the server keeps for it, stay the same when a tool is loaded. The parser and the grammar know every tool. With Anthropic's own `tool_search_tool_*` in the list (not run here), all tools are listed. |
| `tool_choice`: `auto`, `any`, `none`, `{"type": "tool", "name"}`, `disable_parallel_tool_use` | Yes |
| `max_tokens` (required), `stop_sequences`, `temperature`, `top_p`, `top_k` | Yes |
| `seed` | A Ruby extension, not an Anthropic field: a top-level integer, the same sampler seed as the other APIs take. `null` counts as not sent; anything that is not a number gets 400. |
| `thinking`: `enabled` / `adaptive` / `disabled` | Thinking on or off. With [the Qwen thinking reserve](clients.md#thinking-budgets) active, `thinking.type=enabled` accepts a positive integer `thinking.budget_tokens` to start closing the thinking block earlier. Closing text also uses tokens. Without the field, the server's default is used (thinking on unless `--no-think`). |
| `output_config.effort` (or a top-level `reasoning_effort`) | Passed on as `reasoning_effort` (`off` / `none`: thinking off). `thinking: {"type": "disabled"}` always keeps thinking off (since 2.1.2). |
| `stream` | SSE: `message_start`, `content_block_start` / `_delta` / `_stop` (`thinking_delta`, `text_delta`, `input_json_delta`), `message_delta`, `message_stop`, and `ping` while waiting |
| `metadata`, `service_tier`, cache control | Ignored |

- `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` (with `stop_sequence` set), or `tool_use`.
- `usage.input_tokens` counts the prompt tokens processed. `cache_read_input_tokens` counts the prefix reused from the
  last request, so their sum is the prompt length.
- Thinking blocks carry an empty `signature`. Clients send them back, and the server reads them as earlier reasoning.
- Errors: `{"type": "error", "error": {"type": "invalid_request_error", "message"}}` (also `authentication_error`,
  `not_found_error`, `api_error`). A streamed reply that fails ends with an `error` event.

## Chat templates

By default prompts are written with the chat template in the GGUF. Three `g9-server` flags change that for the whole server:

| Flag | What it takes |
|---|---|
| `--chat-template T` | Jinja text, the path of a template file, or `chatml` |
| `--chat-template-file F` | Always a path |
| `--chat-template-kwargs JSON` | Default `chat_template_kwargs`, a JSON object such as `'{"preserve_thinking":true}'`. A request's own values win. |

- A flag wins over its variable (`G9_CHAT_TEMPLATE`, `G9_CHAT_TEMPLATE_FILE`, `G9_CHAT_TEMPLATE_KWARGS`; in Docker also `CHAT_TEMPLATE`, `CHAT_TEMPLATE_FILE`, `CHAT_TEMPLATE_KWARGS`). See [env.md](env.md#chat-templates).
- A missing or empty file, an unknown name, a template that does not parse, or kwargs that are not a JSON object stop the start with the reason.
- Muse Glimmer 1.5 has its own prompt renderer and never uses an override. NemoChonk uses one only if it writes the same tags as its built-in template. The log says when an override is not used.
- Replies are parsed by the template's format, so one with other thinking or tool-call tags than the model writes can leave those unread.

## Limits shared by all APIs

- One model per server. A multi-model setup runs one server per model behind a router.
- A tool call the model writes so that it cannot be read to its end is never handed out as a call. Not streamed, it
  comes back as text. Streamed, the reply ends with an error (OpenAI: an `error` chunk, or `response.failed` on `/v1/responses`; Ollama: an `{"error"}` line;
  Anthropic: an `error` event).
- Images need `--mmproj` and arrive as base64. Remote URLs are not fetched.
