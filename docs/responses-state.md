# Optional Responses history

Ruby defaults to stateless requests. With storage off, `store` remains accepted and the response reports `store: false`. Send the whole conversation in `input`. There is no disk database.

This is a Ruby extension, not OpenAI's storage: `store` must be `true` in the request (OpenAI stores by default), a session header is needed, and nothing survives a restart. An unchanged OpenAI client that relies on `previous_response_id` will not work. Codex sends its whole history each time and gains nothing from it. It does not work through `ruby serve`, whose model servers have no key: run `g9-server` directly.

To enable temporary server memory set `G9_RESPONSES_STATE=1` and configure the usual server API key, preferably with `--api-key-file`. Startup fails if the key is absent. Use a trusted, encrypted transport beyond loopback. Give each client session its own secret generated from 32 random bytes, encoded as 64 lowercase hexadecimal characters. Send it once per request in `X-Ruby-Session` alongside the normal API credentials. Never put it in the URL, model input, metadata, logs or shared cache keys. Redact both headers at proxies. Anyone with both credentials can act as that session.

## Example

This example uses the OpenAI Python SDK and a running local server. Set `RUBY_API_KEY` and `RUBY_MODEL` in the client environment. Keep the same session secret across calls in this conversation.

```python
import os
import secrets
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ["RUBY_API_KEY"],
    default_headers={"X-Ruby-Session": secrets.token_hex(32)},
)
model = os.environ["RUBY_MODEL"]
first = client.responses.create(
    model=model, input="My project is named Violet.", store=True,
    instructions="Acknowledge in two words.",
)
saved = client.responses.retrieve(first.id)
answer = client.responses.create(
    model=model, previous_response_id=saved.id,
    input="What was the project name?", store=False,
)
print(answer.output_text)
client.responses.delete(first.id)
```

Every write needs an explicit `store: true`. Without the session header the reply is given but not stored, and says `store: false`. A read-only continuation with `store: false` or omitted storage can use a parent but creates no retrievable child. `POST /v1/responses/input_tokens` expands the same history without storing anything. Whole and SSE replies retain the same final object, including usage and any returned reasoning. Failed generation and known disconnects do not publish new history. A length-limited reply may be stored as `incomplete`.

A continuation uses the parent's expanded input items, the parent's output items and the new input in that order. Function and custom tool calls, call IDs, reasoning and tool results retain their original order. To return a tool result, pass an input array such as `[{"type":"function_call_output","call_id":"call_…","output":"ok"}]`. The client runs the tool. Resend current top-level instructions and tool definitions as needed. Explicit system and developer messages in the input remain history. No automatic truncation, background execution, conversation objects, prompt references or item references are supported.

## Limits and lifecycle

- One process holds up to 256 snapshots and 32 MiB in total, up to 32 snapshots and 4 MiB per session. Limits count serialized input, final response, session and ID. History can contain sensitive content such as inline images. An entry lives 15 minutes from its last use (reading it or continuing from it). The one used longest ago is evicted first. Restart clears everything. Route related requests to the same server.
- `GET /v1/responses/{id}` returns the stored envelope. `DELETE /v1/responses/{id}` removes that snapshot. Already saved children contain their own copies. Delete each one if needed. If the client deletes a parent while its child is being generated, the child's reply is given but not stored (`store: false`). A parent that only expired meanwhile does not matter. Concurrent reads use a consistent snapshot.
- Bad inputs, a malformed session header, or `previous_response_id` without one return 400. Invalid API credentials return 401. Absent, expired, evicted, deleted and other-session lookups return 404. A request whose input, instructions and tools are too large to be stored returns 413 before anything is generated. A reply that turns out too large is given but not stored. A failure after SSE headers produces a failure event. No secrets are required in request bodies.
- Session history is independent of accelerator KV reuse. This feature does not guarantee prompt cache hits.
