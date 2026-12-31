# Responses over WebSocket

The same Responses API over one open socket. On a local network HTTP does the same job
and no speed gain has been measured, so this is only for clients that want a socket. It
does not work through `ruby serve`; run `g9-server` directly.

Enable the WebSocket transport with `G9_RESPONSES_WS=1` and an API key. It is
off by default, and the server does not start with the switch and no key.
Upgrades use the same Bearer or `x-api-key` check as HTTP and refuse browser
Origin headers. The key travels in the clear, as with HTTP: keep the port on
your own network.

Connect to `ws://127.0.0.1:8080/v1/responses` with the Ruby API key in the
Authorization header. Send one JSON object in a text message.

```json
{"type":"response.create","model":"ruby","input":"Reply with one short greeting.","store":false,"max_output_tokens":48}
```

The socket returns JSON objects with the same Responses events and sequence
numbers as HTTP SSE. Read through `response.completed`, `response.incomplete`,
`response.failed`, or the request-scoped `error` before sending a new turn.
While a turn is quiet (a long prompt being read) a `{"type":"keepalive"}` event
comes every 15 seconds (`G9_SSE_PING`), because Codex gives up after five silent
minutes. It has no sequence number; ignore it.

Continue on the same socket by supplying the most recent successful response
ID and only the new input items. Provide current instructions and tools on
each create. With `store:false`, Ruby keeps at most 4 MiB of history for the
last successful turn on that connection. It drops the history on disconnect.
On `previous_response_not_found`, start a fresh turn with full input.

```json
{"type":"response.create","model":"ruby","previous_response_id":"resp_example","input":"Make it even shorter.","store":false}
```

A create with `generate:false` validates the request and returns an empty
response with an ID and zero generation usage. Closing the socket cancels
active generation. After `response.created`, Codex can send the following
event to interrupt a turn. Ruby acknowledges it and emits
`response.incomplete` with reason `interrupted`.

```json
{"type":"response.interrupt","response_id":"resp_example","mode":"discard_partial_items"}
```

With the switch off, or with four sockets open, an upgrade gets `426` and Codex goes on
over HTTP at once. Each socket runs one turn at a time. A JSON message may be 4 MiB:
a chat with several inline images can be larger and needs HTTP. The underlying parser caps assembled input at 16 MiB. Sockets have
a five-minute idle limit and one-hour lifetime. Ruby supports the implicit
default stream. Named lanes and steering are outside this interface.

For stored responses, enable the Responses state feature and send the same
private `X-Ruby-Session` header on the upgrade as on HTTP requests. `store:true`
without the feature or the header is answered with `store:false`.

## Codex provider example

Set the model name to your server's configured alias.

```toml
model_provider = "ruby"
model = "ruby"

[model_providers.ruby]
name = "Ruby"
base_url = "http://127.0.0.1:8080/v1"
env_key = "RUBY_API_KEY"
wire_api = "responses"
supports_websockets = true
```

See the [Responses WebSocket guide](https://developers.openai.com/api/docs/guides/websocket-mode),
[Codex configuration reference](https://developers.openai.com/codex/config-reference)
and [Codex WebSocket client](https://github.com/openai/codex/blob/main/codex-rs/codex-api/src/endpoint/responses_websocket.rs).

Run `build/bin/g9-responses-ws-test` for the model-free checks. The opt-in
`build/bin/g9-responses-ws-test --live PORT` checks a warm authenticated
server using `RUBY_API_KEY`. The shared smoke runner selects it with
`--features ws`. Set `RUBY_WS_TEST_BIN` for binaries outside `build/bin`.
