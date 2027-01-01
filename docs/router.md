# Queue, switching and recovery in `ruby serve`

`ruby serve` puts several models behind one address. These settings decide what happens when it is busy, when you switch models and when a
model's server crashes. All of them are environment variables, and you can use every action from the [web console](console.md).

| Setting | Default | What it does |
|---|---|---|
| `RUBY_ADMISSION_QUEUE` | off | `1`: requests wait for a free slot in the router, where you can move one up or cancel it |
| `RUBY_ADMISSION_QUEUE_LIMIT` | 64 | Waiting requests for each model. More get HTTP 429 |
| `RUBY_SWITCH_DRAIN_TIMEOUT` | 60 | Seconds a switch waits for running requests before it gives up and stays on the old model |
| `RUBY_AUTO_RESTART` | see below | `1`: the next request starts a crashed model again, with a growing pause. After three failures in a row it stops trying |
| `RUBY_BACKEND_KEY` | off | `1`: give each model server a private API key (written to `<RUBY_LOG_DIR>/.backend-key`, mode 0600; never in argv or logs) and send it on every backend request. Clients still authenticate to the router with its key. Enables keyed backends behind `ruby serve`: `X-Ruby-Session` prompt cache, Responses history/compaction, and the model list/snapshots endpoints. |
| `RUBY_BACKEND_API_KEY` | random | With `RUBY_BACKEND_KEY=1`, the private key to use instead of a random 32-byte hex key generated at router start. |

- **Waiting requests** move up one step every five seconds, so an old request is never passed over for good.
- **Switching** keeps both models loaded if they fit. If they don't, the old one finishes its requests first. If the new one fails to load, the
  old one comes back.
- **After a crash** Ruby never sends a request a second time, so a tool call can't run twice. Without the console, the next new request loads
  the model again, as in 2.2.3. With the console it waits for you, unless `RUBY_AUTO_RESTART=1`.

- **Backend key** (`RUBY_BACKEND_KEY=1`): the router writes a private key to `<RUBY_LOG_DIR>/.backend-key` and starts the model
  servers with `--api-key-file`; every proxied request carries `Authorization: Bearer <backend key>`. A model entry's own
  `--api-key`/`--api-key-file` wins. `G9_RESPONSES_STATE` and `G9_RESPONSES_COMPACT` stay in the model server's environment;
  `G9_RESPONSES_WS` is still dropped because the router has no WebSocket tunnel. Native snapshot requests
  (`/ruby/v1/capabilities`, `/slots`, `/cache`, `/telemetry`, `/scheduler`) accept a `?model=` query at the router to pick the
  backend; the query is not forwarded because the native handlers reject query parameters.

The rest of this page is for people who build on the router.

The authenticated loopback listener can call `ruby_ops.snapshot(router)` and
`ruby_ops.action(router, payload)`. Run switch calls on a request thread or
worker so a draining switch can wait while the listener still serves snapshots
and cancellation requests. The functions assume the caller has checked admin
authorization. See the [management API](model-management-api.md) for the
credentials the two legacy load and unload routes require.

## Snapshot and actions

The snapshot has `schema_version: 1`, an opaque `generations` token for every
registered model, a `models` map with `state`, `inflight`, and
`recovery_failures`, and the `default` model. `transition` is null or
`[source, target]`. `requests_total` counts all live records and `requests`
returns up to 256 in admission order. `queue_enabled` and `auto_restart` show
the configured modes.

Each live record has `id`, `model`, `generation`, `state`, `age_s`,
`priority`, `queue_ms`, `first_byte_ms`, `first_token_ms` and `timings`. IDs are assigned
by the router. Clients can correlate the response using `X-Ruby-Request-ID`.
States are `queued`, `running`, `responding`, and `cancelling`. Age and
timings are elapsed values. A queued request's generation describes the
model when it joined the queue. Its generation is refreshed when admitted.

```python
view = ruby_ops.snapshot(router)
ruby_ops.action(router, {"action": "promote", "id": queued_request_id})
ruby_ops.action(router, {"action": "cancel", "id": active_request_id})
ruby_ops.action(router, {
    "action": "switch",
    "model": "old",
    "target": "new",
    "generation": view["generations"]["old"],
})
```

Invalid actions, completed request IDs and stale switch generations raise
`ValueError`. A successful promotion sets queue priority to 1, with 0 the
default. Repeating it adds no priority. Cancel returns `state: "cancelling"`.
A cancelled queued request receives HTTP 409 without dispatch. Before
response headers, a cancelled active request can receive HTTP 409. An
already-started stream ends by disconnect, without a fabricated success
frame. Cancelling does not unload the model. A cold load already reserved
by the router may finish, even when its initiating request is cancelled.
The backend still owns completion and cleanup for its slot.

Switch actions return `action`, `outcome`, `mode`, `code`, `model`, `target`,
`default`, and fresh source and target `generations`. A successful selection invalidates
the source token, even when the source stays resident. Outcomes are
`switched`, `blocked`, `failed`, `restored`, or `rollback_failed`.
A switch uses registered chat launch settings. If both models fit, the
old model stays resident and the target becomes the default. Otherwise,
the router stops admitting work to the affected models, waits for the
source's active leases to finish, and attempts the target launch. It does
not cancel requests to force a switch or evict unrelated models. A drain
timeout resumes admission on the source. If the target fails, Ruby tries
the saved source launch. Reloading a process can lose its cached
conversation state. Explicit model requests keep their normal routing
semantics after the transition.

`RUBY_ADMISSION_QUEUE=1` enables per-model admission based on configured
slots. `RUBY_ADMISSION_QUEUE_LIMIT` defaults to 64 waiting requests per model
and admission rejects excess requests with HTTP 429. Waiting requests gain a
priority step every five seconds. `RUBY_SWITCH_DRAIN_TIMEOUT` defaults to 60
seconds. With `RUBY_AUTO_RESTART=1`, a later request can start a dead backend
after its backoff. Three failures without a sustained healthy run quarantine
it. With the setting unset, an inference-only deployment keeps the 2.2.3
behaviour of loading the model on the next new request after a crash.
Enabling the web console defaults to manual recovery. Explicit
`RUBY_AUTO_RESTART=0` selects manual recovery in either mode. The
operator can reload a saved launch. In-flight requests are never replayed.

Set `router.ops.collect_timings = True` before serving the console to enable
the timing fields and keep the last 128 completed records in `recent`.
`queue_ms` includes waits for slot, capacity and model readiness.
`first_byte_ms` is time from router admission to upstream response headers
and includes queue time. It does not measure the first generated token.
For streamed OpenAI chat, `first_token_ms` measures arrival of the first
nonempty content, reasoning or tool delta, including the queue wait. Role
headers and empty frames do not count. The router reads complete SSE
lines up to 64 KiB. For streamed timings and buffered OpenAI chat
responses up to 2 MiB, `timings` can contain
`prompt_n`, `prompt_ms`, `cache_n`, `predicted_n`, `predicted_ms`, and
`draft: {max_depth, mtp: {drafted, accepted}}`. This does not retain message
bodies, tool arguments, log text, credentials or file paths. Missing
durations are null and missing backend counters are omitted.

## Inference errors and editor aliases

Router errors add `error.ruby_code`, `error.request_id`, and `error.remedy`.
The response includes `X-Ruby-Request-ID`, `X-Ruby-Error-Code`, and
`X-Ruby-Remedy` where the router has error metadata. Forwarded backend
errors preserve their original response body and can include these headers.
Standard strict declarations continue through the backend, with
`X-Ruby-Strict-Mode: backend-dependent` on the response for supported wire
shapes. Use `X-Ruby-Require-Strict: 1` to explicitly require verified strict
enforcement. 2.2.4's router cannot verify that requirement and returns
`strict_unavailable` before dispatch, including for streaming requests.

```json
{"model": "code", "input_prefix": "return ", "input_suffix": "\n", "n_predict": 16, "stop": ["\n"], "stream": true}
```

Send this llama.vim shape to `POST /infill`. Native SSE events carry
`content` and `stop`. Without streaming the response is one JSON object.
The existing backend accepts a single prefix and suffix. Nonempty
`input_extra` returns a validation error.

```json
{"model": "code", "prompt": "return ", "suffix": "\n", "max_tokens": 16, "stop": ["\n"], "stream": true}
```

Send this Continue shape to `POST /fim/completions` or
`POST /v1/fim/completions`. It returns OpenAI completion choices and SSE
framing, including `[DONE]` on success. Both shapes use normal inference
authentication, pass empty sides through verbatim and reuse the backend's
existing FIM implementation and unsupported-model error.
