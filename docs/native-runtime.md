# Native runtime snapshots

Ruby serves authenticated JSON snapshots on the same listener as chat. Use the
server API key in the `Authorization: Bearer` or `x-api-key` header. With a key
configured, Ruby returns `401` for missing or invalid credentials. With no key
configured, these endpoints return `403`. The key applies to the whole server,
so grant it only to clients that may see process-wide runtime data.

     curl --fail --silent --show-error \
       -H "Authorization: Bearer $RUBY_API_KEY" \
       http://127.0.0.1:8080/ruby/v1/scheduler

All five GET endpoints return `Cache-Control: no-store`. Query parameters
return `400`. Each object includes `schema_version: 1`. Behind `ruby serve`,
start the router with `RUBY_BACKEND_KEY=1`; a `?model=NAME` query selects the
backend there and is not forwarded, since these endpoints reject query
parameters.

| Path | Data |
| --- | --- |
| `/ruby/v1/capabilities` | Loaded architecture, context tokens per slot, actual slot capacity, vision and video availability, and whether KV is in host memory. |
| `/ruby/v1/slots` | Up to 64 slot ordinals and their current busy flags. `truncated` indicates that additional slots exist. An ordinal identifies a backend position for this server run. |
| `/ruby/v1/cache` | Prompt tokens processed and reused, counted separately by the inference pipeline, and the totals of the [session prompt cache](prompt-cache.md): keyed requests, hits and tokens reused, resets (`invalidations`), and how many of the `namespace_limit` scopes are in use. |
| `/ruby/v1/telemetry` | In-flight, completed and failed engine calls, and generated tokens. A cancellation that returns normally follows the inference pipeline's completed-call counter. |
| `/ruby/v1/scheduler` | Actual slot capacity, observed occupied slots, and in-flight engine calls. `busy_slots` is null if the slot sample is truncated. |

Example snapshots from a two-slot server:

```json
{"architecture":"qwen35","context_tokens":8192,"slot_capacity":2,"vision":false,"video":false,"kv_host":false,"schema_version":1}
{"slot_capacity":2,"slots":[{"slot":0,"busy":true},{"slot":1,"busy":false}],"truncated":false,"schema_version":1}
{"prompt_tokens_processed":432,"prompt_tokens_reused":118,"keyed_requests":2,"keyed_hits":1,"keyed_tokens_reused":96,"invalidations":0,"evictions":0,"namespaces":1,"namespace_limit":128,"schema_version":1}
{"requests_inflight":1,"requests_completed":3,"requests_failed":0,"generated_tokens":42,"schema_version":1}
{"slot_capacity":2,"busy_slots":1,"requests_inflight":1,"schema_version":1}
```

Counters are process-wide and reset on restart. In-flight calls include work
waiting for the engine and work returning to the HTTP handler. Slots and
counters are sampled independently during live activity. There are no request
identifiers, request contents, per-request token lengths, paths, or credentials
in these snapshots.

Use the existing `/metrics` endpoint for Prometheus dashboards and
`/v1/models` for model discovery. Existing clients can keep using these
endpoints without changes.
