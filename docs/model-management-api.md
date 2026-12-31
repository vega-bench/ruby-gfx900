# Ruby model management API

The authenticated `/ruby/v1/models` API describes which models are configured and which are loaded. It is available on `ruby serve`, the native chat server, and native embedding/rerank-only servers. The OpenAI-compatible `/v1/models` API keeps its existing response.

Set the server's normal API key before using these routes. Send it as `Authorization: Bearer ...`; the chat server and router also accept `x-api-key`. An unkeyed server answers 401. Responses from the management handlers have `Cache-Control: no-store`.

```sh
curl -H "Authorization: Bearer $RUBY_API_KEY" "$RUBY_URL/ruby/v1/models"
curl -H "Authorization: Bearer $RUBY_API_KEY" "$RUBY_URL/ruby/v1/models/qwen"
```

The inventory returns `schema_version: 1`, a `data` array, and the server's `lifecycle` capabilities. Detail returns the same model record under `model`. Each record contains:

- `id` is the published model ID. Copy it from the inventory and URL-encode it as one path component. Lookups are case-sensitive. A missing ID returns 404. If two models on the same native server share a published ID, detail returns 409.
- `kind` is `chat`, `embedding`, or `rerank`.
- `state` is `ready` for a startup-loaded model. On the router, `unloaded`, `loading`, `stopping`, and `failed` may also appear. Filter for `ready` to see loaded models.
- `context_tokens` is the effective context on a native server, or the configured context on a router. Router entries with automatic context report `null`.

## Admit an existing local model

Model administration is off by default. Ordinary inference can still load a model on demand with the normal API key. In 2.2.4, enabling administration requires the separate admin key on the older `POST /ruby/load` and `POST /ruby/unload` routes too. Update existing automation to send both credentials. With the console enabled and administration disabled, those two manual operations return HTTP 403. With both features disabled, these routes keep the 2.2.3 authentication rules.

On the router only, set `RUBY_MODEL_ADMIN=1` and a nonempty `RUBY_MODEL_ADMIN_KEY` distinct from the normal API key at startup. Both credentials are required for a lifecycle request. Supply the admin credential only in `X-Ruby-Model-Admin-Key`. No body or query parameters are accepted.

```sh
curl -X POST \
  -H "Authorization: Bearer $RUBY_API_KEY" \
  -H "X-Ruby-Model-Admin-Key: $RUBY_MODEL_ADMIN_KEY" \
  "$RUBY_URL/ruby/v1/models/qwen/load"
```

The router checks that the exact registry ID has its configured local files and uses its normal capacity estimate and backend startup checks. Cold admission of entries with custom launch arguments or environment overrides is unsupported. A model that is already ready returns its record without restarting. If another transition is busy or the placement requires freeing a reservation, the router returns 409 immediately. A startup failure returns 503 without backend logs. Admission does not pin the model. Normal inference and idle policies can still change the inventory.

The new routes do not download, register, replace, or unload models. There is no safe drain contract that covers in-flight work and process-local response or cache state. `POST /ruby/v1/models/{id}/unload` returns 501 on an authenticated, opted-in router for a known model. A native server returns 501 for lifecycle POSTs because its models are fixed at startup. On a router, a disabled admin configuration returns 501, and a wrong or missing admin credential when enabled returns 403. A [console switch](router.md) is a separate operation with an explicit source, destination and generation check.

## Checks

Run `python3 tests/api81_management_test.py` for router HTTP checks with stubbed launches and simulated capacity. The native fixture `tests/api81_management_cpu.cpp` builds with the vendored cpp-httplib and nlohmann headers and exercises loopback routes with synthetic inventory. The combined keyed-server smoke is `python3 tests/api81_smoke.py PORT --features management` with `RUBY_API_KEY` set in the environment.
