# One worker at a time

By default, Ruby keeps multiple workers resident when the VRAM estimates allow it.
To reserve the cards for one model at a time, start the router with

```sh
RUBY_SINGLE_RESIDENT=1 ruby serve --host 127.0.0.1 --port 8080
```

Use the usual model names from `GET /v1/models`. A chat request or
`POST /ruby/load` for a different model waits for active requests to finish,
stops the old worker, then starts the requested one. Requests to the same
resident model can run concurrently. Embedding and reranking requests also
switch workers, so mixed workloads may see frequent reloads. When preloading
several models, only the last successful load stays resident.

Poll `GET /ruby/status` with the same authentication as other router calls.
Single-resident mode adds two fields to the existing response. For example,
during a first switch from a preloaded model the fields might be

```json
{
  "switch": {"source": "a", "target": "b", "phase": "draining"},
  "last_switch": {"source": null, "target": "a", "outcome": "ready", "seconds": 2.5}
}
```

The current switch is null when idle. Its phases are checking, draining,
loading and, if needed, restoring. A failed load triggers one attempt to
restore the previous worker. The requested call still fails even if restoration
succeeds. Check the per-model states and the last outcome (ready, restored
or failed). Seconds include time waiting for the transition lock. The last
switch is null before the first attempt. Manual unload and cooldown rejections
leave that record intact.

`RUBY_QUEUE_TIMEOUT` bounds the wait for another switch and active requests.
Each worker startup, including recovery, has its own `RUBY_LOAD_TIMEOUT`.
Size client timeouts accordingly.

Optionally set `min_available_mib` to a nonnegative integer on a model in
the registry. A positive value requires that much free host memory before
startup, after any previous worker has been unloaded (so switching away from a
host-RAM-heavy worker reclaims its memory first; if headroom is still
insufficient, the previous worker is restored). Linux MemAvailable and any
visible cgroup v2 limits apply. The check counts cached pages toward cgroup
usage and can reject a load even if pages are reclaimable. Missing telemetry
fails this check. Zero or omitted disables it. VRAM fit checks still apply.

Run the Linux tests with simulated workers and no weights or GPU:

```sh
python3 tests/models_test.py --only router_ports,router_body,router --no-gpu
```
