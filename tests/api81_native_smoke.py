"""Native runtime contract checks for the shared API81 warm-server runner."""

import http.client
import json
import os


BASE = "/ruby/v1/"
FIELDS = {
    "capabilities": {"architecture", "context_tokens", "slot_capacity", "vision", "video", "kv_host"},
    "slots": {"slot_capacity", "slots", "truncated"},
    "cache": {"prompt_tokens_processed", "prompt_tokens_reused", "keyed_requests", "keyed_hits", "keyed_tokens_reused",
              "invalidations", "evictions", "namespaces", "namespace_limit"},
    "telemetry": {"requests_inflight", "requests_completed", "requests_failed", "generated_tokens"},
    "scheduler": {"slot_capacity", "busy_slots", "requests_inflight"},
}


def request(port, method, path, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.getheader("Cache-Control"), json.load(response)
    finally:
        connection.close()


def nonnegative_int(value):
    return type(value) is int and value >= 0


def run(client):
    key = os.environ.get("RUBY_API_KEY")
    if not key:
        raise RuntimeError("native smoke requires RUBY_API_KEY for the shared server")

    snapshots = {}
    for endpoint, fields in FIELDS.items():
        path = BASE + endpoint
        status, _, body = request(client.port, "GET", path)
        assert status == 401 and "error" in body, endpoint
        status, cache_control, body = request(client.port, "GET", path, {"x-api-key": key})
        assert status == 200 and cache_control == "no-store", endpoint
        assert set(body) == fields | {"schema_version"}, endpoint
        assert type(body["schema_version"]) is int and body["schema_version"] == 1, endpoint
        snapshots[endpoint] = body

    auth = {"Authorization": "Bearer " + key}
    marker = "native-smoke-private-marker"
    assert request(client.port, "GET", BASE + "cache", {"x-api-key": key + "-invalid"})[0] == 401
    status, _, body = request(client.port, "GET", BASE + "cache?ignore=" + marker, auth)
    assert status == 400 and marker not in json.dumps(body)
    assert request(client.port, "POST", BASE + "cache", auth)[0] in (404, 405)

    caps, slots, scheduler = (snapshots[name] for name in ("capabilities", "slots", "scheduler"))
    assert caps["architecture"] in {"qwen35", "inkling", "flint", "muse-glimmer"}
    assert nonnegative_int(caps["context_tokens"]) and caps["context_tokens"] > 0
    assert all(type(caps[name]) is bool for name in ("vision", "video", "kv_host"))
    assert not caps["video"] or caps["vision"]
    capacity = caps["slot_capacity"]
    assert nonnegative_int(capacity) and capacity > 0
    assert slots["slot_capacity"] == capacity == scheduler["slot_capacity"]
    assert len(slots["slots"]) == min(capacity, 64)
    assert slots["truncated"] is (capacity > 64)
    for index, row in enumerate(slots["slots"]):
        assert set(row) == {"slot", "busy"} and row["slot"] == index and type(row["busy"]) is bool
    if slots["truncated"]:
        assert scheduler["busy_slots"] is None
    else:
        assert nonnegative_int(scheduler["busy_slots"]) and scheduler["busy_slots"] <= capacity
    assert nonnegative_int(scheduler["requests_inflight"])
    for endpoint in ("cache", "telemetry"):
        assert all(nonnegative_int(snapshots[endpoint][field]) for field in FIELDS[endpoint])

    assert request(client.port, "GET", "/health")[0] == 200
    models = client.expect("GET", "/v1/models")
    assert models["object"] == "list" and models["data"]
    assert models["data"][0]["n_ctx"] == caps["context_tokens"]
    assert isinstance(client.expect("GET", "/slots"), list)
