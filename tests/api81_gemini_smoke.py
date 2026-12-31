"""Opt-in loopback checks for the coordinator's already running Ruby server."""
import http.client
import json
from urllib.parse import quote


def run(client):
    root = "/v1beta/models"
    model, = client.expect("GET", root)["models"]
    path = "/v1beta/" + quote(model["name"], safe="/")
    assert client.expect("GET", path) == model
    assert {"generateContent", "streamGenerateContent", "countTokens"} <= set(model["supportedGenerationMethods"])
    client.expect("GET", path + "-missing", status=404)
    headers = {"Content-Type": "application/json"}
    if client.key:
        no_bearer = {"Authorization": "Bearer invalid-fixture"}
        client.expect("GET", root, status=401, headers=no_bearer)
        headers["x-goog-api-key"] = client.key
        client.expect("GET", root, headers={**no_bearer, **headers})
        client.expect("GET", "/v1/models", status=401, headers={**no_bearer, **headers})

    req = {"contents": [{"role": "user", "parts": [{"text": "Reply only OK."}]}],
           "generationConfig": {"maxOutputTokens": 16, "temperature": 0,
                                "thinkingConfig": {"thinkingBudget": 0}}}
    count = path + ":countTokens"
    remote = {"contents": [{"parts": [{"fileData": {"fileUri": "https://invalid.example/x"}}]}]}
    assert client.expect("POST", count, remote, 400)["error"]["status"] == "INVALID_ARGUMENT"
    client.expect("POST", path + ":generateContent", dict(req, cachedContent="x"), 400)
    client.expect("POST", count, dict(req, safetySettings=[]))
    tokens = client.expect("POST", count, req)["totalTokens"]
    assert tokens > 0
    assert client.expect("POST", count, {"generateContentRequest": dict(req, model=model["name"])})["totalTokens"] == tokens

    def verify(events):
        assert events and events[0]["responseId"]
        assert all(e["responseId"] == events[0]["responseId"] for e in events)
        candidates = [e["candidates"][0] for e in events]
        assert all(c["content"]["role"] == "model" for c in candidates)
        assert any(p.get("text") for c in candidates for p in c["content"]["parts"])
        assert all("finishReason" not in c for c in candidates[:-1])
        assert candidates[-1]["finishReason"] in ("STOP", "MAX_TOKENS")
        usage = events[-1]["usageMetadata"]
        assert usage["promptTokenCount"] == tokens
        assert usage["totalTokenCount"] == tokens + usage["candidatesTokenCount"]

    verify([client.expect("POST", path + ":generateContent", req)])
    conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=120)
    try:
        conn.request("POST", path + ":streamGenerateContent?alt=sse", json.dumps(req), headers)
        with conn.getresponse() as res:
            assert res.status == 200 and res.getheader("Content-Type").startswith("text/event-stream")
            events = []
            for line in res:
                if line.strip() and not line.startswith(b":"):
                    assert line.startswith(b"data: ")
                    events.append(json.loads(line[6:]))
            assert len(events) >= 2
            verify(events)
    finally:
        conn.close()
