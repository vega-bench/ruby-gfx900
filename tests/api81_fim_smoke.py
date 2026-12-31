"""FIM smoke on a warm Ruby server. Select with api81_smoke.py PORT --features fim."""

import http.client
import json
import os


COMPLETIONS = "/v1/completions"
GENERATE = "/api/generate"


def stream(client, path, body, media_type):
    headers = {"Content-Type": "application/json"}
    if client.key:
        headers["Authorization"] = "Bearer " + client.key
    conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=120)
    try:
        conn.request("POST", path, json.dumps(body), headers)
        with conn.getresponse() as response:
            assert response.status == 200, response.status
            assert response.headers.get_content_type() == media_type
            frames = []
            for line in response:
                line = line.strip()
                if media_type == "text/event-stream":
                    if not line.startswith(b"data:"):
                        continue
                    line = line[len(b"data:"):].lstrip()
                    if line == b"[DONE]":
                        frames.append("[DONE]")
                        continue
                if line:
                    frames.append(json.loads(line))
        return frames
    finally:
        conn.close()


def run(client):
    model = client.expect("GET", "/v1/models")["data"][0]["id"]
    prefix = "def add(a, b):\n    return "
    suffix = "\n\nassert add(2, 3) == 5\nassert add(3, 4) == 7\n"
    openai = dict(model=model, prompt=prefix, suffix=suffix, temperature=0, max_tokens=12)
    ollama = dict(model=model, prompt=prefix, suffix=suffix, stream=False,
                  options=dict(temperature=0, num_predict=12))

    for path, body in ((COMPLETIONS, openai), (GENERATE, ollama)):
        if client.key:
            client.expect("POST", path, body, status=401, headers={"Authorization": "Bearer invalid-fixture"})
        client.expect("POST", path, dict(body, suffix=123), status=400)
        client.expect("POST", path, dict(body, template="{{ .Prompt }}"), status=400)

    load = client.expect("POST", GENERATE, {"model": model, "prompt": "", "suffix": None})
    assert load["done"] and load["done_reason"] == "load"
    if os.getenv("RUBY_FIM_EXPECT_UNSUPPORTED") == "1":
        error = client.expect("POST", COMPLETIONS, dict(openai, stream=True), status=400)["error"]
        assert error["code"] == "unsupported_fim" and error["param"] == "suffix"
        error = client.expect("POST", GENERATE, dict(ollama, prompt="", stream=True), status=400)["error"]
        assert "unsupported" in error and "fill-in-the-middle" in error
        return

    whole = client.expect("POST", COMPLETIONS, openai)
    choice = whole["choices"][0]
    text, usage = choice["text"], whole["usage"]
    assert whole["object"] == "text_completion" and whole["model"] == model
    assert text and "<|fim_" not in text
    assert choice["finish_reason"] in ("stop", "length")
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    counts = [len(client.expect("POST", "/tokenize", {"content": s, "add_special": False, "parse_special": False})["tokens"])
              for s in (prefix, suffix)]
    assert usage["prompt_tokens"] - sum(counts) in (3, 4)  # three controls and the GGUF's optional BOS

    frames = stream(client, COMPLETIONS, dict(openai, stream=True, stream_options={"include_usage": True}),
                    "text/event-stream")
    assert frames[-1] == "[DONE]"
    assert frames[-2]["choices"] == [] and frames[-2]["usage"] == usage
    choices = [f["choices"][0] for f in frames[:-2]]
    assert "".join(c["text"] for c in choices) == text
    assert choices[-1]["finish_reason"] == choice["finish_reason"]

    whole = client.expect("POST", GENERATE, ollama)
    assert whole["done"] and whole["response"] == text
    assert whole["prompt_eval_count"] == usage["prompt_tokens"]
    assert whole["eval_count"] == usage["completion_tokens"]
    chunks = stream(client, GENERATE, dict(ollama, stream=True), "application/x-ndjson")
    assert chunks[-1]["done"] and chunks[-1]["done_reason"] == whole["done_reason"]
    assert all(not c["done"] for c in chunks[:-1])
    assert "".join(c["response"] for c in chunks) == text

    # Use the actual greedy first bytes as a stop, independent of the model's choice of insertion.
    stop = text[:12]
    stopped = stream(client, COMPLETIONS, dict(openai, stop=[stop], stream=True), "text/event-stream")
    assert stopped[-1] == "[DONE]"
    assert stopped[-2]["choices"][0]["finish_reason"] == "stop"
    assert all(f["choices"][0]["text"] == "" for f in stopped[:-1])
    stopped = stream(client, GENERATE, dict(ollama, stream=True, options=dict(ollama["options"], stop=[stop])),
                     "application/x-ndjson")
    assert stopped[-1]["done"] and stopped[-1]["done_reason"] == "stop"
    assert all(f["response"] == "" for f in stopped)

    if os.getenv("RUBY_FIM_EXTENDED") == "1":
        for before, after in (("", suffix), (prefix, ""), ("", "")):
            result = client.expect("POST", COMPLETIONS, dict(openai, prompt=before, suffix=after, max_tokens=1))
            assert result["usage"]["prompt_tokens"] >= 3
            assert result["usage"]["completion_tokens"] <= 1
        client.expect("POST", GENERATE, dict(ollama, prompt="", suffix="", options={"num_predict": 1}))
