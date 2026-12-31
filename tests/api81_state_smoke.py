"""Opt-in warm-server checks. Requires authentication and G9_RESPONSES_STATE=1."""
import secrets


def run(client):
    root = "/v1/responses"
    owner = {"X-Ruby-Session": secrets.token_hex(32)}
    other = {"X-Ruby-Session": secrets.token_hex(32)}
    prompt = dict(model="m", input="Answer with one word: blue.", max_output_tokens=16,
                  temperature=0, store=True, instructions="Keep your answer short.")
    assert client.expect("POST", root, prompt)["store"] is False   # no session: answered, not stored
    first = client.expect("POST", root, prompt, headers=owner)
    assert first["store"] is True and first["status"] in ("completed", "incomplete")
    path = root + "/" + first["id"]
    assert client.expect("GET", path, headers=owner) == first
    client.expect("GET", path, status=404, headers=other)
    client.expect("DELETE", path, status=404, headers=other)
    follow = dict(model="m", previous_response_id=first["id"], input="What color?",
                  max_output_tokens=12, temperature=0, store=False)
    client.expect("POST", root, follow, status=404, headers=other)
    explicit = dict(follow)
    explicit.pop("previous_response_id")
    explicit["input"] = [{"role": "user", "content": prompt["input"]}, *first["output"],
                         {"role": "user", "content": follow["input"]}]
    count = root + "/input_tokens"
    assert client.expect("POST", count, follow, headers=owner) == client.expect("POST", count, explicit, headers=owner)
    answer = client.expect("POST", root, follow, headers=owner)
    assert answer["store"] is False and answer["previous_response_id"] == first["id"]
    assert answer["instructions"] is None
    client.expect("GET", root + "/" + answer["id"], status=404, headers=owner)
    # Only the ephemeral fixture this run created is removed.
    deleted = client.expect("DELETE", path, headers=owner)
    assert deleted == {"object": "response.deleted", "deleted": True, "id": first["id"]}
    client.expect("GET", path, status=404, headers=owner)
    client.expect("POST", count, follow, status=404, headers=owner)

    # An SSE terminal object must round-trip just like a nonstreamed response.
    import json
    headers = dict(owner, **{"Content-Type": "application/json"})
    if client.key:
        headers["Authorization"] = "Bearer " + client.key
    client.conn.request("POST", root, json.dumps(dict(prompt, stream=True)), headers)
    with client.conn.getresponse() as response:
        assert response.status == 200
        events = [json.loads(line[5:]) for line in response if line.startswith(b"data:")]
    terminal = [e["response"] for e in events if e["type"] in ("response.completed", "response.incomplete")]
    assert len(terminal) == 1 and terminal[0]["store"] is True
    assert events[0]["response"]["id"] == terminal[0]["id"]
    path = root + "/" + terminal[0]["id"]
    assert client.expect("GET", path, headers=owner) == terminal[0]
    client.expect("DELETE", path, headers=owner)
