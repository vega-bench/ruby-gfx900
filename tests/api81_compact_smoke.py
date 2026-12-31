"""Opt-in warm Qwen check for the combined #81 build, with G9_RESPONSES_COMPACT=1."""
import json
import secrets


def run(client):
    route = "/v1/responses"
    model = client.expect("GET", "/v1/models")["data"][0]["id"]
    session = {"X-Ruby-Session": secrets.token_hex(32)}
    old, middle, last = ({"role": "user", "content": text} for text in
                         ("Find the ticket.", "Remember the resolved ticket.", "Say OK."))
    system = {"role": "system", "content": "Reply briefly."}
    developer = {"role": "developer", "content": "Use the latest user request."}
    call = {"type": "function_call", "call_id": "example", "name": "read", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "example", "output": "Ticket 606 resolved."}
    filler = {"role": "assistant", "content": "Progress note about the ticket. " * 400}
    history = [system, developer, old, filler, middle, call, result, last]
    body = dict(model=model, input=history, store=False)
    original = client.expect("POST", route + "/input_tokens", body, headers=session)["input_tokens"]
    answer = client.expect("POST", route + "/compact", body, headers=session)
    assert answer["object"] == "response.compaction" and answer["usage"]["input_tokens"] == original
    assert answer["usage"]["output_tokens"] == 0
    window = answer["output"]
    assert window[:3] == history[:3] and window[-4:] == history[-4:]
    assert window[3]["type"] == "compaction" and window[3]["encrypted_content"]
    replay = dict(body, input=window)
    smaller = client.expect("POST", route + "/input_tokens", replay, headers=session)["input_tokens"]
    assert smaller < original
    client.expect("POST", route + "/input_tokens", replay, status=400,
                  headers={"X-Ruby-Session": secrets.token_hex(32)})
    client.expect("POST", route + "/compact", dict(body, store=True), status=400, headers=session)
    client.expect("POST", route + "/compact", dict(body, input=[last]), status=400, headers=session)
    client.expect("POST", route + "/compact", dict(body, input=[middle, result, last]), status=400, headers=session)
    auto = dict(body, temperature=0, max_output_tokens=16, stream=True,
                context_management=[{"type": "compaction", "compact_threshold": (original + smaller) // 2}])
    headers = dict(session, **{"Content-Type": "application/json"})
    headers["Authorization"] = "Bearer " + client.key
    client.conn.request("POST", route, json.dumps(auto), headers)
    with client.conn.getresponse() as response:
        assert response.status == 200
        events = [json.loads(line[5:]) for line in response if line.startswith(b"data:")]
    emitted = [e["item"] for e in events if e["type"] == "response.output_item.done"
               and e["item"]["type"] == "compaction"]
    assert len(emitted) == 1
    terminal = [e["response"] for e in events if e["type"] in ("response.completed", "response.incomplete")]
    assert len(terminal) == 1 and terminal[0]["output"][0] == emitted[0]
    resumed = dict(body, input=[*history, *terminal[0]["output"], last])
    client.expect("POST", route + "/input_tokens", resumed, headers=session)
    client.expect("POST", route + "/input_tokens", dict(resumed, input=resumed["input"][1:]),
                  status=400, headers=session)
    trigger = dict(body, input=[*history, {"type": "compaction_trigger"}])
    compact_only = client.expect("POST", route, trigger, headers=session)
    assert compact_only["status"] == "completed" and compact_only["usage"]["output_tokens"] == 0
    assert [item["type"] for item in compact_only["output"]] == ["compaction"]
    client.expect("POST", route + "/input_tokens", dict(body, input=[*compact_only["output"], last]), headers=session)
    plain = client.expect("POST", route, dict(body, input="Say OK.", max_output_tokens=12), headers=session)
    assert all(item["type"] != "compaction" for item in plain["output"])
