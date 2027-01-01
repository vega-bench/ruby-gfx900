#!/usr/bin/env python3
"""tests/contract.py PORT NAME GOLDEN.json OUTDIR [--bless]: layer C against a running g9-server.
Prints one line a check: PASS|FAIL check-name detail. Exact checks only: golden replies at temperature 0, streamed text
equal to the non-streamed text, no special tokens or tool markup in any reply field."""
import http.client, json, socket, sys, time

port, name, golden_path, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
bless = "--bless" in sys.argv
BAD = ["<|", "|>", "<think>", "</think>", "<tool_call", "</tool_call>", "<parameter", "</parameter>", "<function", "[TOOL_CALLS]"]
PROMPTS = [
    "What is the capital of France? One word.",
    'Reply with only this JSON: {"ok": true}',
    "Count from 1 to 5, separated by commas.",
    "Reply with the single word: end",
    "Translate 'good morning' into Spanish. Reply with the translation only.",
]
THINK_PROMPT = "What is 17 + 25? Reply with the number only."


def say(ok, check, detail=""):
    print(("PASS" if ok else "FAIL"), f"C.{name}.{check}", str(detail).replace("\n", "\\n")[:160], flush=True)


def req(method, path, body=None, timeout=600, conn=None, headers=None):
    c = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    c.request(method, path, body if isinstance(body, (bytes, str)) or body is None else json.dumps(body), h)
    r = c.getresponse()
    data = r.read()
    if conn is None:
        c.close()
    return r.status, dict(r.getheaders()), data


def chat(q, think, stream, max_tokens=256):
    body = {"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0,
            "stream": stream, "chat_template_kwargs": {"enable_thinking": think}}
    if stream:
        body["stream_options"] = {"include_usage": True}
    st, _, data = req("POST", "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {data[:200]!r}")
    if not stream:
        j = json.loads(data)
        ch = j["choices"][0]
        m = ch["message"]
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "finish": ch.get("finish_reason"),
                "usage": j.get("usage") or {}}
    content, reasoning, finish, usage, done = "", "", None, {}, False
    for line in data.split(b"\n"):
        line = line.strip()
        if line == b"data: [DONE]":
            done = True
            continue
        if not line.startswith(b"data: "):
            continue
        j = json.loads(line[6:])
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices") or []:
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            finish = ch.get("finish_reason") or finish
    return {"content": content, "reasoning": reasoning, "finish": finish, "usage": usage, "done": done}


def clean(s):
    return not any(b in s for b in BAD)


try:
    gold = json.load(open(golden_path))
except (OSError, ValueError):
    gold = {}
new = {}

# C1: golden replies, thinking off; non-streamed and streamed
for i, q in enumerate(PROMPTS):
    key = f"nothink-{i}"
    try:
        a = chat(q, False, False)
        b = chat(q, False, True)
    except Exception as e:
        say(False, f"golden.{key}", f"request failed: {e}")
        continue
    new[key] = {"prompt": q, "content": a["content"]}
    if bless:
        say(True, f"golden.{key}", f"blessed {a['content']!r}")
    elif key not in gold:
        say(False, f"golden.{key}", f"no golden reply (run with --bless and review); got {a['content']!r}")
    else:
        say(a["content"] == gold[key]["content"], f"golden.{key}", f"got {a['content']!r} want {gold[key]['content']!r}")
    say(b["content"] == a["content"], f"stream-equal.{key}", f"stream {b['content']!r} plain {a['content']!r}")
    say(clean(a["content"]) and clean(b["content"]) and a["content"].strip() != "", f"no-markers.{key}", repr(a["content"][:80]))
    if name.startswith("inkling"):   # Inkling's template has no "off": thinking off is reasoning_effort 0, a short reasoning
        say(a["usage"].get("completion_tokens", 1e9) < 200 and a["reasoning"] == b["reasoning"], f"effort0-reasoning-short.{key}",
            f"{a['usage'].get('completion_tokens')} tokens: {a['reasoning'][:60]!r}")
    else:
        say(a["reasoning"] == "" and b["reasoning"] == "", f"no-reasoning-when-off.{key}", repr(a["reasoning"][:80]))
    say(a["finish"] == "stop" and b["finish"] == "stop", f"finish.{key}", f"{a['finish']} / {b['finish']}")
    ua, ub = a["usage"], b["usage"]
    say(ua.get("prompt_tokens", 0) > 0 and ua.get("completion_tokens", 0) > 0 and ua.get("total_tokens") == ua.get("prompt_tokens", 0) + ua.get("completion_tokens", 0)
        and ub.get("completion_tokens") == ua.get("completion_tokens"), f"usage.{key}", f"plain {ua} stream {ub}")
    say(b.get("done", False), f"stream-done.{key}", "data: [DONE] at the end")

# C1b: thinking on: the answer exact, reasoning present, no markers anywhere
try:
    a = chat(THINK_PROMPT, True, False, 2048)
    b = chat(THINK_PROMPT, True, True, 2048)
    new["think-0"] = {"prompt": THINK_PROMPT, "content": a["content"]}
    if bless:
        say(True, "golden.think-0", f"blessed {a['content']!r}")
    elif "think-0" in gold:
        say(a["content"] == gold["think-0"]["content"], "golden.think-0", f"got {a['content']!r} want {gold['think-0']['content']!r}")
    else:
        say(False, "golden.think-0", "no golden reply")
    say(b["content"] == a["content"] and b["reasoning"] == a["reasoning"], "stream-equal.think-0", f"{b['content']!r}")
    say(a["reasoning"].strip() != "", "reasoning-present.think-0", repr(a["reasoning"][:80]))
    say(all(clean(x) for x in (a["content"], a["reasoning"], b["content"], b["reasoning"])), "no-markers.think-0", repr(a["content"][:80]))
except Exception as e:
    say(False, "think-0", f"request failed: {e}")

if bless:
    json.dump(new, open(golden_path, "w"), indent=1, ensure_ascii=False)
    open(golden_path, "a").write("\n")

# C2: endpoints and the error format
try:
    st, h, d = req("GET", "/")
    say(st == 200 and len(d) > 0, "get-root", f"HTTP {st} {d[:60]!r}")
    st, h, d = req("GET", "/health")
    say(st == 200 and json.loads(d).get("status") == "ok", "health", f"HTTP {st} {d[:60]!r}")
    st, h, d = req("GET", "/v1/models")
    ms = json.loads(d).get("data") if st == 200 else None
    say(st == 200 and isinstance(ms, list) and len(ms) >= 1 and ms[0].get("id"), "models", f"HTTP {st} {d[:80]!r}")
    st, h, d = req("GET", "/metrics")
    say(st == 200 and b"ruby_requests_total" in d, "metrics", f"HTTP {st}, ruby_requests_total {'present' if b'ruby_requests_total' in d else 'missing'}")
    st, h, d = req("POST", "/v1/chat/completions", b"{not json")
    e = json.loads(d).get("error") if d.startswith(b"{") else None
    say(400 <= st < 500 and isinstance(e, dict) and e.get("message"), "error-bad-json", f"HTTP {st} {d[:80]!r}")
    st, h, d = req("POST", "/v1/chat/completions", {"messages": "nope"})
    e = json.loads(d).get("error") if d.startswith(b"{") else None
    say(400 <= st < 500 and isinstance(e, dict) and e.get("message"), "error-bad-request", f"HTTP {st} {d[:80]!r}")
    st, h, d = req("GET", "/no/such/path")
    say(st == 404, "not-found", f"HTTP {st}")
except Exception as e:
    say(False, "endpoints", f"request failed: {e}")

# C3: keep-alive: three requests on one connection
try:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    ok = True
    for _ in range(3):
        st, h, d = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
                                                         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, conn=c)
        ok = ok and st == 200
    c.close()
    say(ok, "keep-alive", "3 requests on one connection")
except Exception as e:
    say(False, "keep-alive", f"failed: {e}")

# C4: a client that hangs up mid-stream; the next request must still be served
try:
    s = socket.create_connection(("127.0.0.1", port), timeout=60)
    body = json.dumps({"messages": [{"role": "user", "content": "Write a long story about a lighthouse."}], "max_tokens": 1500, "stream": True,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    got = b""
    t0 = time.time()
    while b"data: {" not in got and time.time() - t0 < 120:
        got += s.recv(4096)
    s.close()
    t0 = time.time()
    a = chat(PROMPTS[0], False, False)
    say(b"data: {" in got and a["content"] != "", "disconnect", f"next request served in {time.time() - t0:.1f}s: {a['content']!r}")
except Exception as e:
    say(False, "disconnect", f"failed: {e}")

# A drafted reply says how it was drafted (timings.draft, docs/clients.md), and the parts add up to the older figure.
try:
    st, h, d = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 30, separated by commas."}],
                                                    "max_tokens": 96, "temperature": 0, "stream": False})
    t = json.loads(d)["timings"]
    if "draft_accepted_per_cycle" in t:
        w = t["draft"]
        by = [w[k] for k in ("mtp", "lookup", "dflash") if k in w]
        cyc, kept = sum(x["cycles"] for x in by), sum(x["accepted"] for x in by)
        ok = w["max_depth"] > 0 and w["gap"] >= 0 and w["vocab"] >= 0 and cyc > 0 and abs(kept / cyc - t["draft_accepted_per_cycle"]) < 1e-9
        say(ok and all(0 <= x["accepted"] <= x["drafted"] >= x["cycles"] for x in by), "timings-draft", json.dumps(w))
    else:
        say("draft" not in t, "timings-draft", "not drafted")
except Exception as e:
    say(False, "timings-draft", str(e))

# A later user turn removes the empty thinking block from the previous tool turn. The chat is kept up to the last cut of the
# prompt (every 1,024 tokens, G9_TOOL_CHECKPOINT=2); up to 2.2.4 nothing of it was.
if name in ("qwen35-4b", "qwen35-9b"):
    try:
        history = [{"role": "system", "content": "tool replay\n" + "Keep answers short.\n" * 220},
                   {"role": "user", "content": "Say OK."}]
        request = {"messages": history, "max_tokens": 4, "temperature": 0, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "tools": [{"type": "function", "function": {"name": "Bash", "parameters": {
                       "type": "object", "properties": {"command": {"type": "string"}}}}}]}
        def prefix_timings():
            status, _, raw = req("POST", "/v1/chat/completions", request)
            reply = json.loads(raw)
            if status != 200 or reply["usage"]["completion_tokens"] <= 0:
                raise RuntimeError(f"bad completion HTTP {status}")
            return reply["timings"]
        first = prefix_timings()
        history.extend([{"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_replay", "type": "function", "function": {
                "name": "Bash", "arguments": json.dumps({"command": "echo ruby"})}}]},
            {"role": "tool", "tool_call_id": "call_replay", "content": "ruby"},
            {"role": "user", "content": "What did the command print?"}])
        total = first["prompt_n"] + first["cache_n"]
        reused = prefix_timings()["cache_n"]
        say(1024 <= total // 1024 * 1024 <= reused <= total, "tool-prefix", f"{reused}/{total} tokens reused")
    except Exception as e:
        say(False, "tool-prefix", str(e))
