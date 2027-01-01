#!/usr/bin/env python3
"""Checks for the models with a single chat (Nemotron-Labs-Cascade-3, NemoChonk) through a running, idle g9-server.

  python3 tests/solo_server.py PORT [--expect-drafts] [--ctx N] [--prefill-only]

One "PASS|FAIL solo.NAME DETAIL" line a check. The server needs a context of 16384 or more."""
import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int)
ap.add_argument("--ctx", type=int, default=32768, help="the server's context")
ap.add_argument("--expect-drafts", action="store_true", help="the MTP head is loaded: replies must have used it")
ap.add_argument("--prefill-only", action="store_true", help="only that a long prompt is read in batches (for a server at its longest context)")
a = ap.parse_args()
BASE = "http://127.0.0.1:%d" % a.port
DOC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "longprompt.txt")).read()
TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
fails = 0


def res(ok, name, got=""):
    global fails
    fails += not ok
    print("PASS" if ok else "FAIL", "solo." + name, str(got).replace("\n", " ")[:300], flush=True)


def post(path, body, timeout=300):
    h = {"Content-Type": "application/json"}
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), h), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode("utf-8", "replace"), "status": e.code}


def user(s):
    return {"role": "user", "content": s}


def chat(ms, n=300, **k):
    return post("/v1/chat/completions", dict({"messages": ms, "max_tokens": n, "temperature": 0}, **k))


def msg(r):
    return r["choices"][0]["message"] if "choices" in r else {"content": "ERROR " + str(r)[:250]}


def said(r):
    m = msg(r)
    return m.get("reasoning_content") or "", m.get("content") or "", json.dumps([c["function"] for c in m.get("tool_calls") or []])


def cached(r):
    return (r.get("timings") or {}).get("cache_n", 0)


def prefill():
    # a card with little room left must still read prompts in batches: NemoChonk with MTP at its longest context read a token
    # at a time up to 2.2.4 (38 tok/s)
    r = chat([user(DOC[9000:21000] + "\n\nWhat is this about?")], 1)
    t = r.get("timings") or {}
    n, ms = t.get("prompt_n", 0), t.get("prompt_ms", 0)
    res(n > 1000 and ms and n / ms * 1000 > 100, "prompt-in-batches", "%d tokens in %.1f s" % (n, ms / 1000))


def main():
    prefill()
    if a.prefill_only:
        return
    r = chat([user("What is the capital of Norway? Answer in one word.")], 600)
    res("oslo" in (msg(r).get("content") or "").lower(), "answers", said(r))
    q = [user("What's the weather in Bergen right now?")]
    r = chat(q, 600, tools=TOOL)
    tc = msg(r).get("tool_calls") or []
    res(bool(tc) and tc[0]["function"]["name"] == "get_weather" and "bergen" in tc[0]["function"]["arguments"].lower(), "calls-a-tool", said(r))
    if tc:
        r = chat(q + [dict(msg(r), role="assistant"), {"role": "tool", "tool_call_id": tc[0]["id"], "content": '{"temp_c": 7, "sky": "rain"}'}], 600, tools=TOOL)
        res("7" in (msg(r).get("content") or ""), "uses-the-tool-answer", (cached(r), said(r)))
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}
    r = chat([user("Give me a person as JSON.")], 900, response_format={"type": "json_schema", "json_schema": {"name": "p", "strict": True, "schema": schema}})
    try:
        j = json.loads(msg(r)["content"])
        res(set(j) == {"name", "age"} and type(j["age"]) is int, "json-schema", j)
    except ValueError as e:
        res(False, "json-schema", (e, said(r)))

    # a second turn goes on from the kept state; after another chat took its place, the same turn is read again from the start.
    # Batches cut in other places round differently, so the wording may differ: both must answer from the text.
    first = [{"role": "system", "content": "You answer questions about the text. The password is heron-52.\n" + DOC[:24000]}, user("In one sentence, what is the text about?")]
    second = first + [{"role": "assistant", "content": "It is a long sample text used for testing."}, user("What is the password? Reply with the password only.")]
    plain = dict(chat_template_kwargs={"enable_thinking": False})   # with thinking on, Cascade-3 ends such a turn at once, in llama.cpp too
    chat(first, 40, **plain)
    kept = chat(second, 400, **plain)
    chat([user("Say hello.")], 20)
    fresh = chat(second, 400, **plain)
    n = (kept.get("usage") or {}).get("prompt_tokens", 0)
    res(cached(kept) > n * .8, "second-turn-reuse", "%d of %d tokens reused" % (cached(kept), n))
    res(all("heron-52" in said(x)[1] for x in (kept, fresh)), "kept-and-fresh-answer", (cached(kept), said(kept), cached(fresh), said(fresh)))

    s = {"temperature": .8, "seed": 7}
    x, y = (chat([user("Count from 1 to 5.")], 200, **s) for _ in range(2))
    res(said(x) == said(y) and any(said(x)[:2]), "seed", said(x))
    if a.expect_drafts:
        d = ((x.get("timings") or {}).get("draft") or {})
        res(bool(d), "drafts-when-sampling", x.get("timings"))

    # the client leaves while its prompt is read
    body = json.dumps({"messages": [user("z " + DOC[24000:0:-1])], "max_tokens": 50, "stream": True}).encode()
    c = socket.create_connection(("127.0.0.1", a.port))
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    time.sleep(1)
    c.close()
    r = chat([user("Say hello.")])
    res("choices" in r, "client-left", said(r))
    r = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}])
    res(r.get("status") == 400, "picture-refused", r)
    r = post("/v1/completions", {"prompt": "a " * (a.ctx + 100), "max_tokens": 5})
    res(r.get("status") == 400, "over-the-context", r)
    out = [None] * 3

    def one(i):
        out[i] = chat([user("Name %d fruits." % (i + 2))])
    th = [threading.Thread(target=one, args=(i,)) for i in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    res(all("choices" in x for x in out), "three-at-once", [said(x)[1][:40] for x in out])


try:
    main()
except Exception as e:
    res(False, "run", "%s: %s" % (type(e).__name__, e))
print("solo: %s" % ("%d FAILED" % fails if fails else "all passed"))
sys.exit(bool(fails))
