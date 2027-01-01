#!/usr/bin/env python3
"""Qwen3.8-27B tensor-split concurrency check against a running g9-server (two cards, G9_TSPLIT=0,1, MTP on).

Usage: python3 tests/qwen38_ts_conc.py BASE MODEL [--api-key KEY]
       (or RUBY_API_KEY in the environment; BASE e.g. http://127.0.0.1:8080)

Checks three properties of the slot scheduler under a tensor split:
  1. Text: two identical greedy requests sent at once return the same text as one request alone.
  2. Overlap: with two 60-token chats at once, the second chat's first token arrives before the first
     chat finishes (no full serialization).
  3. Long prompt: while one chat streams, a ~1.7K-token prompt is read on the other slot; the streaming
     chat keeps receiving tokens during the read (the read yields between chunks).

Exit status 0 when all checks pass, 1 otherwise. Prints one PASS / FAIL line per check.
"""
import json, os, sys, threading, time, urllib.request

def arg_value(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None

args = sys.argv[1:]
api_key = arg_value(args, "--api-key") or os.environ.get("RUBY_API_KEY", "")
args = [a for i, a in enumerate(args)
        if a != "--api-key" and (i == 0 or args[i - 1] != "--api-key")]
if len(args) != 2:
    print(__doc__.splitlines()[2], file=sys.stderr)
    sys.exit(2)
BASE = args[0].rstrip("/")
MODEL = args[1]
HDR = {"Content-Type": "application/json"}
if api_key:
    HDR["Authorization"] = "Bearer " + api_key

P = "Explain in three short sentences why the sky is blue and why sunsets are red. " * 3

def chat(prompt, max_tokens, barrier=None, out=None, tag=""):
    if barrier:
        barrier.wait()
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        j = json.load(resp)
    dt = time.monotonic() - t0
    msg = j["choices"][0]["message"]
    text = msg.get("content") or msg.get("reasoning_content") or ""
    if out is not None:
        out[tag] = (text, dt, t0, time.monotonic())
    return text, dt

fails = 0
def check(name, ok, detail):
    global fails
    print("%-6s %s: %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        fails += 1

# 1. greedy text: solo vs two identical concurrent requests
solo, solo_dt = chat(P, 48)
out = {}
bar = threading.Barrier(2)
threads = [threading.Thread(target=chat, args=(P, 48, bar, out, "c%d" % i)) for i in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
same = all(out["c%d" % i][0] == solo for i in range(2))
check("conc.text", same, "solo %.2fs conc %.2f/%.2fs identical=%s" % (
    solo_dt, out["c0"][1], out["c1"][1], same))
if not same:
    print("  solo:", repr(solo))
    for i in range(2):
        print("  c%d:  " % i, repr(out["c%d" % i][0]))

# 2. overlap: two streaming chats, 60 tokens max each
res = {"chunks": [[], []]}
def stream(idx, barrier):
    body = {"model": MODEL, "messages": [{"role": "user", "content": P + " [%d]" % idx}],
            "max_tokens": 60, "temperature": 0, "stream": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    barrier.wait()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            ch = (j.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                res["chunks"][idx].append(time.monotonic())
bar = threading.Barrier(2)
threads = [threading.Thread(target=stream, args=(i, bar)) for i in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
a, b = res["chunks"]
if a and b:
    t0 = min(a[0], b[0])
    a_first, a_last = a[0] - t0, a[-1] - t0
    b_first, b_last = b[0] - t0, b[-1] - t0
    overlap = b_first < a_last and a_first < b_last
    check("conc.overlap", overlap, "chunks=%d/%d first=%.2f/%.2fs finish=%.2f/%.2fs" % (
        len(a), len(b), a_first, b_first, a_last, b_last))
else:
    check("conc.overlap", False, "no output (chunks %d/%d)" % (len(a), len(b)))

# 3. long prompt read while one chat streams
LP = ("The history of the Roman Empire, from the founding of the city to the fall of Constantinople, is long. "
      "Write a short paragraph about it, then list three facts. ") * 48
a_chunks = []
def stream_a():
    body = {"model": MODEL, "messages": [{"role": "user", "content": P}],
            "max_tokens": 160, "temperature": 0, "stream": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            ch = (j.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                a_chunks.append(time.monotonic() - t0)
t_a = threading.Thread(target=stream_a)
t_a.start()
time.sleep(0.6)
_, b_dt = chat(LP, 4)
t_a.join()
times = a_chunks
gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
during = sum(1 for t in times if t >= 0.6)
check("conc.long_read", len(times) >= 2 and during > 0 and (max(gaps) if gaps else 0) < b_dt,
      "long prompt read %.2fs; streaming chunks during=%d/%d max_gap=%.2fs" % (
          b_dt, during, len(times), max(gaps) if gaps else 0))

sys.exit(0 if fails == 0 else 1)
