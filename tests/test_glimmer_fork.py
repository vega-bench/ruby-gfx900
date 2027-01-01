#!/usr/bin/env python3
"""Chats that share a start: the server reads it twice, then new chats go on from a checkpoint where they part.

Against a running g9-server with Muse Glimmer, one slot, --ctx 32768 or more, nothing else using it:
    python3 tests/test_glimmer_fork.py http://127.0.0.1:8080 <text file of 100 KB or more> [API key file]
Four chats with one system prompt; each then moves the sliding window past it. Exit 0 when
  - chats 3 and 4 read less than 1,500 tokens, although chat 2 saved more checkpoints than the host budget holds, and
  - every chat's first reply is the one the same prompt gets when all of it is read afresh.
The second replies go on from the first ones' own rows, which can word them differently with any version; their number is printed
only. The last line's digest covers all replies: it must be the same with G9_GL_CKPT_FORK=0 and 1.
Counter-check: with G9_GL_CKPT_FORK=0 in the server's environment it must exit 1.
"""
import hashlib
import json
import sys
import urllib.request

if len(sys.argv) < 3:
    sys.exit(__doc__)
url = sys.argv[1].rstrip("/") + "/v1/chat/completions"
text = open(sys.argv[2], encoding="utf-8").read()
key = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else ""
if len(text) < 80000:
    sys.exit("the text is too short")
system = {"role": "system", "content": "You are a careful assistant. Reference text:\n" + text[-18000:]}
asks = ["What is this text about? One sentence.", "Name one person or place from the text.", "Give the text a title of at most six words.",
        "What happens first in the text?"]
fail = 0


def user(t):
    return {"role": "user", "content": t}


def send(msgs, n=48):
    body = {"model": "m", "temperature": 0, "max_tokens": n, "messages": msgs, "reasoning_effort": "low"}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=300) as f:
        a = json.load(f)
    return a["choices"][0]["message"], a["timings"]


def check(ok, what):
    global fail
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    fail += not ok


seen = []
for i, q in enumerate(asks):
    one = [system, user(q)]
    a, t = send(one)
    two = one + [a, user("Say that again in other words.")]
    b, _ = send(two)
    seen += [(i + 1, 1, one, a), (i + 1, 2, two, b)]
    print(f"chat {i + 1}: read {t['prompt_n']} of {t['prompt_n'] + t['cache_n']} tokens in {t['prompt_ms'] / 1e3:.2f} s", flush=True)
    if i == 1:
        check(t["cache_n"] < 1000, "chat 2 reads the shared start again (the case under test)")
    if i > 1:
        check(t["prompt_n"] < 1500, f"chat {i + 1} goes on from the checkpoint")
    msgs = two + [b]
    for j in range(32 if i == 1 else 4):   # past the window; in chat 2 also past the host budget
        msgs += [user(f"Item {j}:\n" + text[j * 2400:(j + 1) * 2400]), {"role": "assistant", "content": f"Noted, item {j}."}]
        send(msgs[:-1], 1)
same = 0
for chat, turn, msgs, was in seen:
    send([user("Reset.")], 1)   # shares nothing: the slot and its checkpoints are cleared
    now, t = send(msgs)
    check(t["cache_n"] < 100, f"chat {chat}, reply {turn}: read afresh")
    if turn == 1:
        check(now == was, f"chat {chat}, reply 1: the same as from a fresh read")
    else:
        same += now == was
print(f"second replies as from a fresh read: {same} of {len(asks)}")
print("FAILED" if fail else "all passed", "| replies", hashlib.sha256(json.dumps([x[3] for x in seen]).encode()).hexdigest()[:12])
sys.exit(1 if fail else 0)
