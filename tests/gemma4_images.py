#!/usr/bin/env python3
"""Pictures on a g9-server that runs Gemma 4 26B-A4B with --mmproj (the model's mmproj-F16.gguf).

  tests/gemma4_images.py PORT

The pictures are made here (plain colours, no files or libraries needed). One "PASS|FAIL NAME DETAIL" line a check:
a picture is read, two pictures in one message, a chat that goes on gives the reply of the same chat read again
from the start, and a text chat still works beside them."""
import base64, json, struct, sys, urllib.request, zlib

URL = "http://127.0.0.1:%s/v1/chat/completions" % sys.argv[1]
fails = 0


def png(w, h, bg, rects):
    rows = []
    for y in range(h):
        row = bytearray(bg * w)
        for x0, y0, x1, y1, c in rects:
            if y0 <= y < y1:
                row[3 * x0:3 * x1] = bytes(c) * (x1 - x0)
        rows.append(b"\0" + bytes(row))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def image(data):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def text(t):
    return {"type": "text", "text": t}


def chat(messages, n=40):
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    return d["choices"][0]["message"]["content"] or "", d.get("timings", {})


def res(ok, name, detail):
    global fails
    fails += not ok
    print("%s images.%s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:160]), flush=True)


WHITE, RED, BLUE, GREEN = (255, 255, 255), (220, 30, 30), (30, 60, 210), (30, 160, 60)
one = png(448, 448, WHITE, [(100, 100, 348, 348, BLUE)])
two = png(448, 448, WHITE, [(40, 140, 200, 300, RED), (250, 140, 410, 300, GREEN)])

a, t = chat([{"role": "user", "content": [image(one), text("What colour is the square? One word.")]}])
res("blue" in a.lower(), "one-picture", (a, t.get("prompt_n")))
q = [{"role": "user", "content": [image(one), image(two), text("Name the colours of the squares in the second picture, left then right.")]}]
a, t = chat(q)
res("red" in a.lower() and "green" in a.lower() and a.lower().find("red") < a.lower().find("green"), "two-pictures", (a, t.get("prompt_n")))
q += [{"role": "assistant", "content": a}, {"role": "user", "content": "And the colour of the square in the first picture?"}]
on, t1 = chat(q)
b, _ = chat([{"role": "user", "content": "Say hello."}], 8)
fresh, t2 = chat(q)
res("blue" in on.lower() and on == fresh and t1.get("cache_n", 0) > 0, "chat-goes-on", (on, fresh, t1.get("cache_n"), t2.get("cache_n")))
res(len(b) > 0, "text-beside", b)
print("images: " + ("%d FAILED" % fails if fails else "all passed"))
sys.exit(1 if fails else 0)
