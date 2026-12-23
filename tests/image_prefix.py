"""Run on an isolated Qwen3.5 4B or 9B server with --mmproj and one slot.

Use a fresh server for each mode. The default and --sys-checkpoint runs
must independently meet the same reuse threshold. No tools are supplied.
"""
import argparse
import base64
import json
import struct
import urllib.request
import zlib


def image():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    header = struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0)
    data = (b"\0" + b"\xff\0\0" * 128) * 128
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b"")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def chat(port, messages):
    body = dict(messages=messages, max_tokens=4, temperature=0, stream=False,
                chat_template_kwargs={"enable_thinking": False})
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        reply = json.load(response)
    if not reply["choices"] or reply["usage"]["completion_tokens"] <= 0:
        raise ValueError("no completion")
    return reply["timings"]


def check(port, size):
    history = [{"role": "system", "content": "image replay\n" + "Keep answers short.\n" * size},
               {"role": "user", "content": "Say OK."}]
    first = chat(port, history)
    total = first["prompt_n"] + first["cache_n"]
    history.extend([{"role": "assistant", "content": "OK"},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Name the colour."}, image()]}])
    added = chat(port, history)["cache_n"]
    history[-1]["content"] = "The picture was removed. Say OK."
    removed = chat(port, history)["cache_n"]
    print(f"{size} base={total} added={added} removed={removed}", flush=True)
    return total >= 256 and min(added, removed) >= .95 * total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    outcomes = [check(args.port, size) for size in (96, 384, 768)]
    if not all(outcomes):
        raise SystemExit("FAIL image prefix reuse below threshold")
