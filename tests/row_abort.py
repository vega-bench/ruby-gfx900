"""Issue #57. Disconnect mid-prefill, verify slot release and a new reply.

  tests/row_abort.py PORT [--warm] [--vision] [--forward-n] [--rounds N] [--paras N]

--rounds N: N disconnects in a row on one server, each later in the read than the one before (the slots keep what was read), and
after each the greedy follow-up must equal the reply of the untouched server. --paras N: the long prompt's length (default 9000,
162028 tokens; 16 to 18 tokens each and 45000 / 9000 more a paragraph)."""
import base64
import http.client
import struct
import zlib
import json
import sys
import time


def option(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def check(port):
    rounds, paras = option("--rounds", 1), option("--paras", 9000)

    def call(path, payload=None, timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request("POST" if payload else "GET", path,
                         json.dumps(payload) if payload else None, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError((response.status, data[:300]))
            return json.loads(data)
        finally:
            conn.close()

    def prompt(text, stream):
        return dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=text)],
                    max_tokens=4, temperature=0.2, stream=stream)

    route = "/v1/chat/completions"
    if "--warm" in sys.argv:
        for task in ("Say hello", "Count to five", "Name three colours"):
            call(route, prompt(task, False), timeout=60)
        # Populate two more slots with distinct rendered prefixes before the image.
        system = prompt("Say hello.", False)
        system["messages"].insert(0, {"role": "system", "content": "Be concise."})
        call(route, system, timeout=60)
        tool = prompt("Call the time function.", False)
        tool["tools"] = [dict(type="function", function=dict(name="time",
                           parameters={"type": "object", "properties": {}}))]
        call(route, tool, timeout=60)
        if "--vision" in sys.argv:
            def chunk(kind, data):
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            header = struct.pack(">IIBBBBB", 800, 608, 8, 2, 0, 0, 0)
            pixels = (bytes([0]) + bytes([255, 0, 0]) * 800) * 608
            png = bytes.fromhex("89504e470d0a1a0a") + chunk(b"IHDR", header)
            png += chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            call(route, prompt([{"type": "text", "text": "Describe this image."},
                                {"type": "image_url", "image_url": {"url": url}}], False), timeout=120)
    check_kept_prefix = "--forward-n" in sys.argv
    prefix = "Reply with only OK.\n\n"
    para = "long text used to occupy context and test GPU release after client abort"
    probe = dict(prompt("Name three primes, then say OK.", False), temperature=0, max_tokens=24)
    reference = call(route, probe, timeout=60)["choices"][0]["message"] if rounds > 1 else None
    for number in range(rounds):
        # A different first word on odd rounds: a cold read beside the kept prefix of the even ones.
        lead = prefix if number % 2 == 0 else f"Round {number}.\n\n"
        long_text = para * 800 if check_kept_prefix and "--paras" not in sys.argv else para * paras + " a" * (5 * paras)
        disconnect(port, call, route, prompt(lead + long_text, True), 100 + 1500 * number)
        if check_kept_prefix:
            # Run with G9_PREFILL_N=1 and the default G9_READ_KEEP=1. A shorter
            # retry shares the cancelled prefix without reading the original tail.
            result = call(route, prompt(lead + para * 32, False), timeout=50)
            reused = result["timings"]["cache_n"]
            if reused <= 100 or result["usage"]["completion_tokens"] <= 0:
                raise RuntimeError(f"Cancelled prefix was not resumed: {reused} cached tokens")
            print("PASS retry reused", reused, "tokens", flush=True)
        result = call(route, prompt("Say OK.", False), timeout=50)
        if not result.get("choices") or result["usage"]["completion_tokens"] <= 0:
            raise RuntimeError("No follow-up generation")
        if reference and call(route, probe, timeout=60)["choices"][0]["message"] != reference:
            raise RuntimeError("The follow-up differs from the reply before the disconnect")
        print("PASS follow-up generated tokens", flush=True)


def disconnect(port, call, route, payload, mark):
    """Send payload, close the socket once more than mark prompt tokens are read, wait for the slot."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", route, json.dumps(payload), {"Content-Type": "application/json"})
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            active = [s for s in call("/slots") if s["is_processing"]
                      and mark < s["n_prompt_tokens_processed"] < s["n_prompt_tokens"]]
            if active:
                print("Disconnecting slot", active[0]["id"], "at", active[0]["n_prompt_tokens_processed"], "tokens", flush=True)
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("No active long prefill observed")
    finally:
        conn.close()
    start = time.monotonic()
    while any(s["is_processing"] for s in call("/slots")):
        if time.monotonic() - start > 20:
            raise RuntimeError("Slot still busy after 20 seconds")
        time.sleep(0.1)
    print("Idle after", round(time.monotonic() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    check(int(sys.argv[1]))
