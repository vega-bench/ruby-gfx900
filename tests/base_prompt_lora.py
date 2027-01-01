#!/usr/bin/env python3
"""Base prompts (--base-cache) on the disk and LoRA adapters: a state read with other weights is never used.

  tests/base_prompt_lora.py SERVER_BINARY QWEN_MODEL.gguf [server options ...]        (standard library only; four starts of the server)

Makes a small random adapter (a PEFT directory) for the model. Each start asks the same system prompt:
  no adapter: read, kept        the same again (counter-check): from the disk
  with the adapter: read        the adapter's weights changed in place, same sizes: read again
"""
import array, json, pathlib, random, shutil, struct, subprocess, sys, tempfile, time, urllib.request

PORT, NAME = 18096, "blk.0.ffn_down.weight"
SYSTEM = "You answer in one word. " + " ".join(f"rule{i}: keep the note {i * 7} short." for i in range(200))
fails = 0


def shape(path, name):   # of a tensor, from the GGUF's header
    with open(path, "rb") as f:
        rd = lambda t: struct.unpack("<" + t, f.read(struct.calcsize("<" + t)))[0]
        text = lambda: f.read(rd("Q")).decode()
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                text()
            elif t == 9:
                e, n = rd("I"), rd("Q")
                if e in size:
                    f.seek(size[e] * n, 1)
                else:
                    for _ in range(n):
                        skip(e)
            else:
                f.seek(size[t], 1)
        assert f.read(4) == b"GGUF"
        rd("I")
        tensors, kvs = rd("Q"), rd("Q")
        for _ in range(kvs):
            text()
            skip(rd("I"))
        for _ in range(tensors):
            n = text()
            dims = [rd("Q") for _ in range(rd("I"))]
            rd("I"), rd("Q")
            if n == name:
                return dims
    raise SystemExit(f"no {name} in the model")


def adapter(d, k, n, seed):
    d.mkdir(exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1, "bias": "none", "rank_pattern": {}, "alpha_pattern": {}}))
    g = random.Random(seed)
    a, b = (array.array("f", (g.gauss(0, 0.01) for _ in range(x))) for x in (k, n))
    m = "base_model.model.model.layers.0.mlp.down_proj.lora_"
    head = json.dumps({m + "A.weight": {"dtype": "F32", "shape": [1, k], "data_offsets": [0, 4 * k]},
                       m + "B.weight": {"dtype": "F32", "shape": [n, 1], "data_offsets": [4 * k, 4 * (k + n)]}}).encode()
    with open(d / "adapter_model.safetensors", "wb") as f:   # the same file, written over
        f.write(struct.pack("<Q", len(head)) + head + a.tobytes() + b.tobytes())


def start(what, args, log, want_read):
    global fails
    p = subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                break
            except OSError:
                if p.poll() is not None:
                    raise SystemExit("the server did not start:\n" + "\n".join(open(log).read().splitlines()[-8:]))
                time.sleep(0.3)
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name a colour."}], "max_tokens": 4, "temperature": 0}
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = json.loads(urllib.request.urlopen(r, timeout=300).read())["timings"]
    finally:
        p.terminate()
        p.wait(60)
    ok = (t["cache_n"] < 100) if want_read else (t["prompt_n"] < 100)
    fails += not ok
    print("PASS" if ok else "FAIL", f"{what}: {t['prompt_n']} tokens read, {t['cache_n']} reused", flush=True)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="g9-lora-"))
    try:
        k, n = shape(sys.argv[2], NAME)
        base = sys.argv[1:] + ["--port", str(PORT), "--base-cache", "2048", "--base-dir", str(tmp / "base")]
        lora = base + ["--lora", str(tmp / "a")]
        start("no adapter", base, tmp / "1.log", True)
        start("counter-check: the same again", base, tmp / "2.log", False)
        adapter(tmp / "a", k, n, 1)
        start("with an adapter", lora, tmp / "3.log", True)
        time.sleep(1)
        adapter(tmp / "a", k, n, 2)
        start("the adapter's weights changed", lora, tmp / "4.log", True)
    finally:
        shutil.rmtree(tmp)
    print(f"LORA-FAILS={fails}")
    sys.exit(fails != 0)


main()
