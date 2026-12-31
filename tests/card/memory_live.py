#!/usr/bin/env python3
"""memory_live.py leave|memory|split --tree DIR [--dry-run]: what the check of the whole code found, on real cards. No speed.

leave   (one card)  a client that leaves an unstreamed reply: Inkling, Flint and Glimmer must stop writing within LIMIT s
memory  (one card)  what the memory check says before loading against the most the card really held: Qwen3.8-27B with an adapter, Qwen4 with
                    its KV cache in RAM at a short and a long context; an embedding request without room beside the chat model gets an
                    error and the server stays; a file whose two gate matrices have different types
split   (two cards) the same for Qwen3.8-27B split over both cards, alone and with the adapter
Through gpuq. Exit 0 PASS, 1 FAIL, 3 INCOMPLETE."""
import argparse, http.client, json, os, re, struct, subprocess, sys, threading, time
from pathlib import Path
import card

M = Path("/mnt/models")
Q27, Q27S = M / "qwen27b/models/ud/Qwen3.8-27B-UD-IQ4_XS.gguf", M / "qwen27b/models/ud/Qwen3.8-27B-UD-Q5_K_XL.gguf"
LORA = M / "adapters/qwen38-27b-super/Qwen3.8-27B-super-adapter-lora-F16.gguf"
Q4B = M / "dust9b/qwen35-4b/Qwen3.5-4B-IQ4_XS.gguf"
EMB = M / "rag/models/Qwen3-Embedding-0.6B-Q8_0.gguf"
LEAVE = {"inkling": M / "inkling/models/gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "flint": M / "flint/models/flint-UD-Q4_K_XL.gguf",
         "glimmer": M / "glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
LIMIT, OVER = 3.0, 0.35      # s; GB (1e9) more than the check said
FIT = re.compile(r"fit: weights .*?: ([0-9.]+) of ([0-9.]+) GB free \(most that fits: --ctx (\d+)\)")
TEXT = "\n".join("Rule %d: when the case number is %d, file the report under drawer %d." % (i, i, i * 7 % 91) for i in range(1, 5000))
ASK = "Write a Python function that returns the n-th prime number, then explain it in four sentences."


def used():
    return [int((d / "mem_info_vram_used").read_text()) / 1e9 for d in card.cards().values()]


class Peak:
    def __enter__(self):
        self.base = used(); self.top = list(self.base); self.end = False
        self.t = threading.Thread(target=self.watch, daemon=True); self.t.start()
        return self

    def watch(self):
        while not self.end:
            self.top = [max(a, b) for a, b in zip(self.top, used())]
            time.sleep(0.05)

    def __exit__(self, *_):
        self.end = True; self.t.join()
        self.got = [round(a - b, 2) for a, b in zip(self.top, self.base)]


class Test:
    def __init__(self, build, out):
        self.build, self.out, self.bad, self.notes = build, out, [], []

    def say(self, ok, name, detail=""):
        print("%s %s: %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)
        (self.notes if ok else self.bad).append("%s: %s" % (name, detail))

    def server(self, label, model, args, env=None, mounts=()):
        return card.Server(self.build, self.out, label, model, ["--alias", "card", *args], env or {}, load_timeout=900, observe=False, mounts=mounts)

    def clean(self, s, name):
        x = card.BAD_LOG.search(s.text())
        self.say(not x and s.p.poll() is None, name + " server", "log clean, still up" if not x else x[0])

    def attempt(self, name, f, *a):
        try:
            f(name, *a)
        except (card.Stall, RuntimeError, OSError, AssertionError) as e:
            self.say(False, name, str(e)[:400])

    def leave(self, name, model):
        with self.server(name, model, ["--ctx", 8192, "--slots", 1]) as s:
            short = s.chat("Say OK.", 8)
            c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=60)
            body = {"model": "card", "messages": [{"role": "user", "content": "Write a story of six thousand words about a harbour. Do not stop early."}],
                    "max_tokens": 6000, "temperature": 0, "stream": False}
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            time.sleep(4)
            c.close()
            t = time.monotonic()
            again = s.chat("Say OK.", 8)      # one slot: it waits until the reply for nobody has ended
            took = time.monotonic() - t
            self.say(took <= LIMIT, name + " leave", "the next chat was answered %.1f s after the client left (limit %.0f s)" % (took, LIMIT))
            self.say(card.said(short) == card.said(again), name + " next reply", "the same as before")
            self.clean(s, name)

    def fits(self, name, model, args, env, words, mounts=(), gap=2.0):
        """the peak of a load, a long prompt and a reply, against the line the server wrote before loading. gap: how far under it a peak may
        be before the measurement itself is doubted (28 Dec: up to 1.7 GB, 27B with --kv tq4 and two chats of which one worked)"""
        t = time.monotonic()
        while max(used()) > 1 and time.monotonic() - t < 60:      # the driver gives a server's memory back a while after its end
            time.sleep(0.1)
        self.notes.append("%s: waited %.1f s for the card's memory" % (name, time.monotonic() - t))
        with Peak() as p:
            with self.server(name, model, args, env, mounts) as s:
                r = s.chat(TEXT[:words] + "\n\n" + ASK, 64, timeout=900)
                log = s.text(); self.clean(s, name)
        m = FIT.search(log)
        self.say(bool(m), name + " line", m[0] if m else "no fit line")
        if m:
            top, need = max(p.got), float(m[1])
            self.say(need - gap <= top <= need + OVER, name + " memory", "said %.1f GB, the cards held %s GB at most, prompt of %d tokens" % (need, p.got, r["usage"]["prompt_tokens"]))
        return int(m[3]) if m else 0

    def embed(self, name):
        args = ["--embed", EMB, "--embed-ctx", 32768, "--slots", 1]
        env = {"G9_VRAM_LIMIT_GB": 8}
        most = 0
        with self.server(name + "-most", Q4B, [*args, "--ctx", 8192], env) as s:
            most = int(FIT.search(s.text())[3])
        with self.server(name, Q4B, [*args, "--ctx", most], env) as s:
            before = s.chat(ASK, 48)
            for n, chars in (("short", 200), ("ordinary", 5000), ("long", 80000), ("long 2", 60000), ("long 3", 45000), ("long 4", 30000), ("long 5", 15000), ("long 6", 8000)):
                try:
                    r = s.post("/v1/embeddings", {"model": "embed", "input": [TEXT[:chars]]}, 120)
                    d = "%d numbers" % len(r["data"][0]["embedding"])
                    self.say(True, "%s %s" % (name, n), d)
                except RuntimeError as e:      # an HTTP error: the server lives
                    self.say(n.startswith("long"), "%s %s" % (name, n), str(e)[:200])
            self.say(card.said(s.chat(ASK, 48)) == card.said(before), name + " chat after it", "the same reply (--ctx %d)" % most)
            free = (int(next(iter(card.cards().values())).joinpath("mem_info_vram_total").read_text()) - max(used()) * 1e9) / 1e9
            r = s.chat(TEXT[:int(most * 2.3)] + "\n\n" + ASK, 32, timeout=600)      # the chat model's own memory for a long prompt is still there
            self.say(True, name + " long chat after it", "%d tokens read, %.2f GB were free before" % (r["usage"]["prompt_tokens"], free))
            self.clean(s, name)

    def gates(self, name):
        """gate matrices in two types: alpha Q8_0 beside beta BF16 must answer as a file that holds the same numbers in fp32 for both"""
        said = {}
        for tag in ("mixed", "fp32"):
            p = self.out / (tag + ".gguf")
            try:
                regate(self.build.tree, Q4B, p, tag == "mixed")
                with self.server("%s-%s" % (name, tag), p, ["--ctx", 4096, "--slots", 1]) as s:
                    r = s.chat(ASK, 96, logprobs=True, top_logprobs=5)
                    said[tag] = card.said(r), r["choices"][0]["logprobs"]["content"]; self.clean(s, "%s %s" % (name, tag))
            finally:
                p.unlink(missing_ok=True)
        same = said["mixed"] == said["fp32"]
        self.say(same, name + " same reply and log probabilities", said["mixed"][0][:160] if same else "%s | %s" % (said["mixed"][0][:160], said["fp32"][0][:160]))


def regate(tree, src, dst, mixed):
    """src with its gate matrices stored again: alpha as it is and beta BF16, or the same numbers as fp32"""
    sys.path.insert(0, str(tree / "scripts"))
    from ruby_kit import gguf
    f = gguf.File(str(src)); ts = f.tensors
    raw = open(src, "rb"); head = raw.read(1 << 26)
    first = struct.pack("<Q", len(ts[0].name)) + ts[0].name.encode()
    at = head.index(first); info, plan, off = b"", [], 0
    base = (f.size - max(t.offset + t.nbytes for t in ts)) // 32 * 32      # offsets count from there
    for t in ts:
        gate = re.fullmatch(r"blk\.\d+\.ssm_(alpha|beta)\.weight", t.name); typ, data = t.type, None
        if gate:
            assert t.type == 8, "%s is not Q8_0" % t.name
            raw.seek(base + t.offset); b = raw.read(t.nbytes); v = []
            for i in range(0, len(b), 34):
                d = struct.unpack_from("<e", b, i)[0]; v += [d * x for x in struct.unpack_from("<32b", b, i + 2)]
            if gate[1] == "beta":      # cut to bf16 in both files
                v = [struct.unpack("<f", b"\0\0" + struct.pack("<f", x)[2:])[0] for x in v]
            if not mixed: typ, data = 0, struct.pack("<%df" % len(v), *v)
            elif gate[1] == "beta": typ, data = 30, b"".join(struct.pack("<f", x)[2:] for x in v)
        n = len(data) if data is not None else t.nbytes
        info += struct.pack("<Q", len(t.name)) + t.name.encode() + struct.pack("<I%dQIQ" % t.n_dims, t.n_dims, *t.ne[:t.n_dims], typ, off)
        plan.append((t, data, off)); off += (n + 31) // 32 * 32
    h = head[:at] + info; h += b"\0" * (-len(h) % 32)
    with open(dst, "wb") as o:
        o.write(h)
        for t, data, off in plan:
            o.seek(len(h) + off)
            if data is None:
                raw.seek(base + t.offset); left = t.nbytes
                while left: b = raw.read(min(left, 1 << 24)); o.write(b); left -= len(b)
            else: o.write(data)
        o.write(b"\0" * (-o.tell() % 32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("leave", "memory", "split"))
    ap.add_argument("--only")
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-server"])
    need = {"leave": list(LEAVE.values()), "memory": [Q27, LORA, Q4B, EMB, card.MODEL["q4"]], "split": [Q27S, LORA]}[a.part]
    if not a.fake and (gone := [str(p) for p in need if not p.is_file()]):
        sys.exit("missing: " + ", ".join(gone))
    print(a.part, build.identity())
    if a.dry_run:
        return 0
    if a.part != "split":
        card.one_card(a)
    elif not os.environ.get("GPUQ_JOB") or len(card.cards()) != 2:
        sys.exit("run it through gpuq --gpus 0,1")
    t = Test(build, card.new_out("memory-" + a.part))
    want = lambda n: not a.only or n in a.only.split(",")
    if a.part == "leave":
        for n, p in LEAVE.items():
            if want(n): t.attempt(n, t.leave, p)
    elif a.part == "memory":
        ad = ["--adapter", LORA]
        if want("27b"): t.attempt("27b", t.fits, Q27, ["--ctx", 32768], {}, 60000)
        if want("27b-adapter"): t.attempt("27b-adapter", t.fits, Q27, ["--ctx", 32768, *ad], {}, 60000, [LORA.parent])
        for kv in ("q8_0", "tq4"):
            if want("27b-" + kv): t.attempt("27b-" + kv, t.fits, Q27, ["--ctx", 65536, "--slots", 2, "--kv", kv], {}, 60000)
            if want("qwen4-" + kv): t.attempt("qwen4-" + kv, t.fits, card.MODEL["q4"], ["--ctx", 65536, "--slots", 2, "--kv", kv], {}, 60000)
        if want("host-short"): t.attempt("host-short", t.fits, card.MODEL["q4"], ["--ctx", 2048], {"G9_KV_HOST": 1}, 4000)
        if want("host-long"): t.attempt("host-long", t.fits, card.MODEL["q4"], ["--ctx", 131072], {"G9_KV_HOST": 1}, 250000)
        if want("embed"): t.attempt("embed", t.embed)
        if want("gates"): t.attempt("gates", t.gates)
    else:
        env = {"G9_TSPLIT": "0,1"}
        if want("split"): t.attempt("split", t.fits, Q27S, ["--ctx", 131072], env, 200000)
        if want("split-adapter"): t.attempt("split-adapter", t.fits, Q27S, ["--ctx", 32768, "--adapter", LORA], env, 60000, [LORA.parent])
    return card.finish(t.out, t.bad, [], t.notes, {"build": build.identity()})


if __name__ == "__main__":
    sys.exit(main())
