"""A stand-in for the engine's programs, for selftest.py: fake.py PROGRAM ARGS... It answers with fixed text, prints the lines the
tests read and writes the kernel counts the real switches would give. FAKE=NAME[:ARM text] makes one mistake (see selftest.py)."""
import hashlib, http.server, json, os, select, struct, sys, threading, time

prog, args, E = sys.argv[1], sys.argv[2:], os.environ
on = lambda k, v="1": E.get(k) == v
WRONG = E.get("FAKE", "")
fast = E.get("G9_FAST", "1") == "1" and not {"G9_MOE_FUSE", "G9_MOE_MMQ", "G9_MOE_LOOP"} & set(E)     # on by default, as in src/core/fast.h
new = any(on(k) for k in ("G9_R27_HC", "G9_R25_ASM", "G9_Q6_EXACT", "G9_PEN_DRAFT", "G9_TSPLIT_CANCEL", "G9_LOOKUP_TRAIL")) or "G9_LAUNCH_ARGS" in E or (fast and on("CARD_FAST_NEW"))   # the arm under test
bad = lambda what: WRONG == what and new
arg = lambda k, d=None: args[args.index(k) + 1] if k in args else d
q5 = "Q5_K" in args[0]


def kernels(widths):
    r = {}
    def add(name, ws=widths, y=32):
        r["void g9::(anonymous namespace)::%s(int)" % name] = (10 * len(ws), [(w, y, 1) for w in ws][:8])
    small = [w for w in widths if w <= 6]
    if on("G9_R27_HC") and not bad("inactive"):
        for w in (1, 2, 3):
            add("k_q4_r27_hc<%d, true>" % w, [52]); add("k_q4_r27_hc<%d, false>" % w, [32])
    add("k_q4_hcf<3>"); add("k_hc_norm_b")
    xl = "_K_XL" in args[0] and "Q3" not in args[0] or "Q4_K_M" in args[0]
    if xl and (fast or on("G9_R11_PACK")):
        if E.get("G9_R11_PACK") != "0":
            add("k_q4_r11_gu<true>")
            add("k_q4_r25_down" if on("G9_R25_ASM") and not bad("inactive") else "k_q4_r11_down<(ggml_type)14, true, false>",
                [w for w in small if not (bad("width") and w == 1)])
        else:
            add("k_q4_r9_gu<3>"); add("k_q4_down_tile<3>")
    else:
        add("k_q4_gu<3>"); add("k_q4_down<3>")
    if (fast or on("G9_R8_FUSE")) and not (WRONG == "inactive" and "XL-" not in args[0]):
        add("k_q4_r8_prep<1>"); add("k_q4_r20_combine<4>")
    if q5 and on("G9_Q6_EXACT") and not bad("inactive"):
        for k in ("k_q6x_router", "k_q6x_gu<true>", "k_q6x_down<true>"):
            add(k)
    elif q5:
        add("k_mv_q8_ids2<(ggml_type)14, 8>")
    if bad("stray"):
        add("k_q4_r6_hc<3>")
    if p := E.get("CARD_OBSERVE"):
        with open(p, "wb") as f:
            for n, (c, g) in r.items():
                f.write(struct.pack("<184sQII24I", n.encode(), c, len(g), 0, *(x for t in (g + [(0, 0, 0)] * 8)[:8] for x in t)))


def answer(text, n):
    if bad("text"):
        text += "!"
    h = hashlib.sha256(text.encode()).hexdigest()
    return " ".join("w" + h[i % 60:i % 60 + 3] for i in range(n))


if "G9_LAUNCH_ARGS" in E:
    print("launch_args: %d launches, %d with arguments in card memory; 9 blocks, 3 KB kept; 0 were in card memory already, 0 unknown" %
          (300000, 1000 if bad("unused") else 290000), file=sys.stderr, flush=True)
if (fast and WRONG != "silent") or WRONG == "forced":
    print("g9: faster Qwen4 kernels on (G9_FAST=0 turns them off): G9_R3_MOE", file=sys.stderr, flush=True)
if bad("hang"):
    time.sleep(3600)
if bad("crash"):
    sys.exit("terminate called after throwing")

if prog == "g9-gen":
    kernels(range(1, 9))
    if "--check-n" in args:
        print("decode logits: 60 rows, hash %016x\ncheck-n: %d of 60 columns differ from decode() (max |diff| 0) -> %s" % (77 + bad("logits"), bad("check-n"), "FAIL" if bad("check-n") else "PASS"))
    else:
        d, n = int(arg("--mtp", 0)), int(arg("-n", 100))
        print(answer(arg("-p"), n))
        print("prefill 9 tokens 0.01 s (900.0 tok/s)   decode %d tokens 1.00 s (%d tok/s)" % (n, n), file=sys.stderr)
        if d:
            c = n // (d + 1); rest = n - c * (d + 1)
            hist = [0] * 8; hist[d] = c
            if rest:
                hist[rest - 1] = 1; c += 1
            acc = sum(i * x for i, x in enumerate(hist))
            if WRONG == "counts":
                hist[0] += 5
            print("mtp depth %d: %d cycles, %.2f drafts accepted a cycle (9.9 %%), 2.00 tokens a cycle; accepted-count histogram: %s" % (d, c, acc / c, " ".join(map(str, hist))), file=sys.stderr)
elif prog == "g9-kld":
    worse = bad("logits") and WRONG == "logits" and E.get("FAKE_WORSE")
    print("Mean KLD: %s\nSame top p: %s\nRESULT positions %d\nKLD GATE PASS" % ("0.009" if worse else "0.004", "96.1", int(arg("--chunks")) * 255))
else:
    busy, lock, read, left = [0], threading.Lock(), [0], [0]

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_): pass
        def send(self, x):
            b = json.dumps(x).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self.send([{"is_processing": i < busy[0], "n_prompt_tokens": 1000, "n_prompt_tokens_processed": read[0]} for i in range(2)] if self.path == "/slots" else {"status": "ok"})
        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self.send({"tokens": q["content"].split()})
            with lock: busy[0] += 1
            if q.get("stream"):         # a long prompt, 7 s to read: a client that leaves ends it only with the switch on
                for read[0] in range(100, 1000, 10):
                    time.sleep(0.08)
                    if new and not bad("slow") and select.select([self.connection], [], [], 0)[0]:
                        left[0] = 1
                        print("g9-server: slot 0: the client left while its prompt was read: the 500 tokens read so far are kept", file=sys.stderr, flush=True)
                        break
                read[0], self.close_connection = 0, True
                with lock: busy[0] -= 1
                return
            time.sleep(0.15)
            two = busy[0] > 1
            with lock: busy[0] -= 1
            pen = any(q.get(k) for k in ("presence_penalty", "frequency_penalty"))
            said = q["messages"][-1]["content"]
            text = answer(said if isinstance(said, str) else json.dumps(said), q["max_tokens"]) + ("?" if two and bad("slots") or left[0] and bad("stale") else "")
            t = {} if pen and (E.get("G9_PEN_MTP") == "0" or WRONG == "nomtp") else {"draft_accepted_per_cycle": 1.5}
            if "G9_LOOKUP_TRAIL" in E:
                n = 900 if on("G9_LOOKUP_TRAIL") and not bad("nocopy") else 500
                t.update(predicted_per_second=n / 3, draft={"lookup": {"cycles": n // 6, "drafted": n + 50, "accepted": n}})
            self.send({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"completion_tokens": q["max_tokens"]}, "timings": t})
    kernels(range(1, 6))
    if "--mtp-file" not in args or "none" in args and "G9_TSPLIT" in E:
        pass
    elif WRONG != "head":
        print("qwen35: MTP head: %s" % ("built-in" if arg("--mtp-file") == "none" else arg("--mtp-file") + " (a separate file; the built-in head is not loaded)"), file=sys.stderr, flush=True)
    else:
        print("qwen35: MTP head: built-in", file=sys.stderr, flush=True)
    if bad("log"):
        print("hipErrorOutOfMemory", file=sys.stderr, flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", int(arg("--port"))), H).serve_forever()
