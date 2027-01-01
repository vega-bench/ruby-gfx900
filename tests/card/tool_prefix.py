#!/usr/bin/env python3
"""tool_prefix.py --tree DIR --model 4b|9b [--dry-run]: the turn after a tool call on Qwen3.5 (G9_TOOL_CHECKPOINT) reads only what is new.

Two servers, off (G9_TOOL_CHECKPOINT=0) and on, get the same chats: prompts of several lengths, so the saved point falls in different
places of a chunk, a tool call, its result and a question. Wanted:
  first turn    every token and every top-20 log probability the same bits off and on (the state is saved while the prompt is read as usual)
  second turn   off reads it all again; on reuses at least 95 % of the first prompt; the same first token, and a mean KLD of at most
                1e-4 between the two replies
--chat: the same without tools: an answer in plain text and a follow-up question.
--grid: the default (G9_TOOL_CHECKPOINT=2), with the setting left out. One server: a chat, its next turn (resumed), another chat, the same next turn read from the start. The two
replies must be the same bits, and the resumed one reads fewer than 1,024 old tokens again. Then a server with the switch off reads the
same prompts and the distance is printed. It judges nothing: the cuts moved, so the last bits do (28 Dec: up to 4.4e-4 on the 9B's and 1.5e-3
on the 4B's replies, above the usual 1e-4 for a default; the owner allowed it for these two models that day).
--busy: --grid with a second slot that writes all the while.
--control: how far 2.2.2's own cached tool step (no new question, so the prompt is reused with the switch off) is from the same
prompt read cold. It judges nothing: a yardstick for the KLD above.
One card, through gpuq. Exit 0 PASS, 1 FAIL, 3 INCOMPLETE."""
import argparse, json, math, sys, threading
from pathlib import Path
import card

DIR = {"4b": Path("/mnt/models/dust9b/qwen35-4b"), "9b": Path("/mnt/models/dust9b/qwen35-9b")}
TOOLS = [{"type": "function", "function": {"name": "Bash", "description": "Run a shell command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
LINES = (12, 60, 220, 333, 700, 1500)      # lines of system prompt: about 300 to 9,000 tokens


def chat(n):
    return [{"role": "system", "content": "tool replay %d\n" % n + "".join("Rule %d: keep answers short and exact.\n" % i for i in range(n))},
            {"role": "user", "content": "List the files in /srv/data%d, then tell me which is the largest." % n}]


def after(messages, n):
    return messages + [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "Bash", "arguments": json.dumps({"command": "ls -l /srv/data%d" % n})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "-rw-r--r-- 1 a a 120 notes.txt\n-rw-r--r-- 1 a a 98304 harbour.png\n-rw-r--r-- 1 a a 4096 list.csv"},
        {"role": "user", "content": "Which one is the largest, and why? Answer in three sentences."}]


def follow(messages, n):   # --chat: no tools, a plain answer and the next question
    return messages + [{"role": "assistant", "content": "I would run ls -l /srv/data%d and compare the sizes." % n},
                       {"role": "user", "content": "Which column holds the size, and why does it matter? Answer in three sentences."}]


def step(messages, n):   # the tool's result and no new question: the empty thinking block stays, so the cache holds without the switch
    return after(messages, n)[:-1]


def probs(r):
    return r["choices"][0]["logprobs"]["content"]


def kld(a, b):
    """mean over the tokens both wrote alike: sum p (log p - log q) on the first one's top 20"""
    ks = []
    for u, v in zip(a, b):
        p, q = ({t["token"]: t["logprob"] for t in x["top_logprobs"]} for x in (u, v))
        ks.append(sum(math.exp(l) * (l - q[t]) for t, l in p.items() if t in q))
        if u["token"] != v["token"]:
            break
    return sum(ks) / len(ks), len(ks)


def grid(a, build, model, out):
    bad, notes, rows = [], [], []
    turn = follow if a.chat else after
    more = dict(logprobs=True, top_logprobs=20, **({} if a.chat else dict(tools=TOOLS)))
    size = lambda r: r["timings"]["cache_n"] + r["timings"]["prompt_n"]
    args = ["--ctx", 24576, "--slots", "2" if a.busy else "1", "--mtp", "auto", "--alias", "card"]
    limit = {"G9_VRAM_LIMIT_GB": 16}
    stop = threading.Event(); wrote = []
    try:
        with card.Server(build, out, "grid", model, args, limit, observe=False) as s:
            def writer():
                while not stop.is_set():
                    wrote.append(s.chat([{"role": "user", "content": "Write a long story about a lighthouse keeper. Part %d." % len(wrote)}], 256))
            w = threading.Thread(target=writer, daemon=True)
            if a.busy:
                w.start()
            def one(first, second, label):
                s.chat([{"role": "user", "content": "Say hello."}], 4)   # nothing shared with what comes next
                f = s.chat(first, 48, **more); g = s.chat(second, 96, **more)
                s.chat([{"role": "user", "content": "Say hello."}], 4)
                c = s.chat(second, 96, **more)
                total, kept = size(f), g["timings"]["cache_n"]
                if c["timings"]["cache_n"] > 16:
                    bad.append("%s: the second read was not a full one (%d reused)" % (label, c["timings"]["cache_n"]))
                if total > 1100 and kept < total - 1024 - 32:
                    bad.append("%s: %d tokens, only %d reused" % (label, total, kept))
                if card.said(g) != card.said(c) or probs(g) != probs(c):
                    bad.append("%s: resumed and full read differ (KLD %.2e)" % (label, kld(probs(g), probs(c))[0]))
                notes.append("%s: %d tokens, next turn %d: reused %d, read in %.0f ms (full: %.0f ms), %s" % (
                    label, total, size(g), kept, g["timings"]["prompt_ms"], c["timings"]["prompt_ms"], "same bits" if probs(g) == probs(c) else "DIFFERENT"))
                rows.append([f, g, c])
                return size(g)
            for n in LINES:
                one(chat(n), turn(chat(n), n), "%d lines" % n)
            # the last piece of the resumed read 1 to 9 tokens long (the prompt's last token is always read alone)
            def padded(k):
                m = turn(chat(220), 220); m[-1] = dict(m[-1], content=m[-1]["content"] + " a" * k); return m
            base = size(s.chat(padded(1), 1, **more))
            for tail in (1, 2, 5, 9):
                k = 1 + (tail + 1 - base) % 1024
                got = one(chat(220), padded(k), "tail %d" % tail)
                if (got - 1) % 1024 != tail:
                    bad.append("tail %d: the prompt has %d tokens" % (tail, got))
            stop.set()
            if a.busy:
                w.join()
                notes.append("the other slot wrote %d replies meanwhile" % len(wrote))
                if len(wrote) < 3:
                    bad.append("the other slot hardly wrote")
            if x := card.BAD_LOG.search(s.text()):
                bad.append("the server log says %r" % x[0])
        if not a.busy:
            with card.Server(build, out, "off", model, args, {**limit, "G9_TOOL_CHECKPOINT": 0}, observe=False) as s:
                for n, (f, g, c) in zip(LINES, rows):
                    for what, m, had, k in (("first", chat(n), f, 48), ("next", turn(chat(n), n), c, 96)):
                        o = s.chat(m, k, **more)
                        d, over = kld(probs(o), probs(had))
                        notes.append("%d lines, %s turn against the switch off: %s, KLD %.2e over %d tokens" % (
                            n, what, "the same reply" if card.said(o) == card.said(had) else "another wording", d, over))
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    finally:
        stop.set()
    return card.finish(out, bad, [], notes, {"build": build.identity(), "model": str(model), "runs": rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(DIR), required=True)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--busy", action="store_true")
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-server"])
    if not build.holds("g9-server", "G9_TOOL_CHECKPOINT"):
        sys.exit("this build does not hold G9_TOOL_CHECKPOINT")
    model = a.file or next(iter(sorted(p for p in DIR[a.model].glob("*.gguf") if "mtp" not in p.name and "mmproj" not in p.name)), None)
    if not a.fake and (not model or not model.is_file()):
        sys.exit("no model file in %s" % DIR[a.model])
    print("Qwen3.5 %s: %s\n%s" % (a.model, model, build.identity()))
    if a.dry_run:
        return 0
    card.one_card(a)
    out = card.new_out("tool-%s-%s" % ("control" if a.control else "chat" if a.chat else "prefix", a.model))
    bad, notes, runs = [], [], {}
    if a.grid or a.busy:
        return grid(a, build, model, out)
    try:
        for name, on in (("cold", 0), ("cached", 0)) if a.control else (("off", 0), ("on", 1)):
            with card.Server(build, out, name, model, ["--ctx", 32768, "--slots", "1", "--mtp", "auto", "--alias", "card"],
                             {"G9_VRAM_LIMIT_GB": 16, "G9_TOOL_CHECKPOINT": on}, observe=False) as s:
                rows = []
                for n in LINES:
                    m = chat(n)
                    more = dict(logprobs=True, top_logprobs=20, **({} if a.chat else dict(tools=TOOLS)))
                    if a.control:
                        if name == "cached":
                            s.chat(m, 48, **more)
                        rows.append(s.chat(step(m, n), 96, **more))
                        continue
                    rows.append([s.chat(m, 48, **more), s.chat((follow if a.chat else after)(m, n), 96, **more)])
                runs[name] = rows
                if x := card.BAD_LOG.search(s.text()):
                    bad.append("%s: the server log says %r" % (name, x[0]))
        for i, n in enumerate(LINES if a.control else ()):
            g0, g1 = runs["cold"][i], runs["cached"][i]
            t0, t1 = g0["timings"], g1["timings"]
            if t0["cache_n"] > .1 * t0["prompt_n"] or t1["cache_n"] < .5 * t1["prompt_n"] + 1:
                bad.append("not a cold and a cached read: %d and %d tokens reused" % (t0["cache_n"], t1["cache_n"]))
            k, c = kld(probs(g0), probs(g1))
            notes.append("%5d tokens: cached %d, reply %s, KLD %.2e over %d tokens" % (
                t1["cache_n"] + t1["prompt_n"], t1["cache_n"], "the same" if card.said(g0) == card.said(g1) else "differs", k, c))
        for i, n in enumerate(() if a.control else LINES):
            (f0, g0), (f1, g1) = runs["off"][i], runs["on"][i]
            total = f1["timings"]["cache_n"] + f1["timings"]["prompt_n"]
            if card.said(f0) != card.said(f1) or probs(f0) != probs(f1):
                bad.append("%d tokens: the first reply changed (KLD %.2e)" % (total, kld(probs(f0), probs(f1))[0]))
            kept = g1["timings"]["cache_n"]
            if total >= 256 and not .95 * total <= kept <= total:   # shorter prompts keep no extra state
                bad.append("%d tokens: only %d reused after the tool call" % (total, kept))
            if probs(g0)[0]["token"] != probs(g1)[0]["token"]:
                bad.append("%d tokens: the second reply starts with another token" % total)
            k, c = kld(probs(g0), probs(g1))
            if k > 1e-4:
                bad.append("%d tokens: the second reply is KLD %.2e from a full read (limit 1e-4)" % (total, k))
            same = card.said(g0) == card.said(g1)
            notes.append("%5d tokens: reused %d (off: %d), read in %.0f ms (off: %.0f ms); second reply %s, KLD %.2e over %d tokens" % (
                total, kept, g0["timings"]["cache_n"], g1["timings"]["prompt_ms"], g0["timings"]["prompt_ms"], "the same" if same else "differs", k, c))
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, [], notes, {"build": build.identity(), "model": str(model), "runs": runs})


if __name__ == "__main__":
    sys.exit(main())
