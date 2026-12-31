#!/usr/bin/env python3
"""lookup_copy.py --quant q4|q5 --tree DIR [--ctx N] [--dry-run]: copying after an edit (G9_LOOKUP_TRAIL), off against on, in one build.

Off is 2.2.2's lookup. Every reply is greedy, so its text must be the same in both arms: an edit of a file, a rename, a file shown by
grep -n, a patch to apply, a picture, and two chats at once. The arms run off, on, on, off, a fresh server each, and the four files are
asked for twice in each, so the speeds of the same replies come from the same card at both ends of the job. With the switch on more of
the drafts must come from the text (that is what it is for); a reply that never drafted from it is a failure, not a pass.
Speed: decode tok/s of the four replies, off against on. It is reported, not judged: the bar is in the notes of the change.
One card, through gpuq. Exit 0 PASS, 1 FAIL, 3 INCOMPLETE. Files: SUMMARY.txt and result.json in ~/LLMs/ruby-card-tests/out/."""
import argparse, base64, json, statistics, struct, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
import card

MMPROJ = card.LLMS / "qwen4/desk-models/mmproj-Qwen4-35B-A3B-BF16.gguf"
ENV = {"G9_LOOKUP": 1, "G9_WARMUP": 1}
ARMS = (("off", 0), ("on", 1), ("on", 1), ("off", 0))

SRC = '''import json
import time
from pathlib import Path


class Store:
    """Keeps named records in one JSON file and writes it back after every change."""

    def __init__(self, path, limit=1000):
        self.path = Path(path)
        self.limit = limit
        self.records = {}
        self.changed = 0
        if self.path.is_file():
            self.records = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records, indent=1), encoding="utf-8")
        tmp.replace(self.path)
        self.changed = 0

    def put(self, name, value):
        if name not in self.records and len(self.records) >= self.limit:
            oldest = min(self.records, key=lambda k: self.records[k]["time"])
            del self.records[oldest]
        self.records[name] = {"value": value, "time": time.time()}
        self.changed += 1
        self.save()

    def get(self, name, default=None):
        record = self.records.get(name)
        if record is None:
            return default
        return record["value"]

    def remove(self, name):
        if name in self.records:
            del self.records[name]
            self.changed += 1
            self.save()

    def names(self, prefix=""):
        return sorted(k for k in self.records if k.startswith(prefix))

    def older_than(self, seconds):
        now = time.time()
        return [k for k, r in self.records.items() if now - r["time"] > seconds]

    def clean(self, seconds):
        old = self.older_than(seconds)
        for name in old:
            del self.records[name]
        if old:
            self.changed += len(old)
            self.save()
        return len(old)
'''
LINES = SRC.splitlines()
GREP = "\n".join("src/store.py:%d:%s" % (i + 1, x) for i, x in enumerate(LINES))
PATCH = """--- a/store.py
+++ b/store.py
@@ -21,9 +21,10 @@ class Store:
     def save(self):
         tmp = self.path.with_suffix(".tmp")
         tmp.write_text(json.dumps(self.records, indent=1), encoding="utf-8")
         tmp.replace(self.path)
         self.changed = 0
+        self.saved_at = time.time()

     def put(self, name, value):
-        if name not in self.records and len(self.records) >= self.limit:
+        if self.limit and name not in self.records and len(self.records) >= self.limit:
             oldest = min(self.records, key=lambda k: self.records[k]["time"])
             del self.records[oldest]
"""
CODE = " Reply with the whole new file in one code block and nothing else."
FILES = [("edit", "Here is store.py:\n\n```python\n%s```\n\nMake get() count its hits in a new attribute self.hits (set to 0 in __init__), and make clean() print how many "
          "records it removed." % SRC + CODE),
         ("rename", "Here is store.py:\n\n```python\n%s```\n\nRename the attribute records to entries everywhere, and the method older_than to stale." % SRC + CODE),
         ("grep", "This is what `grep -n \"\" src/store.py` printed:\n\n```\n%s\n```\n\nWrite the file without the prefixes, with remove() returning True when it removed something and "
          "False otherwise." % GREP + CODE),
         ("diff", "Here is store.py:\n\n```python\n%s```\n\nApply this patch:\n\n```diff\n%s```\n" % (SRC, PATCH) + CODE)]
TOKENS = 1100      # the file is about 560 tokens


def png(w=256, h=192):
    """a red picture with a blue square, no library needed"""
    rows = b"".join(b"\0" + b"".join(bytes((30, 60, 220)) if w // 4 < x < w // 2 and h // 4 < y < h // 2 else bytes((220, 40, 30)) for x in range(w)) for y in range(h))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")


IMAGE = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png()).decode()}},
                                      {"type": "text", "text": "Describe the picture in one sentence. Then copy this list and add the picture's two colours to it:\n" +
                                       "\n".join("- %s" % c for c in "amber beige bronze coral cream crimson indigo ivory khaki lavender maroon olive teal turquoise".split())}]}]


def drafts(reply):
    """(cycles, accepted) of the drafts copied from the text"""
    d = reply.get("timings", {}).get("draft", {}).get("lookup") or {}
    return d.get("cycles", 0), d.get("accepted", 0)


def serve(a, build, out, i, name, value):
    r = {"texts": {}, "speed": {}, "lookup": {}, "tokens": {}}
    args = ["--ctx", a.ctx, "--slots", "2", "--mtp", "auto", "--mtp-file", card.HEAD, "--mmproj", MMPROJ, "--alias", "card"]
    bad = []
    with card.Server(build, out, "%d-%s" % (i, name), card.MODEL[a.quant], args, {**ENV, "G9_LOOKUP_TRAIL": value}, observe=False) as s:
        for turn in range(2):
            for what, prompt in FILES:
                x = s.chat(prompt, TOKENS)
                t = card.said(x)
                if r["texts"].setdefault(what, t) != t:
                    bad.append("%s: %s: the second reply differs from the first" % (name, what))
                r["speed"].setdefault(what, []).append(x["timings"]["predicted_per_second"])
                r["lookup"][what], r["tokens"][what] = drafts(x), x["usage"]["completion_tokens"]
        if i < 2:           # correctness only: once an arm
            r["texts"]["picture"] = card.said(s.chat(IMAGE, 256))
            both = False
            with ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(s.chat, p, TOKENS) for _, p in (FILES[0], FILES[2])]
                while not all(j.done() for j in jobs):
                    both |= sum(bool(x["is_processing"]) for x in json.loads(s.get("/slots", 10))) >= 2
                    time.sleep(0.02)
                got = [card.said(j.result()) for j in jobs]
            for (what, _), t in zip((FILES[0], FILES[2]), got):
                if t != r["texts"][what]:
                    bad.append("%s: %s beside another chat: the text differs from alone" % (name, what))
            if not both:
                bad.append("%s: the two chats never ran together" % name)
        log = s.text()
    bad += ["%s: %s" % (name, x) for x in card.loaded_head(log, card.HEAD)]
    if m := card.BAD_LOG.search(log):
        bad.append("%s: the server log says %r" % (name, m[0]))
    return r, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=("q4", "q5"), required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-server"])
    if not build.holds("g9-server", "G9_LOOKUP_TRAIL"):
        sys.exit("this build does not hold G9_LOOKUP_TRAIL")
    if not a.fake and not MMPROJ.is_file():
        sys.exit("missing: %s" % MMPROJ)
    print("%s: G9_LOOKUP_TRAIL %s, %d file prompts twice each, a picture, two chats\n%s" % (a.quant, " ".join(str(v) for _, v in ARMS), len(FILES), build.identity()))
    if not a.fake:
        card.pinned(card.MODEL[a.quant], card.HEAD)
    if a.dry_run:
        return 0
    card.one_card(a)
    out = card.new_out("lookup-copy-%s" % a.quant)
    bad, notes, runs = [], [], []
    try:
        for i, (name, value) in enumerate(ARMS):
            r, b = serve(a, build, out, i, name, value)
            bad += b
            for what, text in r["texts"].items():
                if runs and text != runs[0][1]["texts"][what]:
                    bad.append("%s (server %d): the text differs from 2.2.2's lookup" % (what, i))
            runs.append((name, r))
        def of(name, what):
            return statistics.mean(v for n, r in runs if n == name for v in r["speed"][what])
        ratio = []
        for what, _ in FILES:
            off, on = of("off", what), of("on", what)
            (c0, k0), (c1, k1) = runs[0][1]["lookup"][what], runs[1][1]["lookup"][what]
            ratio.append(on / off)
            notes.append("%-7s %4d tokens: %.1f -> %.1f tok/s (%+.1f %%); tokens copied from the text %d -> %d, in %d -> %d passes" % (
                what, runs[0][1]["tokens"][what], off, on, 100 * (on / off - 1), k0, k1, c0, c1))
            if not k1:
                bad.append("%s: nothing was copied from the text with the switch on" % what)
        if sum(runs[1][1]["lookup"][w][1] for w, _ in FILES) <= sum(runs[0][1]["lookup"][w][1] for w, _ in FILES):
            bad.append("the switch did not copy more tokens from the text than 2.2.2's lookup")
        notes.append("all four: %+.1f %% (mean of the ratios), arms off on on off" % (100 * (statistics.mean(ratio) - 1)))
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, [], notes, {"quant": a.quant, "build": build.identity(), "runs": [{"arm": n, **r} for n, r in runs]})


if __name__ == "__main__":
    sys.exit(main())
