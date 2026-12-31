#!/usr/bin/env python3
"""split_cancel.py --tree DIR [--old-image IMAGE] [--tokens N] [--dry-run]: a client that leaves while its long prompt is read, on Qwen3.8-27B
split over two cards (G9_TSPLIT=0,1).

2.2.2 reads such a prompt to its end: both cards stay busy for nobody. Three servers:
  old    the released 2.2.2 image (without --old-image: this build with G9_TSPLIT_CANCEL=0): shows the problem, the time from the client's
         leaving until the server is idle
  new    G9_TSPLIT_CANCEL=1: the same, and it must be idle within LIMIT s; then the replies that follow it
  fresh  the same requests on a server where nobody ever left: every reply after a cancel must equal this one's
The follow-ups, greedy: another prompt straight after leaving; the abandoned prompt again (it may use what was read); leave once more, then
a short chat. Two cards, through gpuq --gpus 0,1. Exit 0 PASS, 1 FAIL, 3 INCOMPLETE. Files in ~/LLMs/ruby-card-tests/out/."""
import argparse, http.client, json, os, subprocess, sys, time
from pathlib import Path
import card

MODEL = Path("/mnt/models/qwen27b/models/ud/Qwen3.8-27B-UD-Q4_K_M.gguf")
LIMIT = 5.0         # s until idle: a chunk's read, plus the checkpoint of what was read
GONE = "the client left while its prompt was read"
WORDS = "harbour lantern gravel copper meadow signal timber anchor velvet ladder cinder marble willow engine saddle pepper canvas thunder ribbon hollow".split()


def long_text(seed, tokens):
    """about that many tokens of numbered lines, different for every seed"""
    out, n, i = [], 0, 0
    while n < tokens:
        w = [WORDS[(seed * 7 + i * (3 + k) + k * k) % len(WORDS)] for k in range(9)]
        out.append("%d. The %s." % (i + 1, " ".join(w)))
        n, i = n + 14, i + 1
    return "\n".join(out)


ASK = "\n\nWhich words stand in lines 3 and 40? Then write four sentences about a harbour."
SHORT = "Write a Python function that returns the n-th prime number. Code only."
OTHER = "Explain in four sentences why the sky is blue."


def slots(s):
    return json.loads(s.get("/slots", 30))


def leave(s, prompt):
    """streams the prompt, hangs up once a part of it was read; (tokens read then, prompt tokens, s until no slot works)"""
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
    body = {"model": "card", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    t0 = time.monotonic()
    while True:
        on = [x for x in slots(s) if x["is_processing"] and 0 < x["n_prompt_tokens_processed"] < x["n_prompt_tokens"]]
        if on:
            break
        if time.monotonic() - t0 > 90:
            raise RuntimeError("the long prompt was never seen half read")
        time.sleep(0.05)
    c.close()
    t0 = time.monotonic()
    while any(x["is_processing"] for x in slots(s)):
        if time.monotonic() - t0 > 240:
            raise card.Stall("still working 240 s after the client left")
        time.sleep(0.02)
    return on[0]["n_prompt_tokens_processed"], on[0]["n_prompt_tokens"], time.monotonic() - t0


class Released(card.Build):
    """the program of a released image instead of the tree's"""
    def __init__(self, a, image):
        self.__dict__.update(card.Build(a, ["g9-server"]).__dict__)
        self.image, self.programs = image, {"g9-server": "/usr/local/bin/g9-server"}

    def command(self, *args, **kw):
        c, e = super().command(*args, **kw)
        return c[:2] + ["--entrypoint", ""] + c[2:], e

    def identity(self):
        return {"image": self.image}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-image", help="a released image for the first server, e.g. ghcr.io/g0ldd1/ruby-gfx906:2.2.2")
    ap.add_argument("--tokens", type=int, default=24000, help="the long prompt")
    ap.add_argument("--only-old", action="store_true", help="only show the problem")
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-server"])
    if not a.only_old and not build.holds("g9-server", "G9_TSPLIT_CANCEL"):
        sys.exit("this build does not hold G9_TSPLIT_CANCEL")
    old = Released(a, a.old_image) if a.old_image and not a.fake else build
    if a.old_image and not a.fake:
        if subprocess.run(["docker", "image", "inspect", a.old_image], capture_output=True).returncode:
            sys.exit("no image %s here" % a.old_image)
    if not a.fake and not MODEL.is_file():
        sys.exit("missing: %s" % MODEL)
    print("Qwen3.8-27B UD-Q4_K_M, G9_TSPLIT=0,1, a prompt of about %d tokens\nold: %s\nnew: %s" % (a.tokens, old.identity(), build.identity()))
    if a.dry_run:
        return 0
    if not a.fake and (not os.environ.get("GPUQ_JOB") or len(os.environ.get("GPUQ_GPU", "").split(",")) != 2):
        sys.exit("run it through gpuq --gpus 0,1")
    out = card.new_out("split-cancel")
    bad, notes, data = [], [], {}
    args = ["--ctx", max(32768, a.tokens + 8192), "--slots", "1", "--mtp", "1", "--mtp-file", "none", "--alias", "card"]
    first, second = long_text(1, a.tokens) + ASK, long_text(2, a.tokens) + ASK
    try:
        for name, b, env in (("old", old, {"G9_TSPLIT_CANCEL": 0}), ("new", build, {"G9_TSPLIT_CANCEL": 1}), ("fresh", build, {"G9_TSPLIT_CANCEL": 1})):
            if a.only_old and name != "old":
                continue
            with card.Server(b, out, name, MODEL, args, {"G9_TSPLIT": "0,1", "G9_WARMUP": 1, **env}, observe=False) as s:
                r = {}
                if name != "fresh":
                    r["leave"] = leave(s, first)
                    notes.append("%s: left at %d of %d prompt tokens, idle after %.1f s" % (name, *r["leave"]))
                if name != "old":
                    r["other"] = s.chat(OTHER, 128)
                    r["again"] = s.chat(first, 160)
                    if name == "new":
                        r["leave2"] = leave(s, second)
                        notes.append("new: left again at %d of %d, idle after %.1f s" % r["leave2"])
                    r["short"] = s.chat(SHORT, 160)
                log = s.text()
            data[name] = r
            if m := card.BAD_LOG.search(log):
                bad.append("%s: the server log says %r" % (name, m[0]))
            if "diverged" in log:
                bad.append("%s: the two cards fell out of step" % name)
            if name == "new" and GONE not in log:
                bad.append("new: the log does not say that the read stopped")
        if not a.only_old:
            for k in ("leave", "leave2"):
                if data["new"][k][2] > LIMIT:
                    bad.append("new: idle only after %.1f s (limit %g s)" % (data["new"][k][2], LIMIT))
            for k in ("other", "again", "short"):
                if card.said(data["new"][k]) != card.said(data["fresh"][k]):
                    bad.append("%s: the reply after a cancel differs from a fresh server's" % k)
            kept = data["new"]["again"]["timings"].get("cache_n", 0)
            notes.append("the abandoned prompt again: %d tokens did not have to be read a second time" % kept)
        if data["old"]["leave"][2] <= LIMIT:
            notes.append("NOTE: the old server was idle within the limit too: the problem did not show, use more --tokens")
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, [], notes, {"old": old.identity(), "build": build.identity(), "model": str(MODEL), "tokens": a.tokens, "runs": data})


if __name__ == "__main__":
    sys.exit(main())
