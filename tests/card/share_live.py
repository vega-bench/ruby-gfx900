#!/usr/bin/env python3
"""Muse Glimmer: chats that take a prompt start from each other (G9_GL_PREFIX_SHARE=session, PR 107) answer as each does alone.
Four agents with the same long instructions talk for eight turns, starting six seconds apart so that later ones find the start in a busy slot.
Every reply must be the one the chat gets alone on a server without sharing; no copy between private sessions, no other chat's password in a
reply, no growing memory. A copy that ended inside a read pass (up to 28 Dec 2026) changed the wording: 10 of 256 replies.
share_live.py --model GGUF --tree TREE [--split] [--dry-run]   (--split: also with the tensors over two cards). No speed figures. Under gpuq only."""
import argparse, hashlib, os, re, sys, threading, time
from pathlib import Path
import card

TURNS, WORDS = 8, ["heron", "copper", "lantern", "walnut"]
RULES = "\n".join(f"Rule {i}: when the case number is {i}, file the report under drawer {i * 7 % 91}." for i in range(1, 90))
COPY = re.compile(r"tokens of the prompt copied from slot")
SEEN = []


def res(ok, name, detail=""):
    SEEN.append(bool(ok)); print("PASS" if ok else "FAIL", name, str(detail)[:400], flush=True)


def vram():
    return [int((p / "mem_info_vram_used").read_text()) / 2**30 for p in sorted(Path("/sys/class/drm").glob("card*/device")) if (p / "unique_id").is_file()]


def agent(s, i, scope):
    msgs, said = [{"role": "system", "content": RULES}], []
    for t in range(TURNS):
        n = 3 + (i * 17 + t * 7) % 80
        q = (f"The password of this chat is {WORDS[i]}. Which drawer takes case {n}? Then explain at length how a filing system works." if t == 0 else
             f"Which drawer takes case {n}? One sentence." if t < TURNS - 1 else "What is the password of this chat? One word.")
        msgs.append({"role": "user", "content": q})
        r = s.post("/v1/chat/completions", dict(model="card", messages=msgs, max_tokens=300 if t < 2 else 48, temperature=0, stream=False,
                   enable_thinking=False, chat_template_kwargs={"enable_thinking": False}), 900,
                   {"X-Ruby-Session": hashlib.sha256((s.name + scope).encode()).hexdigest()})
        said.append(str(card.said(r))); msgs.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
    return said


def crowd(s, scopes):
    got, err = {}, []
    def one(i):
        time.sleep(6 * i)
        try: got[i] = agent(s, i, scopes[i])
        except Exception as e: err.append("agent %d: %r" % (i, e))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]
    return got, err


def run(a, b, out, tag, env):
    def server(name, slots, share, batch):
        return card.Server(b, out, f"{tag}-{name}", a.model, ["--ctx", 4096, "--slots", slots, "--chat-resume", 0, "--api-key", "share-live"],
                           {**env, "G9_GL_CKPT": 1, "G9_GL_PREFIX_SHARE": share, "G9_GL_BATCH": batch}, load_timeout=600, observe=False, key="share-live")
    with server("alone", 1, "off", 0) as s: want = {i: agent(s, i, "alone%d" % i) for i in range(4)}
    res(all(WORDS[i] in want[i][-1].lower() for i in want), tag + ".alone", [w[-1] for w in want.values()])
    copied = 0
    with server("together", 4, "session", 1) as s:
        base = None
        for k, scopes in enumerate(("abcd", "xxyy", "zzzz")):
            before = len(COPY.findall(s.text())); got, err = crowd(s, [c + str(k) for c in scopes]); n = len(COPY.findall(s.text())) - before
            copied += n; v = vram(); base = base or v; name = f"{tag}.{scopes}"
            diff = [(i, t) for i in got for t in range(TURNS) if got[i][t] != want[i][t]]
            res(not err and not diff, name + ".same-as-alone", f"{n} copies, {len(diff)} replies differ {diff[:6]} {err}")
            res(not [1 for i in got for j, w in enumerate(WORDS) if j != i and w in got[i][-1].lower()], name + ".password")
            res(len(set(scopes)) < 4 or n == 0, name + ".private", f"{n} copies")
            res(max(x - y for x, y in zip(v, base)) < .5, name + ".memory", [round(x, 2) for x in v])
        res(copied > 0, tag + ".copied", copied); res(not card.BAD_LOG.search(s.text()), tag + ".log")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tree", type=Path, required=True); ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--split", action="store_true"); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args(); a.fake = None
    b = card.Build(a, ["g9-server"])
    if a.dry_run: print("ready", b.tree, a.model.stat().st_size); return 0
    if not os.getenv("GPUQ_JOB") or os.getenv("GPUQ_CHECK") == "1": sys.exit("run this through gpuq")
    out = Path(os.getenv("SHARE_OUT", "/tmp")) / ("share-" + os.environ["GPUQ_JOB"]); out.mkdir(parents=True)
    run(a, b, out, "one", {})
    if a.split: run(a, b, out, "two", {"G9_TSPLIT": "0,1"})
    print("VERDICT", "PASS" if all(SEEN) else "FAIL", "%d of %d" % (sum(SEEN), len(SEEN))); return 0 if all(SEEN) else 1


if __name__ == "__main__": sys.exit(main())
