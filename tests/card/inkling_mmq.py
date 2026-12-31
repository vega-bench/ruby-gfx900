#!/usr/bin/env python3
"""GPU1 correctness regression for Inkling expert IQ3 MMQ."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

LLMS = Path.home() / "LLMs"
RESUME = LLMS / "ruby-card-tests/resume88/pr92"
BASE = LLMS / "gfx906-engine/scratch/do/trees/9f460962fa4c/build/bin/g9-server"
OLD = LLMS / "ruby-card-tests/out/pr-inkling-20261225-004459-321642"
TEXT = LLMS / "gfx906-tooling/kmap/prompts/pp-text.txt"
MODEL = Path("/mnt/models/inkling/models/gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
IMAGE = "sha256:6a66e77deaf8ae691e9cd066a9c61ef205abaff2f6646febf6da954fa825b847"
UUID = "GPU-3b1220e17337ec1b"
SIZES = (1500, 3000, 6000, 9000, 14000, 20000, 28000)
PROMPT_TOKENS = (560, 1124, 2235, 3246, 5067, 7485, 10360)
BAR = 1e-4
AUDIT = re.compile(r"mmq check blk (\d+) gate_up \((iq3_s|iq3_xxs),.*?(\d+) differing floats")
HTTP = """import sys, urllib.request
data = sys.stdin.buffer.read() or None
request = urllib.request.Request("http://127.0.0.1:18242" + sys.argv[1], data,
                                 {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=600 if data else 4) as response:
    sys.stdout.buffer.write(response.read())
"""


def require(ok, error):
    if not ok:
        raise ValueError(error)


def pin(path, expected):
    with path.open("rb") as f:
        require(file_digest(f, "sha256").hexdigest() == expected, f"pin mismatch: {path}")


def recorded():
    pin(OLD / "SUMMARY.txt", "5b9120e1a9c348b32d4c6c89959d8d9455789e514a4277d390d13d5c4369b93e")
    pin(OLD / "mmqk0.log", "e0ea14e9305becc68b61ee22e1ab6d7a7d60e5887788b8323f2f593dc97c909e")
    pin(OLD / "mmqk1.log", "657a9beda3982cd1032b6ca79b1708ae2c4666b54c618c854d8fd946350de8e9")
    pin(OLD / "replies.json", "b4228c8040b4dd69b39cd453e4b6a6c0971a04bfc54ec99cee2cdb5a4033a64e")
    r = json.loads((OLD / "replies.json").read_text())
    old = [compare(a, b) for a, b in zip(r["0"], r["1"], strict=True)]
    require(len(old) == len(SIZES) and all(row["kld"] > BAR for row in old),
            "historical regression did not reproduce in the archived comparator")
    require("gate_up 16, down 0" in (OLD / "mmqk1.log").read_text(), "historical MMQ dispatch absent")
    print("Archived #92 KLD", " ".join(f"{r['kld']:.6g}/{r['rows']}" for r in old), flush=True)
    return r


def token(t):
    return bytes(t["bytes"]) if t.get("bytes") is not None else t["token"].encode()


def compare(a, b):
    # Retain pr9x.py's top-20 intersection KLD on the common greedy prefix.
    ca, = a["choices"]
    cb, = b["choices"]
    x, y = (c["logprobs"]["content"] for c in (ca, cb))
    values = []
    for lhs, rhs in zip(x, y):
        p, q = ({t["token"]: t["logprob"] for t in v["top_logprobs"]} for v in (lhs, rhs))
        shared = p.keys() & q.keys()
        require(shared, "top-20 comparison has no common support")
        k = sum(math.exp(p[t]) * (p[t] - q[t]) for t in sorted(shared))
        require(math.isfinite(k), "non-finite KLD")
        values.append(k)
        if token(lhs) != token(rhs):
            break
    require(values, "empty logprob comparison")
    return dict(kld=sum(values) / len(values), rows=len(values), exact_logits=x == y,
                same_tokens=[token(t) for t in x] == [token(t) for t in y],
                same_message=ca["message"] == cb["message"], same_finish=ca["finish_reason"] == cb["finish_reason"])


def command(name, binary, switch):
    return ["docker", "run", "--rm", "--pull=never", "--network", "none", "--name", name,
            "--user", f"{os.getuid()}:{os.getgid()}", "--device=/dev/kfd", "--device=/dev/dri",
            "--group-add", "video", "--group-add", "991", "--ipc=host", "--security-opt", "seccomp=unconfined",
            "--ulimit", "core=0", "--ulimit", "memlock=-1:-1", "-e", "HOME=/tmp",
            "-e", f"ROCR_VISIBLE_DEVICES={UUID}", "-e", f"G9_MMQ_K={switch}", "-e", "G9_MMQ_NC=16",
            *(["-e", "G9_INK_MMQ_CHECK=1"] if switch else []),
            "-v", f"{binary}:/g9-server:ro", "-v", f"{MODEL}:/data/{MODEL.name}:ro",
            IMAGE, "/g9-server", f"/data/{MODEL.name}", "--ctx", "16384",
            "--host", "127.0.0.1", "--port", "18242"]


def request(name, path, payload=None):
    call = ["docker", "exec"]
    if payload is not None:
        call.append("-i")
    call += [name, "python3", "-B", "-c", HTTP, path]
    return json.loads(subprocess.check_output(call, stderr=subprocess.PIPE,
        input=json.dumps(payload).encode() if payload is not None else None, timeout=610 if payload else 12))


@contextmanager
def server(label, binary, switch, out):
    name = f"pr92-{out.name}-{label}"
    cmd = command(name, binary, switch)
    (out / f"{label}.cmd").write_text(shlex.join(cmd) + "\n")
    with (out / f"{label}.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            end = time.monotonic() + 600
            while time.monotonic() < end:
                require(proc.poll() is None, f"{label} exited during startup")
                try:
                    request(name, "/health")
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    time.sleep(1)
            else:
                raise RuntimeError(f"{label} startup timed out")
            yield name
        finally:
            if proc.poll() is None:
                subprocess.run(["docker", "stop", "-t", "15", name], capture_output=True, timeout=30, check=True)
            proc.wait(timeout=30)


def sample(out, label, binary, switch, text):
    replies = []
    with server(label, binary, switch, out) as name:
        request(name, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}],
                                              "max_tokens": 8, "temperature": 0})
        for i, (n, count) in enumerate(zip(SIZES, PROMPT_TOKENS, strict=True)):
            payload = {"messages": [{"role": "user", "content": text[i*1500:i*1500+n] +
                                    "\n\nWhat is this text about? Answer in three sentences."}],
                       "max_tokens": 96, "temperature": 0, "logprobs": True, "top_logprobs": 20}
            log = out / f"{label}.log"
            offset = log.stat().st_size
            reply = request(name, "/v1/chat/completions", payload)
            usage = reply["usage"]
            require(usage["prompt_tokens"] == count and usage["completion_tokens"] == 96
                    and reply["timings"]["cache_n"] == 0, f"{label} prompt {n}: wrong prompt, cache or token count")
            replies.append({"choices": reply["choices"], "usage": usage})
            (out / f"{label}.json").write_text(json.dumps(replies))
            with log.open("rb") as f:
                f.seek(offset)
                audit = AUDIT.findall(f.read().decode(errors="replace"))
            if switch:
                require({q for _, q, _ in audit} == {"iq3_s", "iq3_xxs"} and len({b for b, _, _ in audit}) == 10,
                        f"{label} prompt {n}: missing actual gate_up dispatch")
                require(all(int(d) == 0 for _, _, d in audit), f"{label} prompt {n}: nonexact same-input MMQ")
            else:
                require(not audit, f"{label} prompt {n}: unexpected MMQ")
    startup = (out / f"{label}.log").read_text(errors="replace")
    require(("gate_up 16, down 0" in startup) is bool(switch), f"{label}: unexpected expert MMQ mode")
    return replies


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, default=RESUME / "build/g9-server")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--archived-only", action="store_true")
    a = p.parse_args()
    archive = recorded()
    if a.archived_only:
        return
    pin(TEXT, "47f7f406f95680e13ceb8589e27fe894ff5c51905526d6c19b754f9d5436fd3d")
    pin(BASE, "920989b033588b943c712d9d0b01aeafed49ed80b5f50710674a079b9d372226")
    require(MODEL.stat().st_size == 11425259648, "Inkling model has wrong size")
    if a.dry_run:
        for label, binary, switch in (("base", BASE, 0), ("fixed", a.candidate, 1)):
            print(shlex.join(command(f"pr92-JOB-{label}", binary, switch)))
        print(f"candidate executable ready: {a.candidate.is_file()}")
        return
    job = os.getenv("GPUQ_JOB", "")
    require(os.getenv("GPUQ_GPU") == "1" and os.getenv("ROCR_VISIBLE_DEVICES") == UUID
            and os.getenv("GPUQ_CHECK") != "1" and re.fullmatch(r"\d{8}-\d{6}-\d{6}", job), "requires GPU1 gpuq")
    require(a.candidate.is_file() and (a.candidate.parent / "built").is_file(), "missing build receipt")
    out = RESUME / job
    out.mkdir()
    with a.candidate.open("rb") as f:
        (out / "candidate.sha256").write_text(file_digest(f, "sha256").hexdigest() + "\n")
    try:
        text = TEXT.read_text(errors="replace")
        base = sample(out, "base", BASE, 0, text)
        fixed = sample(out, "fixed", a.candidate, 1, text)
        rows = []
        for n, saved, current, new in zip(SIZES, archive["0"], base, fixed, strict=True):
            row = compare(current, new)
            row.update(chars=n, archived_baseline_same_tokens=compare(saved, current)["same_tokens"])
            rows.append(row)
        (out / "quality.json").write_text(json.dumps(rows, indent=2) + "\n")
        for row in rows:
            require(row["rows"] == 96 and row["kld"] <= BAR and row["same_tokens"]
                    and row["same_message"] and row["same_finish"], f"quality mismatch: {row}")
        summary = "PASS IQ3 MMQ exact same-input tensors, seven greedy replies and KLD <= 1e-4"
    except Exception as exc:
        summary = "FAIL " + str(exc)
    (out / "SUMMARY.txt").write_text(summary + "\n")
    print(summary)
    return int(summary.startswith("FAIL"))


if __name__ == "__main__":
    raise SystemExit(main())
