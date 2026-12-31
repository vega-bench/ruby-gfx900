#!/usr/bin/env python3
"""One-card #96 correctness only. No times are used for the verdict."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import card

TREE = card.HERE.parent.parent.resolve()
IMAGE = "sha256:6a66e77deaf8ae691e9cd066a9c61ef205abaff2f6646febf6da954fa825b847"
ADAPTERS = Path("/mnt/models/adapters")
PEFT = ADAPTERS / "qwen4-omp"
Q4_GGUF = ADAPTERS / "qwen4-pi.gguf"
DENSE_GGUF = ADAPTERS / "qwen38-27b-super/Qwen3.8-27B-super-adapter-lora-F16.gguf"
DENSE = card.LLMS / "qwen27b/models/ud/Qwen3.8-27B-UD-Q4_K_M.gguf"
PINS = {
    PEFT / "adapter_config.json": "358862b933b65eff968501beeb2a38cc9f471dff0e85ec67c8c86229d3420789",
    PEFT / "adapter_model.safetensors": "28fadd7f40b6124c418b4555679c7167cf7c07521f4f6b9bb7c33ab5b22428f7",
    Q4_GGUF: "8e50fb3f34c039f465bd55cbd133ed3c890ac6f2b2f543c820e46f5c0af49c38",
    DENSE_GGUF: "90dc73d4f67fa2e8fc66d501e4278313eacec460f36ec7225ff64a420ffe5ab4",
}
PROMPT = (
    "Read this example of a plain Python function. Explain the invariant for its cache, then "
    "write a small test for the empty case and the first replacement at capacity. State why "
    "looking up a present entry should not change the number of keys. Use prose followed by "
    "a code block. The cache evicts the least recently used item once the limit is reached. "
    "Its clock is monotone and its entries store the key and the value."
)
CHECK_N = re.compile(r"check-n: 0 of ([1-9]\d*) columns differ.*-> PASS")
HASH = re.compile(r"decode logits: ([1-9]\d*) rows, hash ([0-9a-f]{16})")
DISPATCH = re.compile(r"lora: (\d+) requested, (\d+) active, (\d+) merged and (\d+) beside targets")
CARDS = {"0": "GPU-d65a81017330f0ed", "1": "GPU-3b1220e17337ec1b"}


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


class Build(card.Build):
    def __init__(self):
        self.tree, self.image, self.fake = TREE, IMAGE, None
        self.programs = {name: TREE / "build/bin" / name for name in ("g9-server", "g9-gen")}


def preflight(model_type, build):
    need((TREE / "build/.complete").is_file(), "complete the buildq CPU checks first")
    entries = dict(tuple(reversed(line.split())) for line in (TREE / "build/pr96.sha256").read_text().splitlines())
    for name, path in build.programs.items():
        need(card.sha256(path) == entries.get(f"build/bin/{name}"), f"unsealed {name}")
    need(subprocess.check_output(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"],
                                 text=True, timeout=15).strip() == IMAGE, "missing local image")
    if model_type == "q4":
        model = card.MODEL["q4"]
        memo = json.loads((card.LLMS / "ruby-card-tests/out/sha256.json").read_text())
        for path in (model, Path(str(model).replace("-00001-", "-00002-"))):
            st = path.stat()
            key = f"{path} {st.st_ino} {st.st_size} {st.st_mtime_ns} {st.st_ctime_ns}"
            need(memo.get(key) == card.SHA[path.name], f"Q4 model seal changed: {path}")
        files = [PEFT / "adapter_config.json", PEFT / "adapter_model.safetensors", Q4_GGUF]
        first, second, scale = PEFT, Q4_GGUF, "0.5"
    else:
        model = DENSE
        st = model.stat()
        need((st.st_size, st.st_ino, int(st.st_mtime), int(st.st_ctime)) ==
             (16564259744, 34086146, 1796819138, 1796920778), "27B model file seal changed")
        files = [DENSE_GGUF]
        first, second, scale = DENSE_GGUF, DENSE_GGUF, "0.375"
    for path in files:
        need(card.sha256(path) == PINS[path], f"adapter SHA-256 changed: {path}")
    return model, first, second, scale


def used(log, model_type, active):
    line = DISPATCH.search(log)
    need(line is not None, "adapter activation receipt missing")
    requested, applied, merged, beside = map(int, line.groups())
    need(applied == active and requested >= active and
         ((merged > 0 and beside == 0) if model_type == "q4" else beside > 0),
         f"wrong adapter plan: {line[0]}")
    return [requested, applied, merged, beside]


def live(model_type, build, fixture):
    gpu = os.environ.get("GPUQ_GPU")
    need(gpu in CARDS and os.environ.get("GPUQ_JOB") and os.environ.get("ROCR_VISIBLE_DEVICES") == CARDS[gpu],
         "run through gpuq on a single matching card")
    model, first, second, scale = fixture
    out = card.new_out(f"pr96-{model_type}")
    results = {}
    common = {"G9_FAST": "0", "G9_LOGIT_HASH": "1", "G9_LOOKUP": "0", "G9_NGRAM": "0"}
    gen_args = [model, "-p", PROMPT, "--temp", 0, "--ctx", 4096, "--mtp", 0]
    first, second = str(first), str(second)
    stack_args = ["--lora", first, "--lora-scaled", second, scale]
    try:
        def check(label, flags=(), env=None, active=None):
            rc, stdout, stderr, _ = build.run("g9-gen", [*gen_args, "--check-n", *flags],
                                             {**common, **(env or {})}, out, label, 420, mounts=[ADAPTERS])
            log = stdout + stderr
            n, h = CHECK_N.search(log), HASH.search(log)
            need(rc == 0 and n and int(n[1]) >= 49 and h and int(h[1]) >= 40,
                 f"{label}: no full exact check-n receipt, see {out}")
            plan = used(log, model_type, active) if active else None
            results[label] = {"columns": int(n[1]), "rows": int(h[1]), "hash": h[2], "plan": plan}
            return h[2]

        plain = check("base")
        zero = check("zero", ["--lora-scaled", first, 0, "--lora-scaled", second, 0])
        need(zero == plain, "zero-scale stack changed decode logits")
        one = check("one", ["--lora", first], active=1)
        two = check("two", stack_args, active=2)
        env_two = check("env-two", env={"G9_LORA": f"{first},{second}:{scale}"}, active=2)
        need(plain != one and one != two and two == env_two, "missing second contribution or CLI/env mismatch")
        rc, stdout, stderr, _ = build.run("g9-gen", [*gen_args, "--check-pf", *stack_args],
                                         common, out, "stack-prefill", 420, mounts=[ADAPTERS])
        need(rc == 0 and re.search(r"check-pf: .*-> PASS", stdout + stderr), "active-stack prefill gate failed")
        results["stack-prefill"] = {"plan": used(stdout + stderr, model_type, 2)}

        rc, stdout, stderr, _ = build.run("g9-server", [model, "--lora", first],
                                         {"G9_ADAPTER": second}, out, "mixed-options", 45, mounts=[ADAPTERS])
        need(rc == 1 and "cannot combine --adapter/G9_ADAPTER with --lora/G9_LORA" in stdout + stderr,
             "mixed legacy and new options did not fail before loading")

        with card.Server(build, out, "stack-server", model,
                         ["--ctx", 4096, "--slots", 1, "--mtp", 0, *stack_args],
                         common, observe=False, mounts=[ADAPTERS]) as server:
            a = server.chat(PROMPT, 24, temperature=0, seed=96)
            b = server.chat(PROMPT, 24, temperature=0, seed=96)
            need(card.said(a) and card.said(a) == card.said(b) and
                 b.get("usage", {}).get("completion_tokens", 0) > 0, "warm stacked reply changed")
            results["stack-server"] = {"plan": used(server.text(), model_type, 2),
                                       "reply": card.said(b), "cache_n": b.get("timings", {}).get("cache_n")}
        (out / "result.json").write_text(json.dumps({"verdict": "PASS", "checks": results}, indent=2))
        print(f"PASS #96 {model_type} correctness, see {out / 'result.json'}")
    except Exception as e:
        (out / "result.json").write_text(json.dumps({"verdict": "FAIL", "error": str(e), "checks": results}, indent=2))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("q4", "27b"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    build = Build()
    fixture = preflight(args.model, build)
    if args.dry_run:
        print(f"PASS prep #96 {args.model}; sealed candidate and local fixtures. No server or card started.")
        return
    live(args.model, build, fixture)


if __name__ == "__main__":
    need(sys.dont_write_bytecode, "use python3 -B")
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
