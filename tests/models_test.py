#!/usr/bin/env python3
"""Checks for Ruby's model management (`ruby pull`, `ruby list`, `ruby serve`). One "PASS|FAIL NAME DETAIL" line a check.

  tests/models_test.py [--image IMAGE | --build-dir DIR] [--out DIR] [--no-gpu] [--only plan,add,pull,router_ports,router_body,router,gpu]

  plan    `ruby pull --dry-run` for every model on 1x16, 1x32, 2x16, 2x32 (and a mixed 32+16 pair) and on 3, 4 and 8
          16 GB cards: the quant, layout, context and server command picked; --quant / --ctx overrides; machines nothing
          fits; the manifest's sizes and sha256
  add     `ruby add` of each family: the layout, drafter and KV cache of the command, and what `ruby serve` starts
  pull    downloads from tests/fake_hf.py (never Hugging Face): resume after a dropped connection, sha256, the token
          not sent past a redirect to another host, a second pull downloads nothing, a bad sha256, --offline, a
          different file of the same name, the registry
  router_ports  port allocation checks without a backend or container
  router_body  in-memory HTTP request checks, no container or model
  router  `ruby serve` with tests/fake_g9_server.py backends (no GPU): placement on the cards, two models loaded
          together, least-recently-used unloading of only what is needed, a busy model never unloaded mid-stream,
          streaming, merged /v1/models, API key, unknown model, a model that fails to load, a split model, unload
  gpu     `ruby serve` with real g9-servers (Qwen3.8-27B UD-IQ3_XXS and Inkling GSQ-RCO IQ3_S at 8K context, files from
          tests/models.conf's folders): both loaded together on one card, replies and a stream from each, unload;
          then with 20 GB planned a card, switching between them unloads the other

--image: run ruby (and the router's backends) in IMAGE, as the release gate does. --build-dir (default build): the
scripts of this tree in the rocm-gfx906:latest container, g9-server from DIR/bin. Run the gpu part through gpuq on one
GPU. Nothing is ever downloaded from the internet.
"""
import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

T = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(T)
A = None
FAILS = 0
DOCKER_GPU = ["--device=/dev/kfd", "--device=/dev/dri", "--group-add", "video", "--security-opt", "seccomp=unconfined",
              "--ipc=host", "--ulimit", "core=0"]


def res(ok, name, detail=""):
    global FAILS
    FAILS += not ok
    print("%s M.%s %s" % ("PASS" if ok else "FAIL", name, " ".join(str(detail).split())[:300]), flush=True)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def render_gid():
    try:
        for line in open("/etc/group"):
            f = line.split(":")
            if f[0] == "render":
                return f[2]
    except OSError:
        pass
    return None


def ruby_cmd(args, env=None, mounts=(), name=None, detach=False, gpu=False):
    """argv that runs `ruby ARGS`: the tree's script (in the rocm-gfx906 container when it needs a GPU), or the image."""
    env = env or {}
    if not A.image and not gpu:
        return [sys.executable, os.path.join(ROOT, "scripts", "ruby.py")] + args
    d = ["docker", "run", "--network", "host", "-e", "HOME=/tmp", "--user", "%d:%d" % (os.getuid(), os.getgid())]
    d += ["-d", "--name", name] if detach else ["--rm"]
    if gpu:
        d += DOCKER_GPU
        g = render_gid()
        if g:
            d += ["--group-add", g]
    for m in set(mounts) | {T}:
        d += ["-v", "%s:%s" % (m, m)]
    for k, v in env.items():
        d += ["-e", "%s=%s" % (k, v)]
    if A.image:
        return d + [A.image] + args
    return d + ["-v", "%s:%s:ro" % (ROOT, ROOT), "rocm-gfx906:latest", "python3", os.path.join(ROOT, "scripts", "ruby.py")] + args


def run_ruby(args, env=None, mounts=()):
    e = dict(os.environ)
    e.update(env or {})
    cmd = ruby_cmd(args, env, mounts)
    r = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=600)
    return r.returncode, r.stdout + r.stderr


def http(method, url, body=None, headers=None, timeout=900):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=h), timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)


def jget(s):
    try:
        return json.loads(s)
    except ValueError:
        return {}


# -------------------------------------------------------------------------------------------------------------- plan

PLANS = [   # model, --vram, expected quant (None: does not fit), layout, context line, must be in the docker command
    ("qwen4", "16", None, None, None, None),
    ("qwen4", "32", "UD-Q4_K_XL", "one card", "context: 131072", ["CTX=131072", "MMPROJ=mmproj-Qwen4-35B-A3B-BF16.gguf"]),
    ("qwen4", "16,16", "UD-Q4_K_XL", "row split across cards 0,1", "context: 196608", ["CTX=196608", "G9_RSPLIT=0,1", "G9_KV_HOST=1"]),
    ("qwen4", "3x16", "UD-Q4_K_XL", "layer split across cards 0,1,2", "context: 196608", ["G9_SPLIT=0,1,2"]),
    ("qwen4", "4x16", "UD-Q4_K_XL", "2 copies, each a row split", "context: 196608", ["G9_CARDS='0,1;2,3'", "G9_KV_HOST=1"]),
    ("qwen4", "8x16", "UD-Q4_K_XL", "4 copies, each a row split", "context: 196608", ["G9_CARDS='0,1;2,3;4,5;6,7'", "G9_KV_HOST=1"]),
    ("qwen4", "4x32", "UD-Q4_K_XL", "one card", "context: 131072", ["CTX=131072"]),
    ("qwen4", "32,32", "UD-Q4_K_XL", "one card", "context: 131072", ["CTX=131072"]),
    ("qwen4", "32,16", "UD-Q4_K_XL", "one card", "context: 131072", ["CTX=131072"]),
    ("qwen3.8-27b", "16", "UD-IQ3_XXS", "one card", "context: up to 32768", ["KV=q8_0", "MMPROJ=mmproj-Qwen3.8-27B-BF16.gguf"]),
    ("qwen3.8-27b", "32", "UD-IQ3_XXS", "one card", "context: 131072", ["CTX=131072"]),
    ("qwen3.8-27b", "16,16", "UD-IQ3_XXS", "one card", "context: up to 32768", ["KV=q8_0"]),
    ("qwen3.8-27b", "4x16", "UD-IQ3_XXS", "one card", "context: up to 32768", ["KV=q8_0"]),
    ("qwen3.8-27b", "32,32", "UD-IQ3_XXS", "one card", "context: 131072", ["CTX=131072"]),
    ("inkling", "16", "GSQ-RCO-IQ3_S", "one card", "context: up to 32768", ["MODEL=Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", "MTP=0"]),
    ("inkling", "32", "UD-Q4_K_XL", "one card", "context: 131072", ["MODEL=Inkling-2-Mini-UD-Q4_K_XL.gguf", "CTX=131072"]),
    ("inkling", "16,16", "GSQ-RCO-IQ3_S", "one card", "context: up to 32768", []),
    ("inkling", "32,32", "UD-Q4_K_XL", "one card", "context: 131072", []),
    ("glimmer", "16", None, None, None, None),
    ("glimmer", "32", "UD-Q4_K_XL", "one card", "context: 196608", ["MMPROJ=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"]),
    ("glimmer", "16,16", "UD-Q4_K_XL", "tensor split across cards 0,1", "context: 196608",
     ["G9_TSPLIT=0,1", "ARGS='--dflash-file /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'"]),
    ("glimmer", "3x16", "UD-Q4_K_XL", "tensor split across cards 0,1 ", "context: 196608", ["G9_TSPLIT=0,1"]),
    ("glimmer", "4x16", "UD-Q4_K_XL", "2 copies, each a tensor split", "context: 196608", ["G9_CARDS='0,1;2,3'"]),
    ("nemochonk", "16", None, None, None, None),
    ("nemochonk", "32,16", "UD-Q4_K_XL", "row split across cards 0,1", "context: 65536", ["G9_RSPLIT=0,1"]),
    ("nemochonk", "16,16", "UD-Q4_K_XL", "row split across cards 0,1", "context: 65536", ["G9_RSPLIT=0,1", "G9_KV=rotor4"]),
    ("nemochonk", "4x16", "UD-Q4_K_XL", "row split across cards 0,1,2,3", "context: 196608", ["G9_RSPLIT=0,1,2,3", "G9_KV=rotor4"]),
    ("nemochonk", "8x16", "UD-Q4_K_XL", "2 copies, each a row split", "context: 196608", ["G9_CARDS='0,1,2,3;4,5,6,7'"]),
    ("qwen3-embedding", "16", "Q8_0", "one card", "context: 8192", []),
    ("qwen3-reranker", "32,32", "Q8_0", "one card", "context: 8192", []),
]


def check_plan(tmp):
    empty = os.path.join(tmp, "plan-empty")
    os.makedirs(empty, exist_ok=True)
    base = ["--models-dir", empty, "--registry", os.path.join(empty, "r.json")]
    for model, vram, quant, layout, ctx, cmd in PLANS:
        n = "plan.%s.%s" % (model, vram.replace(",", "+"))
        rc, out = run_ruby(["pull", model, "--dry-run", "--vram", vram] + base, mounts=[tmp])
        if quant is None:
            res(rc != 0 and "does not fit" in out, n, "refused: " + out.strip().splitlines()[-1] if out.strip() else "rc %d" % rc)
            continue
        miss = [s for s in ["Model: ", quant, layout, ctx, "dry run", "ghcr.io/vega-bench/ruby-gfx900:latest"] + ["-e " + c for c in cmd] if s not in out]
        miss += [s for s in ["ruby-gfx906", "G9_SPLIT= "] if s in out]      # upstream's image; an empty variable in the command
        res(rc == 0 and not miss, n, ("%s, %s" % (quant, layout)) if not miss else "missing %s (rc %d): %s" % (miss, rc, out[-400:]))
    rc, out = run_ruby(["pull", "embed", "-n", "--vram", "32", "--ctx", "4096"] + base, mounts=[tmp])
    res(rc == 0 and "g9-server --embed /models/Qwen3-Embedding-0.6B-Q8_0.gguf --host 0.0.0.0 --port 8080 --embed-ctx 4096" in out
        and "--alias" not in out and "MTP" not in out, "plan.embed-command", "g9-server --embed ... --embed-ctx 4096, no chat flags")
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "32", "--quant", "UD-IQ2_M"] + base, mounts=[tmp])
    res(rc == 0 and "UD-IQ2_M" in out and "one card" in out, "plan.quant-override", out.splitlines()[1] if rc == 0 else out[-300:])
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "16,16", "--quant", "UD-IQ4_XS"] + base, mounts=[tmp])
    res(rc == 0 and "row split" in out and "G9_SPLIT" not in out, "plan.quant-override-split", "UD-IQ4_XS (too big for one 16 GB card) splits" if rc == 0 else out[-300:])
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "32"] + base, mounts=[tmp])
    res(rc == 0 and "mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" in out and "[MTP head]" in out and "MTP=auto" in out,
        "plan.mtp-head", "the separate MTP head is planned and MTP=auto is used" if rc == 0 else out[-300:])
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "32", "--ctx", "2000000"] + base, mounts=[tmp])
    res(rc != 0 and "does not fit" in out, "plan.ctx-too-big", out.strip().splitlines()[-1] if out.strip() else "")
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "16,16", "--ctx", "2000000"] + base, mounts=[tmp])
    res(rc != 0 and "does not fit" in out, "plan.ctx-too-big-split", out.strip().splitlines()[-1] if out.strip() else "")
    rc, out = run_ruby(["pull", "qwen4", "-n", "--vram", "16,16", "--kv", "rotor4"] + base, mounts=[tmp])
    res(rc != 0 and "rotor4 is for" in out, "plan.rotor4-refused", out.strip()[-120:])
    rc, out = run_ruby(["pull", "glimmer", "-n", "--vram", "16,16", "--no-mtp-head", "--kv", "rotor4"] + base, mounts=[tmp])
    res(rc == 0 and "--dflash-file" not in out and "-e G9_GL_KV=rotor4" in out and "KV=q8_0" not in out, "plan.glimmer-no-drafter",
        "no drafter, G9_GL_KV=rotor4" if rc == 0 else out[-300:])
    man = json.load(open(os.path.join(ROOT, "models", "manifest.json")))
    bad = [f["path"] for m in man["models"].values() for f in
           [f for q in m["quants"].values() for f in q["files"]] + [m[k] for k in ("mmproj", "mtp_head", "dflash") if k in m]
           if not (re.fullmatch("[0-9a-f]{64}", f["sha256"]) and f["size"] > 1e8)]
    bad += [m["title"] for m in man["models"].values() if not re.fullmatch("[0-9a-f]{40}", m["revision"])]
    res(not bad, "plan.manifest", "sizes, sha256 and pinned revisions" if not bad else bad)
    rc, out = run_ruby(["pull", "inkling", "-n", "--vram", "8"] + base, mounts=[tmp])
    res(rc != 0 and "16 or 32 GB" in out, "plan.small-card", out.strip().splitlines()[-1] if out.strip() else "")
    rc, out = run_ruby(["pull", "nosuchmodel", "-n", "--vram", "32"] + base, mounts=[tmp])
    res(rc != 0 and "unknown model" in out, "plan.unknown-model", out.strip()[-120:])
    rc, out = run_ruby(["pull", "Qwen4-35B-A3B", "-n", "--vram", "32"] + base, mounts=[tmp])
    res(rc == 0 and "UD-Q4_K_XL" in out, "plan.alias", "the title resolves")
    rc, out = run_ruby(["list", "--vram", "32,32"] + base, mounts=[tmp])
    res(rc == 0 and "ruby pull would pick" in out and "qwen4" in out, "list.empty", "lists the picks")
    res(not os.path.exists(os.path.join(empty, "r.json")) and not os.listdir(empty), "plan.writes-nothing", "dry runs wrote no files")
    # detection on this machine (sysfs; the image sees /sys too)
    rc, out = run_ruby(["list"] + base, mounts=[tmp])
    res(rc == 0 and "GPUs:" in out, "detect", [l for l in out.splitlines() if l.startswith("GPUs")][:1])


# --------------------------------------------------------------------------------------------------------------- add

ADDS = [   # ruby add arguments after the name, in the Docker command, not in it, what ruby serve's backend gets
    (["Muse-Glimmer-FT.gguf", "--vram", "16,16", "--draft", "dflash-x.gguf"], ["-e G9_TSPLIT=0,1", "--dflash-file /models/dflash-x.gguf"],
     ["G9_SPLIT", "G9_CARDS"], {"G9_TSPLIT": "0,1", "G9_SPLIT": ""}),
    (["ft.gguf", "--arch", "glimmer", "--vram", "32"], ["-e MODEL=ft.gguf"], ["SPLIT", "G9_CARDS"], {}),
    (["ft.gguf", "--arch", "glimmer", "--cards", "4"], ["-e G9_CARDS='0,1;2,3'"], ["SPLIT"], {"G9_TSPLIT": "0,1", "G9_SPLIT": ""}),
    (["NemoChonk-FT.gguf", "--vram", "4x16"], ["-e G9_RSPLIT=0,1,2,3", "-e G9_KV=rotor4", "--ulimit memlock=-1"], ["G9_SPLIT"],
     {"G9_RSPLIT": "0,1", "G9_SPLIT": "", "G9_KV": "rotor4"}),
    (["ft.gguf", "--arch", "nemochonk", "--split", "--kv", "q8_0"], ["-e G9_RSPLIT=0,1", "-e G9_KV=q8_0"], ["-e KV="],
     {"G9_RSPLIT": "0,1", "G9_SPLIT": "", "G9_KV": "q8_0"}),
    (["ft.gguf", "--arch", "nemochonk", "--vram", "16"], ["-e G9_KV=rotor4"], ["SPLIT"], {"G9_KV": "rotor4"}),
    (["ft.gguf", "--arch", "qwen4", "--cards", "2", "--ctx", "65536"], ["-e G9_RSPLIT=0,1", "-e G9_KV_HOST=1"], ["G9_SPLIT"],
     {"G9_RSPLIT": "0,1", "G9_KV_HOST": "1", "G9_SPLIT": ""}),
    (["ft.gguf", "--arch", "qwen4", "--split"], ["-e G9_SPLIT=1,0"], ["RSPLIT"], {"G9_SPLIT": "1,0"}),
    (["ft.gguf", "--split", "--env", "G9_TSPLIT=0,1"], ["-e G9_TSPLIT=0,1"], ["G9_SPLIT"], {"G9_TSPLIT": "0,1", "G9_SPLIT": ""}),
    (["ft.gguf", "--cards", "3"], ["-e G9_SPLIT=0,1,2"], ["RSPLIT"], {"G9_SPLIT": "1,0"}),
    (["ft.gguf"], ["-e MODEL=ft.gguf"], ["SPLIT", "G9_CARDS"], {}),
]


def check_add(tmp):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        import ruby
    finally:
        sys.path.pop(0)
    mdir = os.path.join(tmp, "add")
    os.makedirs(mdir, exist_ok=True)
    for f in ("Muse-Glimmer-FT.gguf", "NemoChonk-FT.gguf", "ft.gguf", "dflash-x.gguf"):
        open(os.path.join(mdir, f), "wb").write(b"GGUF")
    reg = os.path.join(mdir, "ruby-models.json")
    for args, want, no, env in ADDS:
        n = "add." + "_".join(x.lstrip("-") for x in args if not x.endswith(".gguf")).replace(",", "+") + "." + args[0][:4].lower()
        rc, out = run_ruby(["add", "x"] + args + ["--models-dir", mdir], mounts=[tmp])
        cmd = out.split("Server (native")[0]
        e = jget(open(reg).read()).get("models", {}).get("x", {}) if rc == 0 else {}
        got = ruby.server_args(e, mdir)[1] if e else None
        miss = [s for s in want if s not in cmd] + ["not " + s for s in no if s in cmd]
        cards = 2 if e.get("split") else 1           # the router: two cards for a split entry, one for any other
        over = [v for k, v in (got or {}).items() if k in ruby.SPLITS.values() and v.count(",") >= cards]
        res(rc == 0 and not miss and got == env and not over, n, "%s" % got if not miss else "missing %s: %s" % (miss, out[-300:]))
    for args in (["ft.gguf", "--arch", "glimmer", "--cards", "3"], ["ft.gguf", "--arch", "inkling", "--cards", "2"], ["ft.gguf", "--kv", "rotor4"],
                 ["ft.gguf", "--arch", "glimmer", "--draft", "none.gguf"]):
        rc, out = run_ruby(["add", "y"] + args + ["--models-dir", mdir], mounts=[tmp])
        res(rc != 0 and out.startswith("ruby: "), "add.refused." + "_".join(x.lstrip("-") for x in args[1:]), out.strip()[-160:])
    # a wide pull: the command uses every card, the entry ruby serve reads only two; both fit the router's estimate
    man = ruby.load_manifest()
    for model, v in (("qwen4", "2x16"), ("qwen4", "3x16"), ("qwen4", "4x16"), ("glimmer", "8x16"), ("nemochonk", "2x16"), ("nemochonk", "4x16")):
        cards = [{"index": i, "vram": 17163091968} for i in range(int(v[0]))]      # what an MI25 reports
        e = ruby.registry_entry(ruby.plan_pull(man, model, cards))
        env = ruby.server_args(e, mdir)[1]
        res(e["split"] and "G9_CARDS" not in env and all(x.count(",") == 1 for k, x in env.items() if k in ruby.SPLITS.values() and x)
            and ruby.entry_fit(e, cards) == "split, 2 cards" and bool(e.get("wide")) == (v != "2x16"), "add.serve.%s.%s" % (model, v), env)


# -------------------------------------------------------------------------------------------------------------- pull

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_pull(tmp):
    hub = os.path.join(tmp, "hub")
    repo = os.path.join(hub, "test", "Tiny-GGUF")
    os.makedirs(os.path.join(repo, "Q4"), exist_ok=True)
    files = {"Q4/Tiny-Q4-00001-of-00002.gguf": 3_000_000, "Q4/Tiny-Q4-00002-of-00002.gguf": 1_000_000, "mmproj-F16.gguf": 200_000,
             "Tiny-Bad.gguf": 500_000, "mtp-Tiny-1207-Q8_0.gguf": 300_000}
    for p, n in files.items():
        with open(os.path.join(repo, p), "wb") as f:
            f.write(os.urandom(n))
    ent = lambda p, **k: dict({"path": p, "size": files[p], "sha256": sha(os.path.join(repo, p))}, **k)
    vram = {"weights_gb": 1.0, "buffers_gb": 1.0, "kv_kib": 10}
    man = {"version": 1, "models": {"tiny": {
        "title": "Tiny", "aliases": ["tiny-1b"], "repo": "test/Tiny-GGUF", "revision": "abc123", "arch": "qwen4",
        "slots_max": 1, "mmproj": ent("mmproj-F16.gguf", name="mmproj-Tiny-F16.gguf"),
        "mtp_head": ent("mtp-Tiny-1207-Q8_0.gguf", why="test head"),
        "quants": {"Q4": {"speed": "fast", "vram": vram,
                          "files": [ent("Q4/Tiny-Q4-00001-of-00002.gguf"), ent("Q4/Tiny-Q4-00002-of-00002.gguf", host=True)]},
                   "BAD": {"vram": vram, "files": [dict(ent("Tiny-Bad.gguf"), sha256="0" * 64)]},
                   "MISSING": {"vram": vram, "files": [{"path": "Tiny-Missing.gguf", "size": 10, "sha256": "0" * 64}]}},
        "tiers": {t: {"quant": "Q4", "ctx": 4096, "why": "test"} for t in ["2x32", "1x32", "2x16", "1x16"]}}}}
    mpath = os.path.join(tmp, "manifest-test.json")
    json.dump(man, open(mpath, "w"))
    port = free_port()
    hlog = os.path.join(tmp, "hub.log")
    hub_p = subprocess.Popen([sys.executable, os.path.join(T, "fake_hf.py"), hub, str(port), hlog, "--cut", "1000000",
                              "--redirect", "localhost"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        mdir = os.path.join(tmp, "pulled")
        reg = os.path.join(mdir, "ruby-models.json")
        env = {"RUBY_MANIFEST": mpath, "RUBY_HF_ENDPOINT": "http://127.0.0.1:%d" % port, "HF_TOKEN": "test-token-123"}
        base = ["--models-dir", mdir, "--vram", "32"]
        rc, out = run_ruby(["pull", "tiny", "--dry-run"] + base, env, [tmp])
        res(rc == 0 and out.count("to download") == 4 and "[MTP head]" in out and not os.path.exists(mdir), "pull.dry-run",
            "4 files to download (with the MTP head), nothing written")
        rc, out = run_ruby(["pull", "tiny", "--dry-run", "--no-mtp-head"] + base, env, [tmp])
        res(rc == 0 and out.count("to download") == 3 and "mtp-Tiny" not in out and "--no-mtp-head" in out, "pull.no-mtp-head",
            "3 files, the head skipped")
        rc, out = run_ruby(["pull", "tiny"] + base, env, [tmp])
        ok = rc == 0 and all(os.path.isfile(os.path.join(mdir, n)) for n in
                             ["Tiny-Q4-00001-of-00002.gguf", "Tiny-Q4-00002-of-00002.gguf", "mmproj-Tiny-F16.gguf",
                              "mtp-Tiny-1207-Q8_0.gguf"])
        same = ok and sha(os.path.join(mdir, "Tiny-Q4-00001-of-00002.gguf")) == man["models"]["tiny"]["quants"]["Q4"]["files"][0]["sha256"]             and sha(os.path.join(mdir, "mtp-Tiny-1207-Q8_0.gguf")) == man["models"]["tiny"]["mtp_head"]["sha256"]
        res(ok and same, "pull.download", "4 files (MTP head in the model's folder), sha256 equal" if ok and same else "rc %d: %s" % (rc, out[-500:]))
        log = [json.loads(l) for l in open(hlog)]
        ranges = [l for l in log if l["range"]]
        res(len(ranges) >= 2 and "resuming" in out, "pull.resume", "%d ranged requests after the cut connections" % len(ranges))
        res(all(l["auth"] for l in log if "/resolve/" in l["path"]) and not any(l["auth"] for l in log if l["path"].startswith("/cdn/")),
            "pull.token-not-redirected", "token sent to the hub, not to the redirect host")
        r = jget(open(reg).read()) if os.path.exists(reg) else {}
        e = r.get("models", {}).get("tiny", {})
        res(e.get("file") == "Tiny-Q4-00001-of-00002.gguf" and e.get("mmproj") == "mmproj-Tiny-F16.gguf" and e.get("ctx") == 4096
            and e.get("mtp_head") == "mtp-Tiny-1207-Q8_0.gguf" and "mtp-Tiny-1207-Q8_0.gguf" in r.get("verified", {}),
            "pull.registry", json.dumps(e)[:200])
        res("-e MODEL=Tiny-Q4-00001-of-00002.gguf" in out and "-e MTP=auto" in out and "--mtp auto" in out and "g9-server" in out
            and "ruby serve" in out, "pull.command", "prints the server command (MTP auto with the head file)")
        n0 = len(log)
        rc, out = run_ruby(["pull", "tiny"] + base, env, [tmp])
        n1 = len(open(hlog).readlines())
        res(rc == 0 and n1 == n0, "pull.again", "no requests the second time" if n1 == n0 else "%d new requests" % (n1 - n0))
        rc, out = run_ruby(["pull", "tiny", "--quant", "BAD", "--name", "bad"] + base, env, [tmp])
        r = jget(open(reg).read())
        res(rc != 0 and "sha256" in out and os.path.exists(os.path.join(mdir, "Tiny-Bad.gguf.bad")) and
            not os.path.exists(os.path.join(mdir, "Tiny-Bad.gguf")) and "bad" not in r["models"], "pull.bad-sha256",
            out.strip().splitlines()[-1] if out.strip() else "")
        n0 = len(open(hlog).readlines())
        rc, out = run_ruby(["pull", "tiny", "--quant", "MISSING", "--offline", "--name", "m"] + base, env, [tmp])
        res(rc != 0 and "--offline" in out and len(open(hlog).readlines()) == n0, "pull.offline", "refused, no requests")
        mdir2 = os.path.join(tmp, "pulled2")
        os.makedirs(mdir2)
        with open(os.path.join(mdir2, "Tiny-Q4-00001-of-00002.gguf"), "wb") as f:
            f.write(b"not the right file")
        rc, out = run_ruby(["pull", "tiny", "--models-dir", mdir2, "--vram", "32"], env, [tmp])
        res(rc != 0 and "not the expected file" in out and open(os.path.join(mdir2, "Tiny-Q4-00001-of-00002.gguf"), "rb").read() == b"not the right file",
            "pull.keeps-other-file", "a different file of the same name is left alone")
        rc, out = run_ruby(["list", "--models-dir", mdir, "--vram", "32"], env, [tmp])
        res(rc == 0 and "tiny" in out and " ok" in out, "list.pulled", [l for l in out.splitlines() if l.strip().startswith("tiny")][:1])
        rc, out = run_ruby(["add", "mine", "Tiny-Q4-00001-of-00002.gguf", "--ctx", "8192", "--models-dir", mdir], env, [tmp])
        r = jget(open(reg).read())
        res(rc == 0 and r["models"].get("mine", {}).get("ctx") == 8192, "add", "recorded a file of the user's")
        rc, out = run_ruby(["remove", "mine", "--models-dir", mdir], env, [tmp])
        res(rc == 0 and "mine" not in jget(open(reg).read())["models"], "remove", "forgotten, files kept")
    finally:
        hub_p.terminate()
        hub_p.wait()


# ------------------------------------------------------------------------------------------------------------ router

def router_ports(count):
    # --network host: a later backend may not listen for minutes. Keep all
    # its ports out of the kernel's automatic client range for the whole run.
    # A bound sentinel leases the aligned block to cooperating fixtures.
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        low, high = map(int, f.read().split())
    width = 16
    if not 1 <= count <= width - 2:
        raise ValueError("router fixture requires 1..14 backends")
    for base in range(10240, 65536, width):
        if base <= high and base + width - 1 >= low:
            continue
        guard = socket.socket()
        try:
            guard.bind(("127.0.0.1", base))
            for port in range(base + 1, base + count + 2):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
            return guard, base + 1, base + 2
        except OSError as exc:
            guard.close()
            if exc.errno != errno.EADDRINUSE:
                raise
    raise RuntimeError("no free router block outside the ephemeral port range")


class RouterRun:
    """ruby serve in the background (a process, or a container when it needs the GPU / the image)."""

    def __init__(self, tmp, reg, mdir, vram, env, gpu=False, server_bin=None, tag="r"):
        with open(reg) as f:
            models = set(json.load(f)["models"])
        self.guard, self.port, backend_port = router_ports(len(models))
        self.url = "http://127.0.0.1:%d" % self.port
        self.log = os.path.join(tmp, "router-%s.log" % tag)
        args = ["serve", "--registry", reg, "--models-dir", mdir, "--host", "127.0.0.1", "--port", str(self.port), "--vram", vram]
        if server_bin:
            args += ["--server-bin", server_bin]
        env = dict(env, RUBY_LOG_DIR=os.path.join(tmp, "backend-logs-" + tag), RUBY_BACKEND_PORT=str(backend_port))
        self.name = self.p = None
        try:
            self.start(args, env, tmp, mdir, gpu, tag, models)
        except Exception:
            self.guard.close()
            raise

    def start(self, args, env, tmp, mdir, gpu, tag, models):
        self.env_key = env.get("API_KEY")
        if gpu or A.image:
            self.name = "ruby-models-test-%s-%d" % (tag, os.getpid())
            mounts = [tmp, mdir] + list(env.pop("_MOUNTS", []))
            cmd = ruby_cmd(args, env, mounts, name=self.name, detach=True, gpu=gpu)
            subprocess.run(cmd, check=True, capture_output=True)
            self.p = None
        else:
            env.pop("_MOUNTS", None)
            e = dict(os.environ)
            e.update(env)
            self.p = subprocess.Popen(ruby_cmd(args), env=e, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        for _ in range(100):
            status, body = http("GET", self.url + "/health", timeout=2)
            health = jget(body) if status == 200 else None
            if (isinstance(health, dict) and health.get("status") == "ok"
                    and isinstance(health.get("models"), dict) and set(health["models"]) == models):
                return
            time.sleep(0.2)
        self.stop()
        raise RuntimeError("router %s did not become ready (last HTTP %s), see %s" % (tag, status, self.log))

    def text(self):
        if self.name and not getattr(self, "gone", False):
            r = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True)
            if r.returncode == 0:
                open(self.log, "w").write(r.stdout + r.stderr)
        return open(self.log).read() if os.path.exists(self.log) else ""

    def stop(self):
        try:
            self._stop()
        finally:
            self.guard.close()

    def _stop(self):
        if self.name:
            self.text()
            subprocess.run(["docker", "stop", "-t", "60", self.name], capture_output=True)
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            self.gone = True
        elif self.p:
            self.p.terminate()
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                self.p.kill()

    def chat(self, model, stream=False, key=None, max_tokens=16, prompt="Say hi."):
        b = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
             "temperature": 0, "stream": stream, "chat_template_kwargs": {"enable_thinking": False},
             "reasoning_effort": 0}    # thinking off (Qwen; Inkling's template reads reasoning_effort, 0 = least)
        return http("POST", self.url + "/v1/chat/completions", b, {"Authorization": "Bearer " + key} if key else None)

    def models(self):
        k = self.env_key
        return {d["id"]: d["ruby"] for d in jget(http("GET", self.url + "/v1/models", headers={"Authorization": "Bearer " + k} if k else None)[1]).get("data", [])}


def content(body):
    j = jget(body)
    try:
        return j["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def stream_text(body, reasoning=None):
    """the streamed answer text and whether [DONE] came; reasoning (a list) collects reasoning_content deltas."""
    out, done = [], False
    for line in body.splitlines():
        if line.startswith("data: "):
            if line[6:].strip() == "[DONE]":
                done = True
                continue
            d = jget(line[6:])
            for c in d.get("choices", []):
                out.append((c.get("delta") or {}).get("content") or "")
                if reasoning is not None:
                    reasoning.append((c.get("delta") or {}).get("reasoning_content") or "")
    return "".join(out), done


def check_router_ports(tmp):
    from unittest.mock import patch

    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        low, high = map(int, f.read().split())
    reg = os.path.join(tmp, "ports-reg.json")
    with open(reg, "w") as f:
        json.dump({"models": {"a": {}, "b": {}}}, f)
    health = (200, '{"status":"ok","models":{"a":"unloaded","b":"unloaded"}}')
    # Reproduce the original allocator returning an ephemeral base for both
    # host-network runs. Inspect the real launch arguments without starting them.
    with patch.object(A, "image", "fixture"), patch(__name__ + ".free_port", return_value=low), \
            patch(__name__ + ".http", return_value=health), patch.object(subprocess, "run") as run:
        ports = []
        runs = []
        try:
            for tag in ("first", "second"):
                r = RouterRun(tmp, reg, tmp, "20", {}, tag=tag)
                runs.append(r)
                cmd = run.call_args[0][0]
                start = int(next(x for x in cmd if x.startswith("RUBY_BACKEND_PORT=")).split("=")[1])
                ports.extend([r.port, start, start + 1])
            res(all(not low <= p <= high for p in ports), "router_ports.outside", ports)
            res(len(set(ports)) == 6, "router_ports.distinct", ports)
        finally:
            for r in runs:
                r.stop()
        res(all(r.guard.fileno() == -1 for r in runs), "router_ports.release")
        with patch(__name__ + ".http", return_value=(200, '{}')) as probe, patch.object(time, "sleep"):
            try:
                RouterRun(tmp, reg, tmp, "20", {}, tag="wrong")
            except RuntimeError as e:
                res("did not become ready" in str(e) and probe.call_count == 100, "router_ports.readiness")
            else:
                res(False, "router_ports.readiness", "accepted unrelated health response")


def check_router_body(tmp):
    import io
    from types import SimpleNamespace
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        from ruby_router import Handler
    finally:
        sys.path.pop(0)

    class Local(Handler):
        api_key = "test"
        max_body = 8
        router = SimpleNamespace(of_type=lambda kind: "test", typ=lambda name: "chat")

        def proxy(self, name, body):
            self.send_json(200, {"received": body.decode()})

        def log_message(self, *args):
            pass

    def check(name, headers, data, code, *, key=True, method="POST", unread=False, expect=False):
        auth = "Authorization: Bearer test\r\n" if key else ""
        wait = "Expect: 100-continue\r\n" if expect else ""
        head = f"{method} /v1/chat/completions HTTP/1.1\r\n{auth}{wait}{headers}\r\n\r\n"
        h = Local.__new__(Local)
        h.rfile = io.BytesIO((head + data).encode())
        h.wfile = io.BytesIO()
        h.close_connection = True
        h.handle_one_request()
        response = h.wfile.getvalue()
        if expect and code == 200:
            interim = b"HTTP/1.1 100 Continue\r\n\r\n"
            response = response[len(interim):] if response.startswith(interim) else b"missing interim response"
        ok = response.startswith(f"HTTP/1.1 {code} ".encode())
        if unread:
            ok &= h.rfile.tell() == len(head)
        if code >= 400:
            ok &= h.close_connection and b"Connection: close\r\n" in response
        else:
            ok &= b'"received": "12345678"' in response and not h.close_connection
        res(ok, "router_body." + name, response.splitlines()[0].decode())

    fixed = "Content-Length: 8"
    chunked = "Transfer-Encoding: chunked"
    for method in ("POST", "PUT", "DELETE"):
        check(method, fixed, "12345678", 401, key=False, unread=True, method=method)
    check("expect", chunked, "0\r\n\r\n", 401, key=False, unread=True, expect=True)
    check("fixed", fixed, "12345678", 200)
    check("valid_expect", fixed, "12345678", 200, expect=True)
    check("trailer", chunked, "8\r\n12345678\r\n0\r\nX-Test: ok\r\n\r\n", 200)
    check("incomplete", chunked, "8\r\n12345678\r\n0\r\n", 400)
    check("chunks", chunked, "4;ext=x\r\n1234\r\n4\r\n5678\r\n0\r\n\r\n", 200)
    check("over", "Content-Length: 9", "123456789", 413, unread=True)
    check("over_expect", "Content-Length: 9", "123456789", 413, unread=True, expect=True)
    check("cumulative", chunked, "4\r\n1234\r\n5\r\n56789\r\n0\r\n\r\n", 413)
    check("short", fixed, "123", 400)
    check("bad_length", "Content-Length: -1", "0", 400, unread=True)
    check("bad_chunk", chunked, "z\r\n", 400)
    check("ambiguous", fixed + "\r\n" + chunked, "0\r\n\r\n", 400, unread=True)
    Local.api_key = None
    check("no_key", fixed, "12345678", 200, key=False)
    check("no_key_limit", "Content-Length: 9", "123456789", 413, key=False, unread=True)


def check_router(tmp):
    mdir = os.path.join(tmp, "fake-models")
    os.makedirs(mdir, exist_ok=True)
    for n in ["a", "b", "c", "s"]:
        open(os.path.join(mdir, n + ".gguf"), "wb").write(b"GGUF")
    V = lambda w: {"weights_gb": w, "buffers_gb": 1.0, "kv_kib": 0}
    reg = {"version": 1, "verified": {}, "models": {
        "a": {"title": "A", "file": "a.gguf", "ctx": 4096, "vram": V(18), "mtp": 1},      # 19.3 GB
        "b": {"title": "B", "file": "b.gguf", "ctx": 4096, "vram": V(9), "mtp": 1},       # 10.3
        "c": {"title": "C", "file": "c.gguf", "ctx": 4096, "vram": V(22), "mtp": 1},      # 23.3
        "broken": {"title": "Broken", "file": "missing.gguf", "ctx": 4096, "vram": V(1)},
        "huge": {"title": "Huge", "file": "a.gguf", "ctx": 4096, "vram": V(60)},
        "s": {"title": "S", "file": "s.gguf", "ctx": 4096, "vram": V(30), "split": True}}}   # 16.3 a card
    rpath = os.path.join(tmp, "router-reg.json")
    json.dump(reg, open(rpath, "w"))
    fake = "%s %s" % ("python3", os.path.join(T, "fake_g9_server.py"))
    env = {"FAKE_LOAD_S": "0.3", "FAKE_CHUNKS": "20", "FAKE_CHUNK_S": "0.1", "API_KEY": "k1", "G9_VRAM_LIMIT_GB": "40"}

    R = RouterRun(tmp, rpath, mdir, "32", env, server_bin=fake, tag="fake1")
    try:
        st, body = R.chat("a")
        res(st == 401, "router.api-key", "no key: HTTP %d" % st)
        st, body = R.chat("a", key="k1")
        c = jget(content(body) or "")
        res(st == 200 and c.get("alias") == "a" and c.get("hip") == "0" and c.get("auth") is None and not c.get("vram_limit"),
            "router.load-a", "a on card 0, no key or VRAM limit passed to the backend" if st == 200 else "HTTP %d %s" % (st, body[:200]))
        st, body = R.chat("b", key="k1")
        m = R.models()
        res(st == 200 and m.get("a", {}).get("state") == "ready" and m.get("b", {}).get("state") == "ready",
            "router.two-loaded", "a and b loaded together (19.3 + 10.3 of 34.2 GB)")
        R.chat("a", key="k1")                     # a is now the most recently used; b the least
        st, body = R.chat("c", key="k1")
        m = R.models()
        res(st == 200 and m["c"]["state"] == "ready" and m["a"]["state"] == "unloaded" and m["b"]["state"] == "ready",
            "router.lru-minimal", "c (23.3) needed one unload: a went (alone enough) and b stayed" if st == 200 else body[:200])
        # a stream on b keeps b; c->a needs room: a must wait for... a fits next to b? 19.3+10.3: c must go (idle)
        import threading
        got = {}

        def long_stream():
            got["s"] = R.chat("b", stream=True, key="k1")
        th = threading.Thread(target=long_stream)
        th.start()
        time.sleep(0.6)
        st2, body2 = R.chat("huge", key="k1")
        res(st2 == 507 and "does not fit" in body2, "router.too-big", "HTTP %d" % st2)
        st3, body3 = R.chat("a", key="k1")       # needs c (idle) out; b streams on
        th.join()
        txt, done = stream_text(got["s"][1])
        m = R.models()
        res(got["s"][0] == 200 and done and txt.count(" ") >= 19 and m["b"]["state"] == "ready", "router.stream",
            "20 chunks and [DONE] through the router while another model loaded")
        res(st3 == 200 and m["a"]["state"] == "ready" and m["c"]["state"] == "unloaded", "router.switch", "a back, c unloaded")
        # busy model is not unloaded: hold a stream on a and b, ask for c (needs one of them)
        res_s = {}

        def s(n):
            res_s[n] = R.chat(n, stream=True, key="k1")
        ths = [threading.Thread(target=s, args=(n,)) for n in ("a", "b")]
        [t.start() for t in ths]
        time.sleep(0.5)
        t0 = time.time()
        st4, body4 = R.chat("c", key="k1")
        waited = time.time() - t0
        [t.join() for t in ths]
        ok_streams = all(stream_text(res_s[n][1])[1] for n in ("a", "b"))
        res(st4 == 200 and ok_streams and waited > 1.0, "router.busy-not-unloaded",
            "c waited %.1f s for a stream to end; both streams complete" % waited)
        st, body = R.chat("broken", key="k1")
        res(st == 503 and "failed to load" in body and "no such file" in body, "router.load-failure", jget(body).get("error", {}).get("message", "")[:160])
        st, body = R.chat("nope", key="k1")
        res(st == 404 and "not served here" in body, "router.unknown-model", "HTTP %d" % st)
        st, body = http("GET", R.url + "/v1/models", headers={"Authorization": "Bearer k1"})
        ids = [d["id"] for d in jget(body).get("data", [])]
        res(st == 200 and ids == list(reg["models"]), "router.models", ",".join(ids))
        st, body = http("GET", R.url + "/health")
        res(st == 200 and jget(body).get("status") == "ok", "router.health", body[:160])
        live = [n for n, i in R.models().items() if i["state"] == "ready"]
        st, body = http("POST", R.url + "/ruby/unload", {"model": live[0]}, {"Authorization": "Bearer k1"})
        res(st == 200 and jget(body).get("unloaded") and R.models()[live[0]]["state"] == "unloaded", "router.unload", "unloaded %s by hand" % live[0])
        # Ollama-style name, default model
        st, body = http("POST", R.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}, {"Authorization": "Bearer k1"})
        res(st == 200, "router.default-model", "no model field: %s" % (jget(content(body) or "").get("alias")))
        st, body = R.chat("b:latest", key="k1")
        res(st == 200 and jget(content(body) or "").get("alias") == "b", "router.ollama-name", "b:latest -> b")
    finally:
        R.stop()
    log = R.text()
    res("unloading a (least recently used" in log, "router.log", "says what it unloaded and why")

    # Unit-test available_mib() parsing (host, cgroup v2 hierarchy, --cgroupns=host, hybrid lines, safety)
    # and SingleResidentRouter slow-restore cooldown refresh without sleeping.
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        from ruby_router import LoadError as RouterLoadError, SingleResidentRouter, available_mib
    finally:
        sys.path.pop(0)
    mem_dir = os.path.join(tmp, "mem_unit")
    os.makedirs(mem_dir, exist_ok=True)
    meminfo = os.path.join(mem_dir, "meminfo")
    cg_proc = os.path.join(mem_dir, "cgroup")
    cg_root = os.path.join(mem_dir, "sys_cg")
    open(meminfo, "w").write("MemTotal:       32768000 kB\nMemAvailable:   10240000 kB\n")
    res(available_mib(meminfo, cg_proc, cg_root) == 10000, "router.mem-host", "plain MemAvailable")
    os.makedirs(os.path.join(cg_root, "slice", "leaf"), exist_ok=True)
    open(os.path.join(cg_root, "cgroup.controllers"), "w").write("memory\n")
    open(os.path.join(cg_root, "memory.max"), "w").write("max\n")
    open(os.path.join(cg_root, "slice", "memory.max"), "w").write(str(4096 * 2**20) + "\n")
    open(os.path.join(cg_root, "slice", "memory.current"), "w").write(str(1024 * 2**20) + "\n")
    open(os.path.join(cg_root, "slice", "leaf", "memory.max"), "w").write(str(8192 * 2**20) + "\n")
    open(os.path.join(cg_root, "slice", "leaf", "memory.current"), "w").write(str(512 * 2**20) + "\n")
    open(cg_proc, "w").write("12:memory:/ignored0::/bad\n0::/slice/leaf\n")
    res(available_mib(meminfo, cg_proc, cg_root) == 3072, "router.mem-cgroup-v2", "hybrid lines + parent cgroup cap")
    open(os.path.join(cg_root, "memory.max"), "w").write(str(6000 * 2**20) + "\n")
    open(os.path.join(cg_root, "memory.current"), "w").write(str(2000 * 2**20) + "\n")
    open(cg_proc, "w").write("0::/system.slice/docker-abc.scope\n")
    res(available_mib(meminfo, cg_proc, cg_root) == 4000, "router.mem-cgroupns-host", "falls back to cgroup root")
    open(cg_proc, "w").write("0::/../../etc\n")
    res(available_mib(meminfo, cg_proc, cg_root) == 0, "router.mem-traversal", "rejects .. path")
    res(available_mib(os.path.join(mem_dir, "missing"), cg_proc, cg_root) == 0, "router.mem-missing", "missing meminfo -> 0")

    bad_reg = {"models": {"a": dict(reg["models"]["a"], min_available_mib=-1)}}
    try:
        SingleResidentRouter(bad_reg, mdir, [{"index": 0, "label": "32G", "vram": 32 * 2**30}], fake, os.path.join(tmp, "bad_log"))
        bad_died = False
    except SystemExit as e:
        bad_died = e.code == 1
    res(bad_died, "router.single-bad-mib", "invalid min_available_mib exits via ruby.die")

    # Slow restore (>10 s) must refresh target.failed_at so an immediate retry still hits cooldown.
    slow_reg = {"models": {"a": dict(reg["models"]["a"]), "b": dict(reg["models"]["b"])}}
    sr = SingleResidentRouter(slow_reg, mdir, [{"index": 0, "label": "32G", "vram": 32 * 2**30}], fake, os.path.join(tmp, "slow_log"))
    a_b, b_b = sr.backends["a"], sr.backends["b"]
    a_b.state, a_b.cards, a_b.need = "ready", [0], 10.0
    unloads = []
    from unittest.mock import patch
    from ruby_router import Router as BaseRouter

    def fake_unload(self, name, wait_s=60):
        unloads.append(name)
        self.backends[name].state = "unloaded"
        return True

    def fake_acquire(self, name):
        b = self.backends[name]
        if name == "b":
            b.state, b.error, b.failed_at = "failed", "boom", time.time() - 15
            raise RouterLoadError("b failed to load: boom")
        b.state, b.inflight = "ready", 1
        return b

    with patch.object(BaseRouter, "unload", fake_unload), patch.object(BaseRouter, "acquire", fake_acquire):
        try:
            sr.acquire("b")
            first_err = ""
        except RouterLoadError as e:
            first_err = str(e)
        last_after_restore = sr.status()["last_switch"]
        try:
            sr.acquire("b")
            second_err = ""
        except RouterLoadError as e:
            second_err = str(e)
    res("boom" in first_err and "boom" in second_err and unloads == ["a"]
        and last_after_restore["outcome"] == "restored" and sr.status()["last_switch"] == last_after_restore
        and a_b.state == "ready",
        "router.single-cooldown-slow-restore", "refreshed cooldown after >10s restore without re-evicting source")

    reg["models"]["guarded"] = dict(reg["models"]["a"], min_available_mib=2**50)
    if os.path.exists("/proc/meminfo"):
        reg["models"]["guarded_ok"] = dict(reg["models"]["a"], min_available_mib=1)
    single_path = os.path.join(tmp, "single.json")
    with open(single_path, "w") as f:
        json.dump(reg, f)
    R = RouterRun(tmp, single_path, mdir, "32,32", dict(env, API_KEY="", RUBY_SINGLE_RESIDENT="1"),
                  server_bin=fake, tag="single")
    try:
        def status():
            return jget(http("GET", R.url + "/ruby/status")[1])

        R.chat("a")
        st, _ = R.chat("guarded")
        res(st == 503 and status()["last_switch"]["outcome"] == "restored" and R.models()["a"]["state"] == "ready",
            "router.headroom", "refused guarded, restored a")
        if "guarded_ok" in reg["models"]:
            st, _ = R.chat("guarded_ok")
            res(st == 200 and R.models()["guarded_ok"]["state"] == "ready" and R.models()["a"]["state"] == "unloaded",
                "router.headroom-ok", "loaded guarded_ok with min_available_mib=1")
            R.chat("a")
        got = {}
        stream = threading.Thread(target=lambda: got.update(stream=R.chat("a", stream=True)))
        stream.start()
        deadline = time.monotonic() + 5
        while not R.models()["a"]["inflight"] and time.monotonic() < deadline:
            time.sleep(0.05)
        switch = threading.Thread(target=lambda: got.update(reply=R.chat("b")))
        switch.start()
        phases = set()
        while switch.is_alive():
            phases.add((status()["switch"] or {}).get("phase"))
            switch.join(0.05)
        stream.join()
        m = R.models()
        res("draining" in phases and "loading" in phases and "[DONE]" in got["stream"][1]
            and got["reply"][0] == 200 and m["a"]["state"] == "unloaded" and m["b"]["state"] == "ready",
            "router.single", "stream drained before switching between two models that fit together")
        st, _ = R.chat("huge")
        res(st == 507 and R.models()["b"]["state"] == "ready", "router.single-fit", "kept b")
        st, _ = R.chat("broken")
        last = status()["last_switch"]
        res(st == 503 and last["outcome"] == "restored" and last["source"] == "b" and last["target"] == "broken"
            and R.models()["b"]["state"] == "ready", "router.restore", "failed request, b restored")
        st, body = R.chat("broken")
        res(st == 503 and "failed to load" in body and status()["last_switch"] == last
            and R.models()["b"]["state"] == "ready",
            "router.single-cooldown", "no second eviction during cooldown; preserves error and last_switch")
    finally:
        R.stop()

    R = RouterRun(tmp, rpath, mdir, "32,32", dict(env, API_KEY=""), server_bin=fake, tag="fake2")
    try:
        hips = {}
        for n in ("a", "c", "b"):
            st, body = R.chat(n)
            hips[n] = jget(content(body) or "").get("hip")
        res(hips == {"a": "0", "c": "1", "b": "1"}, "router.two-cards", "a on 0, c on 1, b on the fullest card it fits (1): %s" % hips)
        st, body = R.chat("s")
        c = jget(content(body) or "")
        res(st == 200 and c.get("split") == "1,0" and len((c.get("hip") or "").split(",")) == 2, "router.split",
            "split model on cards %s, G9_SPLIT=%s" % (c.get("hip"), c.get("split")))
        st, body = http("POST", R.url + "/v1/embeddings", {"model": "x", "input": "hi"})
        res(st == 501 and "not_supported_error" in body, "router.embed-none", "no embedding model recorded: HTTP %d" % st)
    finally:
        R.stop()
    check_router_rag(tmp, mdir, fake)


def check_router_rag(tmp, mdir, fake):
    for n in ["emb", "rr"]:
        open(os.path.join(mdir, n + ".gguf"), "wb").write(b"GGUF")
    V = lambda w: {"weights_gb": w, "buffers_gb": 1.0, "kv_kib": 0}
    reg = {"version": 1, "verified": {}, "models": {
        "a": {"title": "A", "file": "a.gguf", "ctx": 4096, "vram": V(18), "mtp": 1},
        "c": {"title": "C", "file": "c.gguf", "ctx": 4096, "vram": V(30), "mtp": 1},        # 31.3: no room for more
        "e": {"title": "E", "type": "embed", "file": "emb.gguf", "embed_ctx": 2048, "vram": V(0.7)},
        "r": {"title": "R", "type": "rerank", "file": "rr.gguf", "vram": V(0.7)}}}
    rpath = os.path.join(tmp, "router-rag.json")
    json.dump(reg, open(rpath, "w"))
    R = RouterRun(tmp, rpath, mdir, "32", {"FAKE_LOAD_S": "0.3", "RUBY_EMBED_IDLE_MIN": "0.1"}, server_bin=fake, tag="rag")
    info = lambda body: ((jget(body).get("data") or [{}])[0]).get("info", {})
    try:
        R.chat("a")
        st, body = http("POST", R.url + "/v1/embeddings", {"model": "e", "input": ["hi"]})
        i = info(body)
        res(st == 200 and i.get("mode") == "embed" and i.get("embed_ctx") == "2048" and i.get("alias") == "emb.gguf",
            "router.embed", "g9-server --embed emb.gguf --embed-ctx 2048 (no --alias)" if st == 200 else body[:200])
        st, body = http("POST", R.url + "/v1/rerank", {"query": "q", "documents": ["a", "b"], "top_n": 1})
        st2, body2 = http("POST", R.url + "/reranking", {"texts": ["a"], "query": "q"})
        res(st == 200 and info(body).get("mode") == "rerank" and st2 == 200 and info(body2).get("path") == "/reranking",
            "router.rerank", "no model field: the only reranker; /reranking alias routed")
        st, body = http("POST", R.url + "/v1/embeddings", {"input": "hi"})
        res(st == 200 and info(body).get("mode") == "embed", "router.embed-default", "no model field: the only embedding model")
        m = R.models()
        res(all(m[n]["state"] == "ready" for n in ("a", "e", "r")), "router.embed-beside-chat",
            "chat a, embed e and rerank r loaded together on one card")
        st, body = http("POST", R.url + "/v1/embeddings", {"model": "a", "input": "hi"})
        st2, body2 = R.chat("e")
        res(st == 400 and st2 == 400 and "chat model" in body and "embedding model" in body2, "router.wrong-type",
            "chat model on /v1/embeddings and embed model on chat: HTTP 400")
        models = jget(http("GET", R.url + "/v1/models")[1]).get("data", [])
        kinds = {d["id"]: (d.get("meta") or {}).get("kind") for d in models}
        res(kinds == {"a": None, "c": None, "e": "embedding", "r": "rerank"}, "router.models-kind", kinds)
        st, body = R.chat("c")                    # 31.3 GB: a, e and r (idle) must go
        m = R.models()
        gone = [n for n in ("a", "e", "r") if m[n]["state"] == "unloaded"]
        res(st == 200 and m["c"]["state"] == "ready" and "a" in gone and len(gone) == 2, "router.embed-evicted",
            "c (31.3 GB) unloaded only what it needed: %s" % gone)
        http("POST", R.url + "/v1/embeddings", {"input": "hi"})   # e (2.0) fits beside c (31.3) on 34.2
        m = R.models()
        res(m["e"]["state"] == "ready" and m["c"]["state"] == "ready", "router.embed-reload", "embed loaded on use beside c")
        t0 = time.time()
        while time.time() - t0 < 30 and R.models()["e"]["state"] != "unloaded":
            time.sleep(1)
        res(R.models()["e"]["state"] == "unloaded", "router.embed-idle", "embed unloaded after %.0f s idle (RUBY_EMBED_IDLE_MIN=0.1)" % (time.time() - t0))
    finally:
        R.stop()


# --------------------------------------------------------------------------------------------------------------- gpu

def models_folder():
    env = os.path.join(ROOT, "scripts", "local.env")
    v = {}
    if os.path.exists(env):
        for line in open(env):
            if "=" in line and not line.lstrip().startswith("#"):
                k, x = line.strip().split("=", 1)
                v[k.replace("export ", "")] = x.strip('"\'')
    return os.path.expanduser(os.environ.get("G9_MODELS") or v.get("G9_MODELS") or v.get("G9_MOUNT") or "~/models")


def check_gpu(tmp):
    base = models_folder()
    q38 = os.path.join(base, "qwen27b/models/ud/Qwen3.8-27B-UD-IQ3_XXS.gguf")
    ink = os.path.join(base, "inkling/models/gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
    for p in (q38, ink):
        if not os.path.isfile(p):
            return res(False, "gpu.models", "missing %s" % p)
    man = json.load(open(os.path.join(ROOT, "models", "manifest.json")))
    reg = {"version": 1, "verified": {}, "models": {
        "qwen3.8-27b": {"title": "Qwen3.8-27B", "quant": "UD-IQ3_XXS", "arch": "qwen", "file": q38, "ctx": 8192, "kv": "f16",
                        "mtp": 1, "vram": man["models"]["qwen3.8-27b"]["quants"]["UD-IQ3_XXS"]["vram"]},
        "inkling": {"title": "Inkling 2 Mini", "quant": "GSQ-RCO-IQ3_S", "arch": "inkling", "file": ink, "ctx": 8192, "kv": "f16",
                    "mtp": 0, "vram": man["models"]["inkling"]["quants"]["GSQ-RCO-IQ3_S"]["vram"]}}}
    rpath = os.path.join(tmp, "gpu-reg.json")
    json.dump(reg, open(rpath, "w"))
    sb = None if A.image else os.path.join(os.path.abspath(A.build_dir), "bin", "g9-server")
    if sb and not os.path.isfile(sb):
        return res(False, "gpu.server-bin", "no %s" % sb)
    env = {"_MOUNTS": [base, os.path.dirname(sb) if sb else T]}
    if sb:
        env["_MOUNTS"].append(os.path.dirname(os.path.dirname(os.path.dirname(sb))))   # the tree, for tune/
    R = RouterRun(tmp, rpath, tmp, "32", dict(env), gpu=True, server_bin=sb, tag="gpu1")
    try:
        t0 = time.time()
        st, b1 = R.chat("qwen3.8-27b", max_tokens=48, prompt="What is the capital of France? Answer in one word.")
        st2, b2 = R.chat("inkling", max_tokens=48, prompt="What is the capital of France? Answer in one word.")
        m = R.models()
        res(st == 200 and st2 == 200 and m["qwen3.8-27b"]["state"] == "ready" and m["inkling"]["state"] == "ready",
            "gpu.two-loaded", "both on card 0 in %.0f s: %r / %r" % (time.time() - t0, (content(b1) or "")[:40], (content(b2) or "")[:40]))
        res("paris" in (content(b1) or "").lower() and "paris" in (content(b2) or "").lower(), "gpu.replies",
            "both say Paris" if st == 200 else b1[:200])
        st, sb_ = R.chat("inkling", stream=True, max_tokens=160, prompt="Count from 1 to 5.")
        rs = []
        txt, done = stream_text(sb_, rs)
        rs = "".join(rs)     # Inkling may still reason a little with reasoning_effort 0: the router streams that too
        res(st == 200 and done and len(txt) + len(rs) > 3, "gpu.stream", "%d answer + %d reasoning chars and [DONE]: %r"
            % (len(txt), len(rs), (txt or rs)[:40]))
        st, body = http("POST", R.url + "/ruby/unload", {"model": "inkling"})
        res(st == 200 and R.models()["inkling"]["state"] == "unloaded", "gpu.unload", body[:120])
    finally:
        R.stop()
    R = RouterRun(tmp, rpath, tmp, "20", dict(env), gpu=True, server_bin=sb, tag="gpu2")
    try:
        seq = []
        for n in ("qwen3.8-27b", "inkling", "qwen3.8-27b"):
            st, body = R.chat(n, max_tokens=12, prompt="Say hi.")
            m = R.models()
            seq.append((n, st, [k for k, v in m.items() if v["state"] == "ready"]))
        ok = all(st == 200 and live == [n] for n, st, live in seq)
        res(ok, "gpu.switch", "20 GB planned: each switch unloaded the other: %s" % seq)
    finally:
        R.stop()
    log = R.text()
    res(log.count("unloading") >= 2, "gpu.switch-log", "%d unloads logged" % log.count("unloading"))


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--build-dir", default=os.path.join(ROOT, "build"))
    ap.add_argument("--out")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--only", default="plan,add,pull,router_ports,router_body,router,gpu")
    A = ap.parse_args()
    only = A.only.split(",")
    tmp = os.path.abspath(A.out or tempfile.mkdtemp(prefix="ruby-models-"))
    tmp = os.path.join(tmp, "models-test") if A.out else tmp
    os.makedirs(tmp, exist_ok=True)
    for part, fn in (("plan", check_plan), ("add", check_add), ("pull", check_pull), ("router_ports", check_router_ports),
                     ("router_body", check_router_body),
                     ("router", check_router), ("gpu", check_gpu)):
        if part not in only or (part == "gpu" and A.no_gpu):
            continue
        try:
            fn(tmp)
        except Exception as e:                  # a check that cannot run is a FAIL
            import traceback
            traceback.print_exc()
            res(False, part + ".ran", "%s: %s" % (type(e).__name__, e))
    print("# %s: %d failed; files in %s" % ("models_test", FAILS, tmp), file=sys.stderr)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
