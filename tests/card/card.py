"""Shared by the card tests: finds the build, runs its programs in the build's own image, counts kernels, reads the card.

Nothing here submits a job. A test that needs a card refuses to start outside gpuq. --fake CMD replaces docker by a stand-in
(tests/card/fake.py), so every test can be tried without a card.
"""
import hashlib, json, os, re, shlex, socket, struct, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLMS = Path.home() / "LLMs"
OUT = Path(os.environ.get("CARD_OUT", LLMS / "ruby-card-tests/out"))
OBSERVER = Path(os.environ.get("CARD_OBSERVER", LLMS / "ruby-card-tests/observe.so"))
HEAD = LLMS / "qwen4/mtp1207/head/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf"
MODEL = {"q4": LLMS / "qwen4/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
         "q5": LLMS / "qwen4/audit51-q5/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
         **{k: LLMS / ("qwen4/models/Qwen4-35B-A3B-UD-%s-00001-of-00002.gguf" % q) for k, q in (("q4m", "Q4_K_M"), ("iq4", "IQ4_XS"), ("iq3", "IQ3_XXS"), ("iq2", "IQ2_M"))},
         # no room on the models drive: read from the network drive
         "q3xl": Path("/mnt/nas/LLM - Models/qwen4-35b-a3b/unsloth__Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")}
SHA = {   # the files the tests are written for
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf": "763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a",
    "Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf": "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76",
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf": "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967",
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",
    "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf": "01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38",
    **{"Qwen4-35B-A3B-UD-%s-00002-of-00002.gguf" % q: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4" for q in ("Q4_K_M", "Q3_K_XL", "IQ4_XS", "IQ3_XXS", "IQ2_M")},     # part 2 is the same file
    "mtp-Qwen4-35B-A3B-1207-Q8_0.gguf": "da9dd83a653cb3cc92aa60e8dee2feacc6ac3ea6204912f5480c2b093f8ae265"}
HEAD_LOG = "qwen35: MTP head: "
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ROW = struct.Struct("<184sQII24I")
BAD_LOG = re.compile(r"hipError|HSA_STATUS_ERROR|Segmentation fault|terminate called|a GPU kernel waited longer than|(?:waited|waits in a feed-forward kernel took) 30 s|out of (?:GPU )?memory", re.I)


class Stall(Exception):
    """the program hung, died or never came up"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def pinned(*paths):
    """{path: sha256}, every shard included; exits if a file is not the one in SHA. A file is read again only when it changed"""
    memo = OUT / "sha256.json"
    known = json.loads(memo.read_text()) if memo.is_file() else {}
    got = {}
    for p in [Path(q) for p in paths for q in ((p, str(p).replace("-00001-of-", "-00002-of-")) if "-00001-of-" in str(p) else (p,))]:
        if not p.is_file():
            sys.exit("missing: %s" % p)
        st = p.stat()
        key = "%s %d %d %d %d" % (p, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        got[str(p)] = known[key] = known.get(key) or sha256(p)
        if got[str(p)] != SHA.get(p.name):
            sys.exit("%s is not the file this test is written for (sha256 %s)" % (p, got[str(p)][:16]))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = memo.with_suffix(".%d" % os.getpid())
    tmp.write_text(json.dumps(known, indent=1)); tmp.replace(memo)
    return got


def loaded_head(log, want):
    """[] when the server says it loaded that MTP head and no other; want: a file, or none for the one in the model"""
    said = {x.split(HEAD_LOG, 1)[1] for x in log.splitlines() if HEAD_LOG in x}
    want = "built-in" if want == "none" else str(want)
    return [] if said and all(x == want or x.startswith((want + " ", want + ",", want + ";")) for x in said) else ["MTP head: wanted %s, the server said %s" % (want, sorted(said) or "nothing")]


def add_args(ap):
    ap.add_argument("--tree", type=Path, help="a finished ruby-do tree or worktree (scripts/, build/bin/)")
    ap.add_argument("--dry-run", action="store_true", help="check files and print the plan; no card, no server")
    ap.add_argument("--fake", help=argparse_hide())


def argparse_hide():
    import argparse
    return argparse.SUPPRESS


def one_card(a):
    """the card's number, or an exit: tests run through gpuq, on the one card it gives them"""
    card = os.environ.get("GPUQ_GPU")
    if a.fake:
        return "fake"
    if not os.environ.get("GPUQ_JOB") or card not in ("0", "1") or not os.environ.get("ROCR_VISIBLE_DEVICES"):
        sys.exit("run it through gpuq, on one card")
    return card


def new_out(name):
    out = OUT / ("%s-%s" % (name, os.environ.get("GPUQ_JOB", "p%d" % os.getpid())))
    out.mkdir(parents=True)
    return out


class Build:
    def __init__(self, a, programs):
        self.fake = shlex.split(a.fake) if a.fake else None
        self.programs = {}
        if self.fake:
            self.tree, self.image = HERE.parent.parent, "stand-in"
            self.programs = {p: sha256(self.fake[-1]) for p in programs}
            return
        if not a.tree:
            sys.exit("--tree is needed")
        self.tree = a.tree.resolve()
        for p in programs:
            f = self.tree / "build/bin" / p
            if not f.is_file():
                sys.exit("missing: %s" % f)
            self.programs[p] = f
        conf = self.tree / "scripts/local.env"
        m = re.search(r"^G9_IMAGE=(\S+)$", conf.read_text(), re.M) if conf.is_file() else None
        tag = m[1] if m else "mixa3607/rocm-gfx906:7.14-complete"
        r = subprocess.run(["docker", "image", "inspect", tag, "--format", "{{.Id}}"], capture_output=True, text=True)
        if r.returncode:
            sys.exit("no image %s here" % tag)
        self.image = r.stdout.strip()
        if not OBSERVER.is_file():
            sys.exit("missing: %s (tests/card/build.sh)" % OBSERVER)

    def holds(self, program, text):
        return bool(self.fake) or text.encode() in self.programs[program].read_bytes()

    def identity(self):
        return {"tree": str(self.tree), "image": self.image,
                "programs": {p: f if self.fake else sha256(f) for p, f in self.programs.items()}}

    def command(self, program, args, env, name, out, observe=None, mounts=(), preload=()):
        """(argv, environment)"""
        env = {k: str(v) for k, v in env.items()}
        if observe:
            env["CARD_OBSERVE"] = str(observe)
        if self.fake:
            return self.fake + [program] + [str(x) for x in args], {**os.environ, **env}
        so = [str(OBSERVER)] * bool(observe) + [str(p) for p in preload]
        if so:
            env["LD_PRELOAD"] = ":".join(so)
        cmd = ["docker", "run", "--rm", "--pull=never", "--name", name, "--network=host", "--device=/dev/kfd", "--device=/dev/dri", "--ipc=host",
               "--group-add", "video", "--group-add", str(Path("/dev/kfd").stat().st_gid), "--security-opt", "seccomp=unconfined",
               "--ulimit", "core=0", "--user", "%d:%d" % (os.getuid(), os.getgid()), "-e", "HOME=/tmp",
               "-v", "%s:%s:ro" % (LLMS, LLMS), "-v", "%s:%s" % (out, out), "-w", str(self.tree)]
        # An adapter directory can be both explicit and inferred from a GGUF argument.
        inferred = [x.parent for x in args if isinstance(x, Path) and x.is_relative_to("/mnt")]
        for m in dict.fromkeys([*map(Path, mounts), *inferred]):
            cmd += ["--mount", "type=bind,source=%s,target=%s,readonly" % (m, m)]
        for k, v in env.items():
            cmd += ["-e", "%s=%s" % (k, v)]
        return cmd + [self.image, str(self.programs[program])] + [str(x) for x in args], dict(os.environ)

    def run(self, program, args, env, out, label, timeout, observe=False, mounts=(), preload=()):
        """one program to its end: (exit code, stdout, stderr, kernels)"""
        name = "card-%s-%s" % (os.environ.get("GPUQ_JOB", os.getpid()), label)
        obs = out / (label + ".kernels") if observe else None
        cmd, e = self.command(program, args, env, name, out, obs, mounts, preload)
        with open(out / (label + ".out"), "wb") as so, open(out / (label + ".log"), "wb") as se:
            p = subprocess.Popen(cmd, env=e, stdin=subprocess.DEVNULL, stdout=so, stderr=se)
            try:
                rc = p.wait(timeout)
            except subprocess.TimeoutExpired:
                (out / "stall.txt").write_text(evidence(self, name, (out / (label + ".log")).read_text(errors="replace")), encoding="utf-8")
                stop(self, p, name)
                raise Stall("%s did not end in %d s (stall.txt)" % (label, timeout))
        return (rc, (out / (label + ".out")).read_text(errors="replace"), (out / (label + ".log")).read_text(errors="replace"),
                kernels(obs) if obs else {})


def stop(build, p, name):     # our own container only
    if p.poll() is not None:
        return
    if build.fake:
        p.terminate()
    else:
        subprocess.run(["docker", "stop", "-t", "10", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
        print("WARNING: container %s did not stop; look at it before using this card" % name, flush=True)


def cards():
    """{unique id: sysfs device folder} of the cards this job may use (all of them outside a job)"""
    mine = [u.removeprefix("GPU-").lower() for u in os.environ.get("ROCR_VISIBLE_DEVICES", "").split(",") if u]
    found = {}
    for d in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        if (d / "unique_id").is_file() and (d / "mem_info_vram_used").is_file():
            uid = (d / "unique_id").read_text().strip().lower()
            if not mine or uid in mine:
                found[uid] = d
    return found


def vram_mb():
    if os.environ.get("CARD_SELFTEST"):      # selftest.py: other jobs may be using the real cards
        return 1000
    return sum(int((d / "mem_info_vram_used").read_text()) for d in cards().values()) >> 20


def evidence(build, name, log):
    out = []
    for uid, d in cards().items():
        row = []
        for what, pat in (("busy %", "gpu_busy_percent"), ("uW", "hwmon/hwmon*/power1_input"), ("sclk", "pp_dpm_sclk"), ("mclk", "pp_dpm_mclk"), ("VRAM", "mem_info_vram_used")):
            for p in d.glob(pat):
                t = p.read_text().split("\n")
                row.append("%s %s" % (what, next((x for x in t if "*" in x), t[0]).strip()))
        out.append("%s: %s" % (uid, ", ".join(row)))
    if not build.fake:
        r = subprocess.run(["docker", "top", name, "-eLo", "pid,tid,stat,wchan:32,pcpu,comm"], capture_output=True, text=True, timeout=10)
        out.append("\n".join((r.stdout or r.stderr).splitlines()[:80]))
    return "\n\n".join(out + ["last lines:\n" + "\n".join(log.splitlines()[-40:])])


def kernels(path):
    """{kernel: (launches, [grids])} from observe.so"""
    data, got = path.read_bytes() if path.is_file() else b"", {}
    for i in range(len(data) // ROW.size):
        f = ROW.unpack_from(data, i * ROW.size)
        name = f[0].split(b"\0", 1)[0].decode(errors="replace")
        if not name:
            break
        got[name] = (f[1], [tuple(f[4 + 3 * g:7 + 3 * g]) for g in range(f[2])])
    return got


def short(name):
    """k_q4_r11_gu from a demangled kernel name"""
    m = re.search(r"\b(k_\w+)", name)
    return m[1] if m else name


def check_kernels(got, must, must_not):
    """what is wrong; each entry of must / must_not is the start of a kernel's name, or a /regex/ over the whole demangled name"""
    def hits(want):
        if want.startswith("/"):
            return [n for n in got if re.search(want.strip("/"), n)]
        return [n for n in got if short(n).startswith(want)]
    if not any(c for n, (c, _) in got.items() if not n.startswith("(")):
        return ["the kernel counter saw nothing"]
    return ["%s never ran" % m for m in must if not hits(m)] + ["%s ran and should not have" % m for m in must_not if hits(m)]


class Server:
    def __init__(self, build, out, label, model, args, env, load_timeout=400, observe=True, mounts=(), preload=(), key=""):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.build, self.out, self.label, self.load_timeout = build, out, label, load_timeout
        self.headers = {"Authorization": "Bearer " + key} if key else {}
        self.name = "card-%s-%s" % (os.environ.get("GPUQ_JOB", os.getpid()), label)
        self.log = out / (label + ".server.log")
        self.obs = out / (label + ".kernels") if observe else None
        cmd, e = build.command("g9-server", [model, "--host", "127.0.0.1", "--port", self.port, *args], env, self.name, out, self.obs, mounts, preload)
        self.f = open(self.log, "wb")
        self.p = subprocess.Popen(cmd, env=e, stdin=subprocess.DEVNULL, stdout=self.f, stderr=subprocess.STDOUT)

    def __enter__(self):
        try:
            for _ in range(self.load_timeout * 2):
                if self.p.poll() is not None:
                    raise Stall("%s: the server ended while loading (exit %s)" % (self.label, self.p.returncode))
                try:
                    self.get("/health", 1)
                    return self
                except OSError:
                    time.sleep(0.5)
            raise Stall("%s: the model did not load in %d s" % (self.label, self.load_timeout))
        except Stall:
            self.save_stall()
            self.close()
            raise

    def __exit__(self, kind, *_):
        if kind is Stall:
            self.save_stall()
        self.close()

    def save_stall(self):
        (self.out / "stall.txt").write_text(evidence(self.build, self.name, self.text()), encoding="utf-8")

    def close(self):
        stop(self.build, self.p, self.name)
        self.f.close()

    def text(self):
        return self.log.read_text(errors="replace")

    def kernels(self):
        return kernels(self.obs) if self.obs else {}

    def get(self, path, timeout=5):
        with OPEN.open(urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), headers=self.headers), timeout=timeout) as r:
            return r.read().decode(errors="replace")

    def post(self, path, body, timeout=300, headers=None):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), json.dumps(body).encode(), {"Content-Type": "application/json", **self.headers, **(headers or {})})
        try:
            with OPEN.open(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError("%s: HTTP %d %s" % (path, e.code, e.read()[:300].decode(errors="replace"))) from None
        except (OSError, ValueError) as e:
            time.sleep(1)
            raise Stall("%s: %s (%s)" % (self.label, "the server ended (exit %s)" % self.p.returncode if self.p.poll() is not None else
                                         "no reply in %d s" % timeout, e)) from None

    def chat(self, prompt, n=128, think=False, timeout=300, **more):
        body = {"model": "card", "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}], "max_tokens": n,
                "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": think}, **more}
        return self.post("/v1/chat/completions", body, timeout)


def said(reply):
    """everything the model wrote, without the ids a server makes up"""
    c = reply["choices"][0]
    m = c["message"]
    calls = [[t["function"]["name"], t["function"]["arguments"]] for t in m.get("tool_calls") or []]
    return json.dumps([m.get("reasoning_content") or "", m.get("content") or "", calls, c["finish_reason"], reply["usage"]["completion_tokens"]], ensure_ascii=False)


def finish(out, bad, open_, notes, data):
    """SUMMARY.txt and result.json; the exit code: 0 PASS, 1 FAIL, 3 INCOMPLETE"""
    verdict = "FAIL" if bad else "INCOMPLETE" if open_ else "PASS"
    lines = ["VERDICT " + verdict] + ["FAIL " + x for x in bad] + ["NOT RUN " + x for x in open_] + notes
    (out / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "result.json").write_text(json.dumps({"verdict": verdict, "fail": bad, "not_run": open_, "notes": notes, **data}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines + ["files: %s" % out]), flush=True)
    return 1 if bad else 3 if open_ else 0
