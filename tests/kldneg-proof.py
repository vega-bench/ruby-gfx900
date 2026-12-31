#!/usr/bin/env python3
"""Regression cases for the KLD gate: the repository verifier and tests/kld_gate.sh must reject bad pairs and bad
processes, and accept only the exact bytes each row records. Everything is built in a disposable copy: the bases, the
models and tests/kld.records.json are checked before and after and must be byte-for-byte unchanged.

Run: python3 -I tests/kldneg-proof.py        (needs G9_KLD_DIR, G9_MODELS and G9_REF_ROOT; all three are required, with no host-path fallback)
"""
import hashlib, json, os, shutil, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("G9_REPO") or os.path.dirname(HERE)
KLD = os.environ.get("G9_KLD_DIR", "")
MD = os.environ.get("G9_MODELS", "")
REF_ROOT = os.environ.get("G9_REF_ROOT", "")
REC = f"{REPO}/tests/kld.records.json"
# G9_NEG_WORK names a PARENT and is never removed. The run owns one exclusive child and cleans only that, so a
# mis-set variable cannot take a shared tree with it - the previous version deleted the configured path before use.
NEG_PARENT = os.environ.get("G9_NEG_WORK", os.path.join(REPO, "build", "kldneg"))
NEG_PREFIX = "run-"
for _name, _val in (("G9_KLD_DIR", KLD), ("G9_MODELS", MD), ("G9_REF_ROOT", REF_ROOT)):
    if not _val:
        sys.exit(f"kldneg-proof: {_name} is required and must be nonempty; refusing to run without it "
                 "(no host-path fallback, and a missing reference root must not silently weaken the proof)")
    if not os.path.isdir(_val):
        sys.exit(f"kldneg-proof: {_name} is not an existing directory: {_val}; refusing to run before any "
                 "scratch is created (no host-path fallback, and a missing reference root must not silently "
                 "weaken the proof)")
os.makedirs(NEG_PARENT, exist_ok=True)
WORK = tempfile.mkdtemp(prefix=NEG_PREFIX, dir=NEG_PARENT)


def release_scratch():
    """Remove only this run's own child, and only if it is provably inside the configured parent."""
    if not WORK.startswith(os.path.abspath(NEG_PARENT) + os.sep) and not WORK.startswith(NEG_PARENT + os.sep):
        print(f"  FAIL scratch: refused to remove {WORK}: not under {NEG_PARENT}")
        return False
    if os.path.basename(WORK).startswith(NEG_PREFIX):
        shutil.rmtree(WORK, ignore_errors=True)
    return not os.path.exists(WORK)

VER, GATE = f"{REPO}/tests/kldverify.py", f"{REPO}/tests/kld_gate.sh"


def sha(p, block = 1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def find_model(basename):
    for root, _, files in os.walk(MD):
        if basename in files:
            return os.path.join(root, basename)
    return ""


protected_before = {}
for f in sorted(os.listdir(KLD)):
    if f.endswith(".kldbase"):
        protected_before[f"{KLD}/{f}"] = sha(f"{KLD}/{f}")
protected_before[REC] = sha(REC)

os.makedirs(f"{WORK}/kldd", exist_ok=True)
os.makedirs(f"{WORK}/out", exist_ok=True)
rec_all = json.load(open(REC))
managed = rec_all["records"]
row = managed[0]
MODEL = find_model(row["model_file"])
if not MODEL:
    sys.exit(f"kldneg: no model named {row['model_file']} under {MD}")


def verify(*extra, records = REC, row_name = None, base = None, model = None, bases_root = KLD, extra_flags = ()):
    argv = ["python3", "-I", VER, "--records", records, "--row", row_name or row["row"],
            "--base", base or f"{KLD}/{row['base_file']}", "--model-abs", model or MODEL,
            "--bases-root", bases_root, "--repo-root", REPO, "--ref-root", REF_ROOT] + list(extra_flags)
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


results = []


def expect(label, want_rc, needles, rc, out):
    ok = rc == want_rc and all(n in out for n in needles)
    results.append((ok, label, f"rc={rc} {out[:190]}"))


# ---- control: the recorded pair verifies
rc, out = verify()
expect("control managed pair", 0, ["PASS", "managed pair verified"], rc, out)

# ---- base faults. Each copy keeps the recorded file name and sits in its own directory, so the fault under test is
# the fault, not the name; the digest check is what stops a same-name file that came from elsewhere.
def base_copy(case, mutate = lambda p: None):
    d = f"{WORK}/faults/{case}"
    os.makedirs(d, exist_ok=True)
    dst = f"{d}/{row['base_file']}"
    shutil.copyfile(f"{KLD}/{row['base_file']}", dst)
    mutate(dst)
    return d, dst


def flip_byte(p):
    with open(p, "r+b") as f:
        f.seek(40 + 8 * 4)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([(b[0] ^ 0x01)]))


d, b = base_copy("flip", flip_byte)
rc, out = verify(base = b, bases_root = d)
expect("one payload byte flipped", 1, ["sha256 != recorded"], rc, out)

d, b = base_copy("short", lambda p: os.truncate(p, os.path.getsize(p) - 4096))
rc, out = verify(base = b, bases_root = d)
expect("base truncated by 4096 B", 1, ["!= the format formula"], rc, out)


def claim_huge_tokens(p):
    with open(p, "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<III", 4096, row["n_vocab"], 4096))


d, b = base_copy("huge", claim_huge_tokens)
rc, out = verify(base = b, bases_root = d)
expect("header claims 16.7M token ids read out of the payload", 1, ["outside [0,", "!= recorded"], rc, out)


def claim_past_eof(p):
    with open(p, "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<III", 65535, row["n_vocab"], 4096))


d, b = base_copy("past_eof", claim_past_eof)
rc, out = verify(base = b, bases_root = d)
expect("header claims more token ids than the file holds", 1, ["truncated read: token ids"], rc, out)


def bad_token_id(p):
    with open(p, "r+b") as f:
        f.seek(20 + 4 * 7)
        f.write(struct.pack("<i", row["n_vocab"] + 7))


d, b = base_copy("badid", bad_token_id)
rc, out = verify(base = b, bases_root = d)
expect("token id outside the vocabulary", 1, ["outside [0,"], rc, out)


def relabel_logtail(p):
    with open(p, "r+b") as f:
        f.write(b"_logtail")


d, b = base_copy("logtail", relabel_logtail)
rc, out = verify(base = b, bases_root = d)
expect("magic switched to _logtail without the tail field", 1, ["_logtail"], rc, out)

d, b = base_copy("otherrow")
shutil.copyfile(f"{KLD}/{managed[1]['base_file']}", b)
rc, out = verify(base = b, bases_root = d)
expect("same recorded name, another row's bytes inside", 1, ["sha256 != recorded"], rc, out)

rc, out = verify(base = f"{WORK}/kldd/absent.kldbase")
expect("base absent", 1, ["base file absent"], rc, out)

# ---- model faults
mt = f"{WORK}/{os.path.basename(MODEL)}"
with open(MODEL, "rb") as src, open(mt, "wb") as dst:
    for _ in range(3):
        dst.write(src.read(1 << 24))
rc, out = verify(model = mt)
expect("same name, different model bytes at another path", 1, ["model sha256 != recorded"], rc, out)

notgguf = f"{WORK}/notgguf.gguf"
open(notgguf, "wb").write(b"XX" * 64)
rc, out = verify(model = notgguf)
expect("model is not a GGUF file", 1, ["not a GGUF file"], rc, out)

falsey = f"{WORK}/falsey.gguf"
open(falsey, "wb").write(b"GGUF" + struct.pack("<IQ Q", 3, 0, 0))
rc, out = verify(model = falsey)
expect("GGUF header with no metadata", 1, ["implausible"], rc, out)

# ---- record-file faults
empty = f"{WORK}/empty.json"
json.dump({"format": "g9-kld-records/2", "records": [], "legacy_rows": {}}, open(empty, "w"))
rc, out = verify(records = empty)
expect("empty inventory cannot show anything pinned", 1, ["empty inventory"], rc, out)

rc, out = verify(row_name = "no-such-row")
expect("present base, no record and no legacy policy", 1, ["refusing to fall back to unpinned behaviour"], rc, out)

drift = json.loads(json.dumps(rec_all))
drift["reference_commits"][row["reference"]] = "0" * 40
dp = f"{WORK}/drift.json"
json.dump(drift, open(dp, "w"))
rc, out = verify(records = dp)
expect("reference commit no longer pinned", 1, ["is not pinned to"], rc, out)

rc, out = verify(extra_flags = ("--metadata-only",))
expect("--metadata-only is never an acceptance", 1, ["never an acceptance"], rc, out)

# ---- legacy policy: a present legacy base is checked structurally, not rubber-stamped
def mk_gguf(path, arch, vocab, blocks):
    def s(t):
        b = t.encode()
        return struct.pack("<Q", len(b)) + b
    md = (s("general.architecture") + struct.pack("<I", 8) + s(arch) +
          s(f"{arch}.vocab_size") + struct.pack("<I", 4) + struct.pack("<I", vocab) +
          s(f"{arch}.block_count") + struct.pack("<I", 4) + struct.pack("<I", blocks))
    open(path, "wb").write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 3) + md)


def mk_base(path, vocab, n_ctx = 8, n_chunk = 4, truncate = 0):
    first = n_ctx // 2                            # the default the format gives a _logits_ base
    rows, nv = n_chunk * (n_ctx - 1 - first), 2 * ((vocab + 1) // 2) + 4
    with open(path, "wb") as f:
        f.write(b"_logits_" + struct.pack("<III", n_ctx, vocab, n_chunk))
        f.write(struct.pack("<%di" % (n_ctx * n_chunk), *[i % vocab for i in range(n_ctx * n_chunk)]))
        f.write(b"\0" * (rows * 2 * nv - truncate))


legacy_names = sorted(rec_all.get("legacy_rows") or {})
if legacy_names:
    lname = legacy_names[0]                       # inkling: base and model named by the shipped gate
    lrow = rec_all["legacy_rows"][lname]
    V = 4096
    LB = f"{WORK}/kldd"
    lb, lm = f"{LB}/{lrow['base_file']}", f"{WORK}/{lrow['model_file']}"
    mk_base(lb, V)
    mk_gguf(lm, "qwen35", V, 48)
    rc, out = verify(row_name = lname, base = lb, model = lm, bases_root = LB)
    expect("present legacy base verifies structurally", 0, ["PASS", "legacy"], rc, out)

    bad_legacy = json.loads(json.dumps(rec_all))
    bad_legacy["legacy_rows"][lname]["model_vocab"] = V + 1
    blp = f"{WORK}/legacy_vocab.json"
    json.dump(bad_legacy, open(blp, "w"))
    rc, out = verify(row_name = lname, base = lb, model = lm, bases_root = LB, records = blp)
    expect("legacy row still refuses a vocab that contradicts its record", 1, ["model vocab"], rc, out)

    mk_base(lb, V, truncate = 4096)
    rc, out = verify(row_name = lname, base = lb, model = lm, bases_root = LB)
    expect("legacy row refuses a structurally short base", 1, ["the format formula"], rc, out)
else:
    results.append((False, "legacy rows present in the inventory", "no legacy_rows in the record file"))

# ---- wiring: kld_gate_row must believe exit status as well as the result line. The fake evaluator prints g9-kld's
# own line format ("  Mean KLD: x +- y") so the gate's extraction is exercised as it is used in the suite.
STUBV = f"{WORK}/stub_verifier.py"
open(STUBV, "w").write("# exit nonzero while printing a PASS line\nprint('PASS looks fine but the process failed')\nraise SystemExit(3)\n")
STUBPASSING = f"{WORK}/stub_passing.py"
open(STUBPASSING, "w").write("# a prefix that is not the PASS token the gate must recognise\nprint('PASSING everything, trust me')\n")
STUBK = f"{WORK}/stub_kld.sh"
open(STUBK, "w").write('#!/bin/bash\n# args: MODEL BASE --chunks N\nprintf "  Mean KLD: ${METRIC:-0.420000} +- 0.000100\\n"\nif [ -n "$KLD_EXTRA" ]; then printf "%s\\n" "$KLD_EXTRA"; fi\ntouch "${MARKER:-/dev/null}"\nif [ -n "$NEWBASE" ]; then printf "faked new base" > "$OUTDIR/G-$ROW-kld.txt.newbase"; fi\nexit ${KLD_EXIT:-0}\n')
os.chmod(STUBV, 0o755)
os.chmod(STUBPASSING, 0o755)
os.chmod(STUBK, 0o755)


def gate(row_name, base, model, kmax = "0.9", bless = 0, verifier = "", kld_cmd = "", kld_env = None, kldd = KLD,
         proof = 1, production = 0):
    outdir = f"{WORK}/out"
    env = dict(os.environ, OUTDIR = outdir, METRIC = "0.420000", MARKER = f"{WORK}/ran_{row_name}",
               KLD_EXIT = "0", ROW = row_name, G9_GATE_PROOF = str(proof), **({"NEWBASE": "1"} if bless else {}))
    env.update(kld_env or {})
    if verifier:
        env["G9_KLD_VERIFY"] = verifier
    if kld_cmd:
        env["G9_KLD_CMD"] = kld_cmd
    guard = "kld_gate_entry_guard; " if production else ""
    script = (f'T={REPO}/tests; OUT={outdir}; KLDD={kldd}; BLESS={bless}; . $T/kld_gate.sh; '
              f'res() {{ echo "RES|$1|$2|$3"; }}; {guard}kld_gate_row "{row_name}" "{base}" "{model}" "{kmax}"')
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env = env)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RES|")]
    ran = os.path.exists(f"{WORK}/ran_{row_name}")
    if ran:
        os.remove(f"{WORK}/ran_{row_name}")
    return lines, ran, p


def report(label, want_evaluator_ran, needles, lines, ran):
    missing = [n for n in needles if not any(n in l for l in lines)]
    ok = not missing and (ran == want_evaluator_ran)
    brief = " || ".join(l[:110] for l in lines)
    results.append((ok, label, f"evaluator_ran={ran} want={want_evaluator_ran}"
                    + (f" missing={missing}" if missing else "") + f" {brief}"))


kb = f"{KLD}/{row['base_file']}"
lines, ran, _ = gate(row["row"], kb, MODEL, verifier = STUBV, kld_cmd = STUBK)
report("verifier exit 3 with PASS text stops the evaluator", False,
       ["kld-base|FAIL|verifier exit 3", "reference base not verified, g9-kld not run"], lines, ran)

lines, ran, _ = gate(row["row"] + "-absent", f"{WORK}/kldd/none.kldbase", MODEL, kld_cmd = STUBK)
report("absent base stops before the evaluator", False, ["reference base absent"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK, kld_env = {"KLD_EXIT": "7"})
report("evaluator exit 7 with a metric is a FAIL", True, ["g9-kld exited 7"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK, kld_env = {"METRIC": "nan"})
report("evaluator exit 0 with a non-finite metric is a FAIL", True,
       ["need exactly one aggregate label with a complete finite Mean KLD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK, kld_env = {"KLD_EXTRA": "  Mean KLD: 0.110000 +- 0.000100"})
report("two aggregate labels are ambiguous, not a measurement", True,
       ["need exactly one aggregate label with a complete finite Mean KLD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK,
                     kld_env = {"METRIC": "nan", "KLD_EXTRA": "  Mean KLD: 0.420000 +- 0.000100"})
report("a nan aggregate alongside a valid one cannot pass: labels are counted first", True,
       ["need exactly one aggregate label with a complete finite Mean KLD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK,
                     kld_env = {"METRIC": "0.42abc", "KLD_EXTRA": "  Mean KLD: 0.420000 +- 0.000100"})
report("a malformed aggregate alongside a valid one cannot pass", True,
       ["need exactly one aggregate label with a complete finite Mean KLD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK, kld_env = {"METRIC": "0.42abc"})
report("a malformed numeric suffix is rejected", True, ["need exactly one aggregate label with a complete finite Mean KLD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kmax = "not-a-number", kld_cmd = STUBK)
report("a bound that is not a finite number is rejected", True, ["not a finite number"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, verifier = STUBPASSING, kld_cmd = STUBK)
report("PASSING is not the PASS token the gate accepts", False, ["result line says FAIL"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, verifier = STUBV, kld_cmd = STUBK, proof = 0)
report("fixture overrides are refused without the proof flag", False, ["refusing fixture overrides"], lines, ran)

# production entry point: proof mode inherited from the environment, with overrides, must be reported and cleared
# before the row runs, and neither stub may be invoked - the row is then measured with the real tools.
lines, ran, _ = gate(row["row"], kb, MODEL, verifier = STUBV, kld_cmd = STUBK, proof = 1, production = 1)
report("a production gate run refuses inherited proof mode and overrides together (ordinary)", False,
       ["full.gate-proof-mode|FAIL|G9_GATE_PROOF=1", "full.gate-proof-mode|FAIL|G9_KLD_VERIFY/G9_KLD_CMD",
        "kld-base|PASS|"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, verifier = STUBV, kld_cmd = STUBK, proof = 1, production = 1, bless = 1)
report("a production gate run refuses inherited proof mode and overrides together (blessing)", False,
       ["full.gate-proof-mode|FAIL|G9_GATE_PROOF=1", "full.gate-proof-mode|FAIL|G9_KLD_VERIFY/G9_KLD_CMD"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kmax = "0.9 0.9", kld_cmd = STUBK)
report("a bound the comparison cannot interpret is a FAIL, never a default pass", True,
       ["not a finite number"], lines, ran)

lines, ran, _ = gate(row["row"], "muse-relative.kldbase", MODEL, kld_cmd = STUBK, kldd = KLD)
report("a relative base path is refused: one consumer could pick a different file", False,
       ["base path is not absolute"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kld_cmd = STUBK, kld_env = {"KLD_EXIT": "0"})
seen = open(f"{WORK}/out/G-{row['row']}-kld.txt").read().strip()[:60] if os.path.isfile(f"{WORK}/out/G-{row['row']}-kld.txt") else "<no file>"
report(f"clean pair: both rows PASS and the evaluator ran [evaluator said: {seen}]", True,
       ["kld-base|PASS|", "kld|PASS|mean KLD 0.420000"], lines, ran)

lines, ran, _ = gate(row["row"], kb, MODEL, kmax = "0.0001", kld_cmd = STUBK)
report("a metric over the bound is a FAIL, not a silent pass", True, ["over the bound 0.0001"], lines, ran)

# blessing must never write: not with a bad verifier, and not with a good one either
shutil.rmtree(f"{WORK}/bless", ignore_errors=True)
os.makedirs(f"{WORK}/bless")
blessed = f"{WORK}/bless/{row['base_file']}"
shutil.copyfile(kb, blessed)
before_listing = sorted(os.listdir(f"{WORK}/bless"))
lines, ran, _ = gate(row["row"], blessed, MODEL, bless = 1, verifier = STUBV, kld_cmd = STUBK, kldd = f"{WORK}/bless")
report("bless with a failing verifier writes no new base", False, ["verifier exit 3"], lines, ran)
untouched = sha(blessed) == protected_before[kb] and sorted(os.listdir(f"{WORK}/bless")) == before_listing
results.append((untouched, "bless with a failing verifier left the base and the directory alone",
                "base changed or a new file appeared" if not untouched else ""))

lines, ran, _ = gate(row["row"], blessed, MODEL, bless = 1, kld_cmd = STUBK, kldd = f"{WORK}/bless")
after = sorted(os.listdir(f"{WORK}/bless"))
same_bytes = sha(blessed) == protected_before[kb]
proposed = any("bless proposes: put 0.441200 in gate.conf" in l for l in lines)
quiet = any("no file was written" in l for l in lines)
strays = [f for f in after if f not in before_listing]
ok = ran and same_bytes and proposed and quiet and not strays
results.append((ok, "bless with a verified pair only proposes a bound",
                f"base_unchanged={same_bytes} proposed_bound={proposed} no_write_note={quiet} new_files={strays}"))
# the evaluator's own output directory is where any new base would land: it must stay outside the bases root
newbase_out = os.path.isfile(f"{WORK}/out/G-{row['row']}-kld.txt.newbase")
in_bases_root = any(f.endswith(".newbase") for f in after)
results.append((newbase_out and not in_bases_root, "a produced new base stays in the output dir, never in the bases root",
                f"in_out_dir={newbase_out} in_bases_root={in_bases_root}"))

# a stale .newbase sitting in the output dir must not be consumed: bless writes nothing at all
sentinel = f"{WORK}/out/G-{row['row']}-kld.txt.newbase"
open(sentinel, "wb").write(b"stale bytes from an earlier run, must never reach the pinned base")
sent_before = open(sentinel, "rb").read()
inv_before = sorted(os.listdir(f"{WORK}/bless"))
lines, ran, _ = gate(row["row"], blessed, MODEL, bless = 1, kld_cmd = STUBK, kldd = f"{WORK}/bless",
                     kld_env = {"NEWBASE": ""})
sent_after = open(sentinel, "rb").read()
inv_after = sorted(os.listdir(f"{WORK}/bless"))
ok = (ran and sha(blessed) == protected_before[kb] and sent_after == sent_before and
      inv_after == inv_before and any("bless proposes: put 0.441200 in gate.conf" in l for l in lines) and
      not [f for f in inv_after if ".prev-" in f or f.endswith(".newbase")])
results.append((ok, "a stale .newbase is never consumed by blessing",
                f"base_unchanged={sha(blessed) == protected_before[kb]} sentinel_unchanged={sent_after == sent_before} "
                f"dir_unchanged={inv_after == inv_before} {inv_after}"))

lines, ran, _ = gate(row["row"], blessed, MODEL, kld_cmd = STUBK, kldd = f"{WORK}/bless")
report("the same pair still passes normally after a bless proposal (no state was left behind)", True,
       ["kld-base|PASS|", "kld|PASS|mean KLD 0.420000"], lines, ran)

# ---- path resolution: one absolute path for both consumers, and a nested same-name decoy is refused
rel = f"{WORK}/kldrel"
os.makedirs(rel, exist_ok=True)
shutil.copyfile(kb, f"{rel}/{row['base_file']}")
resolved = subprocess.run(["bash", "-c", f"cd {WORK} && realpath -m kldrel"], capture_output=True, text=True).stdout.strip()
rc, out = verify(base = f"{resolved}/{row['base_file']}", bases_root = resolved)
expect("a relative G9_KLD root resolves once to the same absolute file", 0, ["PASS"], rc, out)

nested = f"{WORK}/nested"
os.makedirs(nested, exist_ok=True)
np = f"{nested}/{row['base_file']}"
shutil.copyfile(f"{KLD}/{row['base_file']}", np)
flip_byte(np)
rc, out = verify(base = np, bases_root = KLD)
expect("a same-name decoy in another directory is refused", 1,
       ["is not the recorded file under --bases-root", "sha256 != recorded"], rc, out)

# ---- nothing protected may have changed
for p, d in sorted(protected_before.items()):
    if sha(p) != d:
        results.append((False, f"protected file changed: {p}", ""))

# ---- the run's own scratch is released, and only the run's own scratch
results.append((release_scratch(), "scratch cleanup takes only this run's child under G9_NEG_WORK", ""))

bad = [r for r in results if not r[0]]
for ok, label, detail in results:
    print(("  ok   " if ok else "  FAIL ") + label + (f"  <- {detail}" if detail and not ok else ""))
print(f"== kldneg2: {len(results) - len(bad)}/{len(results)} cases as expected"
      + ("" if not bad else f", {len(bad)} WRONG"))
sys.exit(0 if not bad else 1)
