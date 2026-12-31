#!/usr/bin/env python3
"""Record the provenance of a KLD reference base as a managed row in tests/kld.records.json.

  kldrecord.py --records FILE --row GATE_ROW --base PATH --model-abs PATH --model-id ID
               [--prov SIDEcar] [--repo-root DIR] [--ref-root DIR] [--reference LABEL]
               [--reference-commit SHA] [--no-model-hash]

Host-independent by construction: base and model are stored as file names under roots the caller supplies, the model is
also named by its Hugging Face repository and pinned revision from approved.tsv, the corpus is a repo-relative path,
reference files are paths relative to --ref-root, and the generating machine stays in the sidecar, never in the pinned
record. Values carried by the sidecar are re-checked against what is on disk now: a base or model that changed since
generation is refused rather than re-pinned silently. A split model (split.count > 1) is bound as its complete
ordered shard set: every part beside part 1 is recorded with its own length and digest, and an absent part
refuses the record.
"""
import argparse, hashlib, json, os, re, shlex, struct, subprocess, sys

MAGICS = ("_logits_", "_logtail")


def sha256(path, block = 1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def parse_prov(path):
    """Sidecars are key=value lines; some lines hold several pairs, cmd= keeps its whole remainder, reference= keeps
    the release label that follows it, and reference_binary= keeps its whole remainder so a path with spaces survives.
    A reference_binary= remainder that holds further key=value pairs is refused as ambiguous."""
    d = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith("cmd="):
            d["cmd"] = line[4:]
            continue
        if line.startswith("reference_binary="):
            rest = line[len("reference_binary="):]
            if any("=" in p for p in rest.split()[1:]):
                sys.exit(f"kldrecord: ambiguous reference_binary= line: {line!r}; reference_binary= must be the "
                         "whole remainder of a standalone line - a path with spaces is kept, but further "
                         "key=value pairs after it are refused as ambiguous")
            d["reference_binary"] = rest
            continue
        parts, i = line.split(), 0
        while i < len(parts):
            if "=" not in parts[i]:
                i += 1
                continue
            k, v = parts[i].split("=", 1)
            i += 1
            if k == "reference":
                tail = []
                while i < len(parts) and "=" not in parts[i]:
                    tail.append(parts[i])
                    i += 1
                v = (v + " " + " ".join(tail)).strip()
            d[k] = v
    return d


def base_geometry(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic.decode("latin-1") not in MAGICS:
            sys.exit(f"kldrecord: {path}: magic {magic!r} is not one of {list(MAGICS)}")
        n_ctx, n_vocab, n_chunk = struct.unpack("<III", f.read(12))
        ntok, first, left, bad = n_ctx * n_chunk, None, n_ctx * n_chunk, 0
        while left:
            take = min(1 << 18, left)
            buf = f.read(4 * take)
            if len(buf) != 4 * take:
                sys.exit(f"kldrecord: {path}: truncated token array")
            for t in struct.unpack("<%di" % take, buf):
                if t < 0 or t >= n_vocab:
                    bad += 1
            left -= take
        if magic == b"_logtail":
            b = f.read(4)
            if len(b) != 4:
                sys.exit(f"kldrecord: {path}: truncated tail field")
            first = struct.unpack("<i", b)[0]
    if first is None:
        first = n_ctx // 2
    rows = n_chunk * (n_ctx - 1 - first)
    nv = 2 * ((n_vocab + 1) // 2) + 4
    exp = 20 + 4 * ntok + (4 if magic == b"_logtail" else 0) + rows * 2 * nv
    if bad:
        sys.exit(f"kldrecord: {path}: {bad} token id(s) outside [0, {n_vocab})")
    if rows < 1:
        sys.exit(f"kldrecord: {path}: degenerate geometry")
    return dict(magic=magic.decode(), n_ctx=n_ctx, n_vocab=n_vocab, n_chunk=n_chunk, ntok=ntok,
                first=first, rows=rows, nv=nv, expected_bytes=exp)


def gguf_head(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kldverify import read_gguf_head
    errs = []
    h = read_gguf_head(path, errs)
    if h is None:
        sys.exit(f"kldrecord: {path}: model header rejected: " + "; ".join(errs))
    return h


def approved_entry(model_path):
    """Repository and pinned revision this model came from, read from the inventory named by G9_APPROVED (repo,
    revision, path, bytes, sha256). Read at recording time only: what lands in the record is the repository and commit,
    not a host path. G9_APPROVED is optional: when unset the caller notes the absence and no inventory is consulted;
    a missing or unreadable inventory is a hard error. An inventory that holds no row for this model yields empty and
    the caller refuses the record, so an explicit but unusable inventory never drops the provenance silently."""
    p = os.environ.get("G9_APPROVED", "")
    if not p:
        return {}
    if not os.path.isfile(p):
        sys.exit(f"kldrecord: G9_APPROVED names an inventory that is not on disk: {p}")
    try:
        lines = open(p).read().splitlines()
    except OSError as e:
        sys.exit(f"kldrecord: G9_APPROVED names {p} but it cannot be read: {e}")
    for line in lines:
        c = line.rstrip("\n").split("\t")
        if len(c) >= 5 and c[2] == model_path:
            try:
                nbytes = int(c[3])
            except ValueError:
                sys.exit(f"kldrecord: G9_APPROVED row for {model_path} has a non-numeric byte count: {c[3]!r}")
            return dict(model_repo=c[0], model_revision=c[1], model_upstream_sha256=c[4], model_bytes=nbytes)
    return {}


def normalize_params(cmd):
    """Derive params_normalized from the raw generation command recorded in the sidecar. Each known path flag keeps
    its flag and has only its operand replaced with a documented logical placeholder - MODEL is the model file the
    gate is handed, CORPUS the corpus file, BASE the KLD base output. This is not a general CLI parser: only the
    documented forms are recognized.

    Supported separate forms: "-m/--model PATH", "-f/--file PATH", "--kl-divergence-base PATH". Supported attached
    long forms: "--model=PATH", "--file=PATH", "--kl-divergence-base=PATH". The vendor accepts --model and --file as
    aliases for -m and -f, so they are normalized the same way rather than retaining an absolute path.

    Refused before any record is written: malformed quoting; a path flag with no operand at the end of the command or
    with an empty operand; an option-shaped operand, meaning a path flag followed by another option such as "-m -fa"
    where the path is missing; and an attached short absolute path such as "-m/mnt/..." or "-f/mnt/...". Legitimate
    options that merely start with -m or -f, such as "-fa 0", are preserved. Every other token - unrelated options,
    quoted tokens and empty arguments - is preserved and re-serialized with shlex.quote so the argv round-trips:
    tokens that need quoting are re-quoted, empty argv entries stay empty argv entries, and the token order is kept."""
    path_flags = {"-m": "MODEL", "--model": "MODEL", "-f": "CORPUS", "--file": "CORPUS",
                  "--kl-divergence-base": "BASE"}
    attached_long = {"--model=": "MODEL", "--file=": "CORPUS", "--kl-divergence-base=": "BASE"}
    try:
        toks = shlex.split(cmd)
    except ValueError as e:
        sys.exit(f"kldrecord: the sidecar cmd= line has malformed quoting ({e}); refusing to normalize instead "
                 "of storing the raw command with host paths")
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in path_flags:
            if i + 1 >= len(toks):
                sys.exit(f"kldrecord: the sidecar cmd= line ends with the path flag {t} and no operand; "
                         "refusing to normalize")
            nxt = toks[i + 1]
            if nxt == "":
                sys.exit(f"kldrecord: the sidecar cmd= line gives the path flag {t} an empty operand; "
                         "refusing to normalize")
            if nxt.startswith("-"):
                sys.exit(f"kldrecord: the sidecar cmd= line gives the path flag {t} an option-shaped operand "
                         f"({nxt}) instead of a path; refusing to normalize")
            out.append(t)
            out.append(path_flags[t])
            i += 2
            continue
        prefix = next((p for p in attached_long if t.startswith(p)), "")
        if prefix:
            if t == prefix:
                sys.exit(f"kldrecord: the sidecar cmd= line gives {prefix[:-1]} an empty operand; "
                         "refusing to normalize")
            out.append(prefix + attached_long[prefix])
            i += 1
            continue
        if t.startswith("-m/") or t.startswith("-f/"):
            sys.exit(f"kldrecord: the sidecar cmd= line uses the attached short absolute path {t}; only the "
                     "separate forms -m/--model PATH, -f/--file PATH and --kl-divergence-base[=]PATH are "
                     "supported")
        out.append(shlex.quote(t))
        i += 1
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--row", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model-abs", required=True)
    ap.add_argument("--model-id", required=True, help="logical id used in the model inventory")
    ap.add_argument("--prov")
    ap.add_argument("--repo-root", default="")
    ap.add_argument("--ref-root", default="")
    ap.add_argument("--corpus", default="tests/longprompt.txt")
    ap.add_argument("--reference", default="", help="reference release label, default: from the sidecar")
    ap.add_argument("--reference-commit", default="")
    ap.add_argument("--no-model-hash", action="store_true")
    a = ap.parse_args()
    repo_root = a.repo_root or os.path.dirname(os.path.dirname(os.path.abspath(a.records)))
    ref_root = a.ref_root or os.environ.get("G9_REF_ROOT", "")
    if not ref_root or not os.path.isdir(ref_root):
        sys.exit(f"kldrecord: reference pinning needs an existing --ref-root (or G9_REF_ROOT); got {ref_root!r} "
                 "- refusing before any hashing or record write, with no cwd-relative fallback")

    g = base_geometry(a.base)
    real = os.path.getsize(a.base)
    if real != g["expected_bytes"]:
        sys.exit(f"kldrecord: {a.base}: length {real} != the format formula {g['expected_bytes']}")
    base_digest = sha256(a.base)
    gm = gguf_head(a.model_abs)
    if gm["vocab_size"] != g["n_vocab"]:
        sys.exit(f"kldrecord: base vocab {g['n_vocab']} does not belong to model {a.model_abs} "
                 f"(logical vocab {gm['vocab_size']}, storage {gm.get('vocab_storage')})")
    model_digest = "" if a.no_model_hash else sha256(a.model_abs)

    shard_fields = {}
    split_count = gm.get("split_count", 1)
    if split_count > 1:
        if gm.get("split_no", 0) != 0:
            sys.exit(f"kldrecord: {a.model_abs} is part {gm['split_no'] + 1} of {split_count}; record from "
                     "part 1, the file the gate is handed and the loader opens first")
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", os.path.basename(a.model_abs))
        if not m or int(m.group(2)) != 1 or int(m.group(3)) != split_count:
            sys.exit(f"kldrecord: {a.model_abs} is a {split_count}-shard model but its name is not "
                     f"<stem>-00001-of-{split_count:05d}.gguf; the sibling set cannot be derived")
        stem, mdir = m.group(1), os.path.dirname(os.path.abspath(a.model_abs))
        shards = []
        for k in range(1, split_count + 1):
            pf = a.model_abs if k == 1 else os.path.join(mdir, "%s-%05d-of-%05d.gguf" % (stem, k, split_count))
            if not os.path.isfile(pf):
                sys.exit(f"kldrecord: insufficient multi-shard evidence: part {k} of {split_count} is absent: {pf}")
            shards.append(dict(part=k, file=os.path.basename(pf), bytes=os.path.getsize(pf),
                               sha256=model_digest if k == 1 else ("" if a.no_model_hash else sha256(pf))))
        shard_fields = dict(model_split_count=split_count, model_shards=shards)

    prov = parse_prov(a.prov) if a.prov and os.path.isfile(a.prov) else {}
    if prov:
        if prov.get("base_sha256") and prov["base_sha256"] != base_digest:
            sys.exit(f"kldrecord: {a.base}: bytes changed since the sidecar was written "
                     f"({prov['base_sha256'][:16]} != {base_digest[:16]})")
        if prov.get("model_sha256") and model_digest and prov["model_sha256"] != model_digest:
            sys.exit(f"kldrecord: model bytes changed since the sidecar was written: {a.model_abs}")
        if prov.get("model") and os.path.realpath(prov["model"]) != os.path.realpath(a.model_abs):
            print(f"kldrecord: note: sidecar names {prov['model']}, recording {a.model_abs}")
    ref_label = a.reference or (prov.get("reference", "").split()[-1] if prov.get("reference") else "")
    if not ref_label:
        sys.exit("kldrecord: no reference label: pass --reference or give a sidecar")
    if os.path.isabs(ref_label) or os.sep in ref_label or ".." in ref_label.split(os.sep):
        sys.exit(f"kldrecord: the reference label {ref_label!r} is not a plain name; refusing: a label with a "
                 "path separator or .. cannot stay inside --ref-root")

    rec = {"format": "g9-kld-records/2"}
    if os.path.isfile(a.records):
        try:
            rec = json.load(open(a.records))
        except Exception as e:
            sys.exit(f"kldrecord: {a.records} unreadable: {e}")
    rec.setdefault("records", [])
    rec.setdefault("legacy_rows", {})
    rec.setdefault("reference_commits", {})
    if a.reference_commit:
        rec["reference_commits"][ref_label] = a.reference_commit
    elif not rec["reference_commits"].get(ref_label):
        sys.exit(f"kldrecord: reference {ref_label} has no pinned commit: pass --reference-commit")
    cpath = os.path.join(repo_root, a.corpus)
    rec.setdefault("corpus_repo_path", a.corpus)
    rec["corpus_sha256"] = sha256(cpath) if os.path.isfile(cpath) else ""
    if prov.get("corpus_sha256") and prov["corpus_sha256"] != rec["corpus_sha256"]:
        sys.exit("kldrecord: the corpus on disk no longer matches the corpus the base was generated with")
    env = os.path.join(repo_root, "scripts", "local.env")
    if os.path.isfile(env):
        for line in open(env):
            if line.startswith("G9_IMAGE="):
                rec["image"] = line.split("=", 1)[1].strip()
    rev = subprocess.run(["git", "-C", repo_root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    rb = prov.get("reference_binary", "")
    root_real = os.path.realpath(ref_root)
    rb_rel = ""
    if rb:
        if not os.path.isabs(rb):
            sys.exit(f"kldrecord: reference binary {rb} is not an absolute path; refusing to pin it "
                     "(no cwd-relative fallback)")
        rb_real = os.path.realpath(rb)
        if not rb_real.startswith(root_real + os.sep):
            sys.exit(f"kldrecord: reference binary {rb} is not under --ref-root {ref_root}; refusing a path "
                     "that escapes the root (absolute, traversing or symlinked out)")
        rb_rel = os.path.relpath(rb_real, root_real)
    tar = os.path.join(ref_root, ref_label + ".tar.gz")
    if os.path.isfile(tar) and not os.path.realpath(tar).startswith(root_real + os.sep):
        sys.exit(f"kldrecord: the reference tarball {tar} resolves outside --ref-root {ref_root} (a symlink "
                 "escaping the root); refusing")
    r = dict(row=a.row, name=os.path.basename(a.base)[: -len(".kldbase")] if a.base.endswith(".kldbase") else os.path.basename(a.base),
             policy="managed", base_file=os.path.basename(a.base), base_bytes=real, base_sha256=base_digest, **g,
             model_id=a.model_id, model_file=os.path.basename(a.model_abs),
             model_arch=gm["arch"], model_vocab=gm["vocab_size"], model_vocab_source=gm["vocab_source"],
             model_vocab_storage=gm.get("vocab_storage"),
             model_block_count=gm["n_block"], model_sha256=model_digest,
             reference=ref_label, reference_commit=rec["reference_commits"][ref_label],
             reference_binary_rel=rb_rel,
             reference_binary_sha256=sha256(rb) if rb and os.path.isfile(rb) else "",
             reference_tarball_rel=os.path.relpath(tar, ref_root) if os.path.isfile(tar) else "",
             reference_tarball_sha256=prov.get("reference_tarball_sha256", ""),
             backend=prov.get("backend", ""), placement=prov.get("placement", ""),
             params_normalized=normalize_params(prov.get("cmd", "")), corpus_sha256=rec["corpus_sha256"],
             rc=int(prov.get("rc", -1)), seconds=prov.get("seconds"), generated_utc=prov.get("generated_utc", ""),
             source_revision=rev, image=rec.get("image", ""),
             generation_host="see the sidecar beside the base; not pinned here", **shard_fields)
    if r["reference_tarball_rel"] and prov.get("reference_tarball_sha256") and \
            sha256(os.path.join(ref_root, r["reference_tarball_rel"])) != prov["reference_tarball_sha256"]:
        sys.exit(f"kldrecord: {r['reference_tarball_rel']} no longer matches the recorded tarball digest")
    if r["reference_binary_sha256"] == "":
        print(f"kldrecord: note: no reference binary on disk for {a.row}: its digest cannot be pinned")
    if not os.environ.get("G9_APPROVED", ""):
        print("kldrecord: note: G9_APPROVED not set; the model repository/revision are not pinned from an inventory")
    else:
        entry = approved_entry(os.path.realpath(a.model_abs)) or approved_entry(a.model_abs)
        if not entry:
            sys.exit(f"kldrecord: G9_APPROVED names {os.environ['G9_APPROVED']} but it has no row for "
                     f"{a.model_abs}; refusing to record without the pinned repository/revision")
        r.update(entry)
    rec["records"] = [x for x in rec["records"] if x.get("row") != a.row] + [r]
    rec["legacy_rows"].pop(a.row, None)
    json.dump(rec, open(a.records, "w"), indent=1, sort_keys=True)
    shard_note = f", {split_count}-shard ordered set bound" if split_count > 1 else ""
    print(f"kldrecord: {a.row}: base {r['base_bytes']} B {r['base_sha256'][:16]}, "
          f"model {r['model_file']} {r['model_arch']} vocab {r['model_vocab']} blocks {r['model_block_count']} "
          f"{'digest ' + r['model_sha256'][:16] if r['model_sha256'] else 'NOT HASHED (--no-model-hash)'}{shard_note}, "
          f"ref {r['reference']} {r['reference_commit'][:10]} binary {r['reference_binary_sha256'][:16] or '-'}")
    print(f"           {os.path.basename(a.records)}: {len(rec['records'])} managed, {len(rec['legacy_rows'])} legacy rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
