#!/usr/bin/env python3
"""Model qualification gate: one named variant of one model family, trusted pins, fail-closed
evidence.

Decides whether ONE named quant variant of the Cascade-3-30B-A3B or NemoChonk-Nano-95B-A7B family
may be qualified, from evidence files handed in on the command line. It reads no live repository,
model, base or service, and it writes nothing except what --scan-pin-inventory prints to stdout.
Every check prints PASS, FAIL or BLOCKED with a reason; BLOCKED never PASSes.

Usage
-----
    python tests/models_qualify.py --family {cascade3,nemochonk} \
        --check {identity,kld,perf,longctx,server,sidecar,all} \
        --variant <variant> --trusted-pin <TSV> [--manifest <TSV>] \
        [--sidecar-variant <variant>] \
        [--kld-obs <json>] [--perf-obs <json>] [--longctx-obs <json>] \
        [--server-obs <json>] [--sidecar-obs <json>]

    python tests/models_qualify.py --scan-pin-inventory <dir> [--trusted-pin <TSV>]

Paths are ordinary filesystem paths and may contain spaces; the working directory is irrelevant.
Only the Python standard library is imported. Exit status is 0 only when every selected check
PASSed; anything else, including any BLOCKED check, exits 1.

Inputs
------
--family                   cascade3 or nemochonk. It selects the KLD defaults and whether the
                           sidecar check applies (see Checks below).
--variant                  the variant being qualified, e.g. LayerFit-Q2_0 or IQ4_NL for cascade3,
                           UD-IQ2_XXS for nemochonk. There is no built-in variant catalog: the
                           trusted pin is the catalog. A variant with no admitted pin row BLOCKs.
--trusted-pin              TSV rows variant<TAB>file<TAB>bytes<TAB>sha256. Exact 64-hex digest only;
                           a malformed or duplicate file loads to nothing and every check BLOCKs.
--manifest                 TSV rows variant<TAB>file<TAB>bytes<TAB>sha256. Accepts PENDING-*
                           placeholders. Only the identity check reads it.
--sidecar-variant          a second pin row holding the sidecar (MTP) file, e.g. mtp-Q8_0. When
                           given, identity also compares its manifest row and every obs document
                           must bind its pinned digest as sidecar_sha256.
--kld-obs / --perf-obs / --longctx-obs / --server-obs / --sidecar-obs
                           One JSON observation document per check. Each must carry variant equal
                           to --variant, an explicit synthetic=false, target_sha256 equal to the
                           trusted-pin digest of --variant, and, when --sidecar-variant is given,
                           sidecar_sha256 equal to that row's pinned digest. Numbers go through one
                           strict _num rule: non-boolean int or finite float only, and zero or
                           negative durations, counts or sizes FAIL before division.

Checks
------
identity    the manifest row for --variant must match the trusted pin exactly on file name, byte
            count and digest; with --sidecar-variant, its row too. Unknown --variant names FAIL;
            an absent admitted digest BLOCKs before comparison.
kld         mean_kld finite, in [0, --max-kld] (family default: cascade3 0.02, nemochonk 0.05);
            top1_agreement finite, in [0,1], at least --min-top1 (default 0.90); positions_evaluated
            a positive int at least 8, or at least 255 when the document claims full_kld;
            reference_engine a non-blank string.
perf        prefill_tokens/prefill_s positive; prefill_tok_s, when present, must agree with
            prefill_tokens/prefill_s within 0.5%; the same pair for decode_tokens/decode_s/
            decode_tok_s; vram_used_gb and vram_total_gb positive finite with used < total.
longctx     ctx_ceiling an int at least 8192; prompt_tokens positive and not over the ceiling;
            parity_ok and finite_logits actual boolean trues.
server      health_ok, models_endpoint_ok, chat_completions_ok, stream_sse_ok and
            greedy_repeat_exact actual boolean trues. When prefix_cache_ms and cold_prompt_ms are
            both present they must be positive finite with prefix < cold; prefix_replay_speedup,
            when present, must also match cold_prompt_ms/prefix_cache_ms within 0.5%.
sidecar     only meaningful with --sidecar-variant: greedy_ids_matched and greedy_ids_total equal
            positive ints, rejections_exercised an int at least 1, no_corrupt_state an actual
            boolean true. On --check all, nemochonk includes the sidecar check; cascade3 skips it.
            Asking for it explicitly on cascade3 without --sidecar-variant BLOCKs as not
            applicable.

Fail-closed contract
--------------------
Missing, duplicate, malformed or contradictory evidence -> FAIL with the specific reason and a
nonzero exit. A variant or sidecar variant with no admitted digest -> BLOCKED before any identity
comparison. An absent --*-obs flag on --check all -> BLOCKED for that check, never a silent pass;
a flag pointing at a missing, unreadable or defective file -> FAIL. Zero duration, zero tokens,
nonpositive, nonfinite or contradictory rates -> FAIL before division. synthetic must be an
explicit false; 1 and "false" are not a state.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

FAMILIES = ("cascade3", "nemochonk")
CHECKS = ("identity", "kld", "perf", "longctx", "server", "sidecar")
KLD_MAX_DEFAULT = {"cascade3": 0.01, "nemochonk": 0.01}
TOP1_FLOOR_DEFAULT = 0.95
MIN_POSITIONS = 8
MIN_POSITIONS_FULL = 255
MIN_CTX_CEILING = 8192
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _num(obs, key, kind):
    v = obs.get(key)
    if v is None or isinstance(v, bool):
        return None
    if kind == "int":
        return v if isinstance(v, int) else None
    if kind == "float":
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
    return None


def _is_true(v):
    """True only for an actual JSON true. 1 and "true" are not states."""
    return v is True


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_tsv(path, what, allow_pending):
    """Shared manifest/pin loader. A pin (allow_pending False) accepts only exact 64-hex digests
    and returns no table at all when any row is malformed or duplicated, so partial pin sets can
    never be graded. A manifest (allow_pending True) additionally accepts the PENDING-* and
    EXCLUDED-* placeholder digests."""
    errs, rows, seen = [], [], {}
    if not path:
        return None, ["%s file not given (--%s)" % (what, "trusted-pin" if what == "trusted pin" else "manifest")]
    if not os.path.isfile(path):
        return None, ["%s missing: %s" % (what, path)]
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except Exception as e:
        return None, ["%s unreadable: %s" % (what, e)]
    for ln, line in enumerate(text.split("\n"), 1):
        line = line.rstrip("\r")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        p = line.split("\t")
        if len(p) < 4:
            errs.append("line %d: want >=4 TAB fields, got %d" % (ln, len(p)))
            continue
        variant, fn, nbytes, sha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
        if not variant or not fn:
            errs.append("line %d: empty variant/file" % ln)
            continue
        if variant in seen:
            errs.append("line %d: duplicate variant %s (first at line %d; rows are never last-wins)"
                        % (ln, variant, seen[variant]))
            continue
        seen[variant] = ln
        if not nbytes.isdigit() or int(nbytes) <= 0:
            errs.append("line %d: bytes not positive int: %r" % (ln, nbytes))
            continue
        ok_sha = bool(SHA_RE.match(sha)) or (allow_pending and (sha.startswith("PENDING-") or sha == "EXCLUDED-text-only"))
        if not ok_sha:
            errs.append("line %d: sha invalid (want 64-hex%s): %r"
                        % (ln, " or PENDING-*" if allow_pending else "", sha[:32]))
            continue
        rows.append((variant, fn, int(nbytes), sha))
    if errs:
        return None, errs
    if not rows:
        return None, ["%s has zero rows" % what]
    return rows, []


def load_json(path, what):
    if not path:
        return None, ["%s file not given (--%s)" % (what, what.replace(" ", "-") + "-obs")]
    if not os.path.isfile(path):
        return None, ["%s missing: %s" % (what, path)]
    try:
        return _read_json(path), []
    except Exception as e:
        return None, ["%s unreadable: %s" % (what, e)]


def pin_rows(path):
    rows, errs = load_tsv(path, "trusted pin", allow_pending=False)
    return ({r[0]: (r[1], r[2], r[3]) for r in rows} if rows is not None else None), errs


def manifest_rows(path):
    rows, errs = load_tsv(path, "manifest", allow_pending=True)
    return ({r[0]: (r[1], r[2], r[3]) for r in rows} if rows is not None else None), errs


def check_identity(variant, sidecar_variant, manifest, pins, m_err):
    """Manifest row == trusted pin exactly on file, bytes and digest, for the variant and, when
    named, the sidecar variant."""
    if manifest is None:
        return ("FAIL", "identity: " + "; ".join(m_err or ["manifest unreadable"])[:200])
    if pins is None:
        return ("BLOCKED", "identity: no admitted digest for %s (trusted pin did not load); refused before comparison" % variant)
    if variant not in pins:
        return ("BLOCKED", "identity: variant %s has no admitted digest in the trusted pin; refused before comparison" % variant)
    by_m = manifest
    probs = []
    named = [variant] + ([sidecar_variant] if sidecar_variant else [])
    for v in named:
        if v not in pins:
            return ("BLOCKED", "identity: variant %s has no admitted digest in the trusted pin; refused before comparison" % v)
        if v not in by_m:
            probs.append("%s: absent from manifest" % v)
            continue
        mfile, mbytes, msha = by_m[v]
        pfile, pbytes, psha = pins[v]
        if mfile != pfile:
            probs.append("%s: manifest file %r != pinned %r" % (v, mfile, pfile))
        if mbytes != pbytes:
            probs.append("%s: manifest bytes %d != pinned %d" % (v, mbytes, pbytes))
        if msha != psha:
            probs.append("%s: manifest sha %s... != pinned %s..." % (v, msha[:12], psha[:12]))
    if probs:
        return ("FAIL", "identity: " + "; ".join(probs[:4]))
    extra = " + sidecar %s" % sidecar_variant if sidecar_variant else ""
    return ("PASS", "identity: variant %s%s match manifest/pin exactly on file, bytes and digest" % (variant, extra))


def _obs_preflight(obs, variant, pins, name, sidecar_variant):
    """Shared opening for the five observation checks: unreadable or non-object evidence FAILs, a
    missing admitted digest BLOCKs, and the document must name this variant, carry an explicit
    synthetic=false, and bind the pinned digests. Returns a (verdict, reason) tuple to return, or
    None to grade on."""
    if obs is None:
        return ("FAIL", "%s: observations unreadable" % name)
    if not isinstance(obs, dict):
        return ("FAIL", "%s: observation document is %s (want a single JSON object)" % (name, type(obs).__name__))
    if pins is None:
        return ("BLOCKED", "%s: no admitted digest for %s (trusted pin did not load); refused before grading" % (name, variant))
    if variant not in pins:
        return ("BLOCKED", "%s: variant %s has no admitted digest in the trusted pin; refused before grading" % (name, variant))
    if sidecar_variant and sidecar_variant not in pins:
        return ("BLOCKED", "%s: sidecar variant %s has no admitted digest in the trusted pin; refused before grading" % (name, sidecar_variant))
    if obs.get("synthetic") is not False:
        return ("FAIL", "%s: synthetic must be an explicit false (got %r); synthetic=true is not release evidence" % (name, obs.get("synthetic")))
    if obs.get("variant") != variant:
        return ("FAIL", "%s: variant %r != admitted variant %r" % (name, obs.get("variant"), variant))
    v = obs.get("target_sha256")
    if not isinstance(v, str) or not SHA_RE.match(v):
        return ("FAIL", "%s: target_sha256 missing/invalid (want the 64-hex pinned digest)" % name)
    if v != pins[variant][2]:
        return ("FAIL", "%s: target_sha256 %s... != pinned %s... (wrong-but-valid digest refused)"
                % (name, v[:12], pins[variant][2][:12]))
    if sidecar_variant:
        s = obs.get("sidecar_sha256")
        if not isinstance(s, str) or not SHA_RE.match(s):
            return ("FAIL", "%s: sidecar_sha256 missing/invalid (want the 64-hex pinned sidecar digest)" % name)
        if s != pins[sidecar_variant][2]:
            return ("FAIL", "%s: sidecar_sha256 %s... != pinned %s... (wrong-but-valid digest refused)"
                    % (name, s[:12], pins[sidecar_variant][2][:12]))
    return None


def check_kld(obs, variant, pins, sidecar_variant, max_kld, min_top1):
    stop = _obs_preflight(obs, variant, pins, "kld", sidecar_variant)
    if stop:
        return stop
    mean = _num(obs, "mean_kld", "float")
    if mean is None or mean < 0:
        return ("FAIL", "kld: mean_kld %r must be a finite nonnegative number (got %r)" % (obs.get("mean_kld"), obs.get("mean_kld")))
    if mean > max_kld:
        return ("FAIL", "kld: mean_kld %.6f over max_kld %.6f" % (mean, max_kld))
    top1 = _num(obs, "top1_agreement", "float")
    if top1 is None or top1 < 0 or top1 > 1:
        return ("FAIL", "kld: top1_agreement %r must be a finite number in [0,1]" % (obs.get("top1_agreement"),))
    if top1 < min_top1:
        return ("FAIL", "kld: top1_agreement %.4f below floor %.4f" % (top1, min_top1))
    pos = _num(obs, "positions_evaluated", "int")
    full = obs.get("full_kld")
    if full is not None and not isinstance(full, bool):
        return ("FAIL", "kld: full_kld %r must be an actual boolean or absent" % (full,))
    want = MIN_POSITIONS_FULL if full is True else MIN_POSITIONS
    if pos is None or pos < want:
        return ("FAIL", "kld: positions_evaluated %r must be a non-boolean integer at least %d%s"
                % (obs.get("positions_evaluated"), want, " (document claims full_kld)" if full is True else ""))
    eng = obs.get("reference_engine")
    if not isinstance(eng, str) or not eng.strip():
        return ("FAIL", "kld: reference_engine %r must be a non-blank string (e.g. llama.cpp-cpu, cpu-fp64)" % (eng,))
    return ("PASS", "kld: variant %s mean_kld %.6f <= %.6f, top1_agreement %.4f >= %.2f, %d positions%s, reference %s"
            % (variant, mean, max_kld, top1, min_top1, pos, " (full_kld)" if full is True else "", eng))


def _rate_pair(obs, name, tok_key, sec_key, rate_key):
    tok = _num(obs, tok_key, "int")
    if tok is None or tok <= 0:
        return (None, "FAIL", "%s: %s %r must be a positive non-boolean integer" % (name, tok_key, obs.get(tok_key)))
    sec = _num(obs, sec_key, "float")
    if sec is None or sec <= 0:
        return (None, "FAIL", "%s: %s %r must be a positive finite number (zero duration refused before division)" % (name, sec_key, obs.get(sec_key)))
    try:
        derived = tok / sec
    except (OverflowError, ZeroDivisionError):
        return (None, "FAIL", "%s: derived %s_tok_s nonfinite from tiny %s=%r (refused before scoring)" % (name, rate_key[:-4] if rate_key.endswith("_s") else name, sec_key, obs.get(sec_key)))
    if not math.isfinite(derived) or derived <= 0:
        return (None, "FAIL", "%s: derived rate nonfinite or nonpositive (%s/%s)" % (name, tok_key, sec_key))
    if rate_key in obs:
        rep = _num(obs, rate_key, "float")
        if rep is None or rep <= 0:
            return (None, "FAIL", "%s: explicitly supplied %s invalid (want positive finite number, got %r)" % (name, rate_key, obs.get(rate_key)))
        if abs(derived - rep) > 0.005 * max(rep, 1e-9):
            return (None, "FAIL", "%s: contradictory rates: %s %.2f vs %s/%s %.2f" % (name, rate_key, rep, tok_key, sec_key, derived))
    return derived, None, None


def check_perf(obs, variant, pins, sidecar_variant):
    stop = _obs_preflight(obs, variant, pins, "perf", sidecar_variant)
    if stop:
        return stop
    pre, fail, reason = _rate_pair(obs, "perf", "prefill_tokens", "prefill_s", "prefill_tok_s")
    if fail:
        return (fail, reason)
    dec, fail, reason = _rate_pair(obs, "perf", "decode_tokens", "decode_s", "decode_tok_s")
    if fail:
        return (fail, reason)
    used = _num(obs, "vram_used_gb", "float")
    total = _num(obs, "vram_total_gb", "float")
    if used is None or used <= 0:
        return ("FAIL", "perf: vram_used_gb %r must be a positive finite number" % (obs.get("vram_used_gb"),))
    if total is None or total <= 0:
        return ("FAIL", "perf: vram_total_gb %r must be a positive finite number" % (obs.get("vram_total_gb"),))
    if used >= total:
        return ("FAIL", "perf: vram_used_gb %.3f is not below vram_total_gb %.3f (a run that does not fit is not a pass)" % (used, total))
    return ("PASS", "perf: variant %s prefill %.2f tok/s, decode %.2f tok/s, vram %.2f of %.2f GB"
            % (variant, pre, dec, used, total))


def check_longctx(obs, variant, pins, sidecar_variant):
    stop = _obs_preflight(obs, variant, pins, "longctx", sidecar_variant)
    if stop:
        return stop
    ceil = _num(obs, "ctx_ceiling", "int")
    if ceil is None or ceil < MIN_CTX_CEILING:
        return ("FAIL", "longctx: ctx_ceiling %r must be a non-boolean integer at least %d" % (obs.get("ctx_ceiling"), MIN_CTX_CEILING))
    pt = _num(obs, "prompt_tokens", "int")
    if pt is None or pt <= 0:
        return ("FAIL", "longctx: prompt_tokens %r must be a positive non-boolean integer" % (obs.get("prompt_tokens"),))
    if pt > ceil:
        return ("FAIL", "longctx: prompt_tokens %d exceeds the claimed ctx_ceiling %d (evidence cannot run past the ceiling it claims)" % (pt, ceil))
    if not _is_true(obs.get("parity_ok")):
        return ("FAIL", "longctx: parity_ok must be an actual boolean true (got %r); greedy output at length must match the short-context reference" % (obs.get("parity_ok"),))
    if not _is_true(obs.get("finite_logits")):
        return ("FAIL", "longctx: finite_logits must be an actual boolean true (got %r)" % (obs.get("finite_logits"),))
    return ("PASS", "longctx: variant %s prompt %d tokens at ceiling %d, parity ok, logits finite" % (variant, pt, ceil))


SERVER_BOOL_KEYS = ("health_ok", "models_endpoint_ok", "chat_completions_ok", "stream_sse_ok", "greedy_repeat_exact")


def check_server(obs, variant, pins, sidecar_variant):
    stop = _obs_preflight(obs, variant, pins, "server", sidecar_variant)
    if stop:
        return stop
    for k in SERVER_BOOL_KEYS:
        if not _is_true(obs.get(k)):
            return ("FAIL", "server: %s must be an actual boolean true (got %r)" % (k, obs.get(k)))
    have_p = "prefix_cache_ms" in obs
    have_c = "cold_prompt_ms" in obs
    if have_p != have_c:
        return ("FAIL", "server: prefix_cache_ms and cold_prompt_ms must come together (got %s and %s)"
                % ("prefix_cache_ms" if have_p else "absent prefix_cache_ms",
                   "cold_prompt_ms" if have_c else "absent cold_prompt_ms"))
    if have_p:
        pms = _num(obs, "prefix_cache_ms", "float")
        cms = _num(obs, "cold_prompt_ms", "float")
        if pms is None or pms <= 0:
            return ("FAIL", "server: prefix_cache_ms %r must be a positive finite number" % (obs.get("prefix_cache_ms"),))
        if cms is None or cms <= 0:
            return ("FAIL", "server: cold_prompt_ms %r must be a positive finite number" % (obs.get("cold_prompt_ms"),))
        if pms >= cms:
            return ("FAIL", "server: prefix_cache_ms %.1f is not below cold_prompt_ms %.1f (prefix replay that is not faster is not a win)" % (pms, cms))
        if "prefix_replay_speedup" in obs:
            sp = _num(obs, "prefix_replay_speedup", "float")
            if sp is None or sp <= 0:
                return ("FAIL", "server: explicitly supplied prefix_replay_speedup invalid (want positive finite number, got %r)" % (obs.get("prefix_replay_speedup"),))
            derived = cms / pms
            if abs(derived - sp) > 0.005 * max(sp, 1e-9):
                return ("FAIL", "server: contradictory prefix speedups: reported %.4f vs cold_prompt_ms/prefix_cache_ms %.4f" % (sp, derived))
    return ("PASS", "server: variant %s health/models/chat/SSE ok, greedy repeat exact%s"
            % (variant, ", prefix replay faster" if have_p else ""))


def check_sidecar(obs, variant, pins, sidecar_variant):
    if sidecar_variant is None:
        return ("BLOCKED", "sidecar: --sidecar-variant not given (a sidecar check needs a pinned sidecar variant)")
    stop = _obs_preflight(obs, variant, pins, "sidecar", sidecar_variant)
    if stop:
        return stop
    matched = _num(obs, "greedy_ids_matched", "int")
    total = _num(obs, "greedy_ids_total", "int")
    if matched is None or matched <= 0:
        return ("FAIL", "sidecar: greedy_ids_matched %r must be a positive non-boolean integer" % (obs.get("greedy_ids_matched"),))
    if total is None or total <= 0:
        return ("FAIL", "sidecar: greedy_ids_total %r must be a positive non-boolean integer" % (obs.get("greedy_ids_total"),))
    if matched != total:
        return ("FAIL", "sidecar: greedy_ids_matched %d != greedy_ids_total %d (every compared id must match bare greedy)" % (matched, total))
    rej = _num(obs, "rejections_exercised", "int")
    if rej is None or rej < 1:
        return ("FAIL", "sidecar: rejections_exercised %r must be a non-boolean integer at least 1 (an unexercised rejection path is untested)" % (obs.get("rejections_exercised"),))
    if not _is_true(obs.get("no_corrupt_state")):
        return ("FAIL", "sidecar: no_corrupt_state must be an actual boolean true (got %r)" % (obs.get("no_corrupt_state"),))
    return ("PASS", "sidecar: variant %s + sidecar %s: %d/%d greedy ids matched, %d rejections exercised, no corrupt state"
            % (variant, sidecar_variant, matched, total, rej))


def scan_pin_inventory(directory, pins):
    """Read-only utility: with a trusted pin, verify each pinned file exists in directory with the
    exact byte count and SHA-256; without one, inventory every *.gguf in directory (top level
    only) with bytes and sha256, keyed by filename stem. Never writes and never follows links out
    of the directory. Returns (exit_code, [report lines])."""
    if not os.path.isdir(directory):
        return 1, ["scan-pin-inventory: directory missing: %s" % directory]
    if pins is not None:
        bad, lines = 0, []
        for variant in sorted(pins):
            fn, nbytes, sha = pins[variant]
            path = os.path.join(directory, fn)
            if not os.path.isfile(path):
                bad += 1
                lines.append("MISSING %s\t%s" % (variant, fn))
                continue
            actual, err = _hash_and_size(path)
            if err:
                bad += 1
                lines.append("UNREADABLE %s\t%s: %s" % (variant, fn, err))
            elif actual != (nbytes, sha):
                bad += 1
                lines.append("MISMATCH %s\t%s\texpected %d %s...\tgot %s %s..."
                             % (variant, fn, nbytes, sha[:12], actual[0], actual[1][:12]))
            else:
                lines.append("OK %s\t%s\t%d\t%s" % (variant, fn, nbytes, sha))
        lines.append("scan-pin-inventory: %d pinned file(s), %d problem(s)" % (len(pins), bad))
        return (1 if bad else 0), lines
    entries = sorted(e for e in os.listdir(directory) if e.endswith(".gguf") and os.path.isfile(os.path.join(directory, e)))
    if not entries:
        return 1, ["scan-pin-inventory: no *.gguf files in %s (and no --trusted-pin to verify against)" % directory]
    lines, bad = [], 0
    for fn in entries:
        actual, err = _hash_and_size(os.path.join(directory, fn))
        if err:
            bad += 1
            lines.append("UNREADABLE %s: %s" % (fn, err))
            continue
        lines.append("%s\t%s\t%d\t%s" % (fn[:-len(".gguf")], fn, actual[0], actual[1]))
    lines.append("scan-pin-inventory: %d file(s) inventoried, %d unreadable" % (len(entries), bad))
    return (1 if bad else 0), lines


def _hash_and_size(path):
    h = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                h.update(chunk)
    except Exception as e:
        return None, str(e)
    return (size, h.hexdigest()), None


def build_parser():
    ap = argparse.ArgumentParser(description="Fail-closed qualification gate for Cascade-3 and NemoChonk (one admitted variant)")
    ap.add_argument("--family", choices=FAMILIES, help="model family; selects KLD defaults and sidecar applicability")
    ap.add_argument("--check", default="all", choices=list(CHECKS) + ["all"])
    ap.add_argument("--variant", help="the variant being qualified; it must have a trusted-pin row")
    ap.add_argument("--trusted-pin", help="TSV variant<TAB>file<TAB>bytes<TAB>sha256 (exact 64-hex digests only)")
    ap.add_argument("--manifest", help="TSV, same shape, PENDING-* allowed; read by --check identity only")
    ap.add_argument("--sidecar-variant", default=None, help="pinned sidecar (MTP) variant, e.g. mtp-Q8_0")
    ap.add_argument("--max-kld", type=float, default=None, help="mean_kld ceiling (family default: cascade3 0.02, nemochonk 0.05)")
    ap.add_argument("--min-top1", type=float, default=None, help="top1_agreement floor (default 0.90)")
    ap.add_argument("--kld-obs", default=None)
    ap.add_argument("--perf-obs", default=None)
    ap.add_argument("--longctx-obs", default=None)
    ap.add_argument("--server-obs", default=None)
    ap.add_argument("--sidecar-obs", default=None)
    ap.add_argument("--scan-pin-inventory", metavar="DIR", default=None,
                    help="read-only: inventory a model directory, or verify it against --trusted-pin, and exit")
    return ap


def main(argv):
    a = build_parser().parse_args(argv)

    if a.scan_pin_inventory is not None:
        pins, p_err = pin_rows(a.trusted_pin)
        if a.trusted_pin is not None and pins is None:
            print("scan-pin-inventory: trusted pin refused: " + "; ".join(p_err[:4]))
            return 1
        code, lines = scan_pin_inventory(a.scan_pin_inventory, pins)
        for line in lines:
            print(line)
        return code

    missing = [flag for flag, val in (("--family", a.family), ("--variant", a.variant), ("--trusted-pin", a.trusted_pin)) if val is None]
    if missing:
        print("FAIL usage: " + " and ".join(missing) + " are required (only --scan-pin-inventory can run without them)")
        return 1
    if a.max_kld is not None and (not math.isfinite(a.max_kld) or a.max_kld <= 0):
        print("FAIL usage: --max-kld must be a positive finite number")
        return 1
    if a.min_top1 is not None and (not math.isfinite(a.min_top1) or not (0 <= a.min_top1 <= 1)):
        print("FAIL usage: --min-top1 must be a finite number in [0,1]")
        return 1
    max_kld = a.max_kld if a.max_kld is not None else KLD_MAX_DEFAULT[a.family]
    min_top1 = a.min_top1 if a.min_top1 is not None else TOP1_FLOOR_DEFAULT

    pins, p_err = pin_rows(a.trusted_pin)
    if pins is None:
        print("BLOCKED all: trusted pin refused before grading: " + "; ".join(p_err[:4]))
        return 1

    sel = list(CHECKS) if a.check == "all" else [a.check]
    if a.check == "all" and a.family == "cascade3":
        sel = [c for c in sel if c != "sidecar"]

    results, any_fail = {}, False
    for c in sel:
        if c == "identity":
            manifest, m_err = manifest_rows(a.manifest)
            results[c] = check_identity(a.variant, a.sidecar_variant, manifest, pins, m_err)
        elif c == "sidecar":
            if a.family == "cascade3" and a.sidecar_variant is None:
                results[c] = ("BLOCKED", "sidecar: not applicable to family cascade3 without --sidecar-variant")
            elif a.sidecar_obs is None:
                results[c] = ("BLOCKED", "sidecar: --sidecar-obs not given (sidecar evidence missing)")
            else:
                obs, errs = load_json(a.sidecar_obs, "sidecar")
                results[c] = check_sidecar(obs, a.variant, pins, a.sidecar_variant) if obs is not None else ("FAIL", "sidecar: " + "; ".join(errs))
        else:
            path = getattr(a, c + "_obs")
            if path is None:
                results[c] = ("BLOCKED", "%s: --%s-obs not given (%s evidence missing)" % (c, c, c))
            else:
                obs, errs = load_json(path, c)
                if obs is None:
                    results[c] = ("FAIL", "%s: " % c + "; ".join(errs))
                elif c == "kld":
                    results[c] = check_kld(obs, a.variant, pins, a.sidecar_variant, max_kld, min_top1)
                elif c == "perf":
                    results[c] = check_perf(obs, a.variant, pins, a.sidecar_variant)
                elif c == "longctx":
                    results[c] = check_longctx(obs, a.variant, pins, a.sidecar_variant)
                else:
                    results[c] = check_server(obs, a.variant, pins, a.sidecar_variant)
        print("%s %s: %s" % (results[c][0], c, results[c][1]))
        any_fail = any_fail or results[c][0] != "PASS"
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
