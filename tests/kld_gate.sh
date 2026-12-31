# tests/kld_gate.sh: one gate row's KLD check, shared by tests/full.sh and the proof harness that exercises it.
# Contract: the verifier's exit status AND a complete PASS token for this row must agree before g9-kld is allowed to
# read the base; g9-kld must then exit 0 and print exactly one aggregate label whose complete value is a finite,
# non-negative number, before any bound is applied or proposed. Only the explicit "ok" comparison result is a pass.
# Blessing proposes a number and writes nothing - the gate never copies, moves or replaces a pinned base. Paths are
# absolute and resolved once by the caller (KLDD), so the verifier and g9-kld consume the same file.
# G9_KLD_VERIFY and G9_KLD_CMD replace the verifier and the evaluator; they are honoured only by the disposable proof
# harness, which sets G9_GATE_PROOF=1 when it sources this file. A production entry point calls kld_gate_entry_guard
# first: it reports inherited proof settings and clears them, so the overrides below are then refused before either
# stub could run. Globals: T, OUT, KLDD, BLESS, G9_REF_ROOT.

kld_gate_entry_guard() {
  # call this from tests/full.sh (and any release gate) before any row runs: proof mode must never be inherited
  if [ -n "${G9_GATE_PROOF:-}" ] && [ "${G9_GATE_PROOF:-0}" != 0 ]; then
    res full.gate-proof-mode FAIL "G9_GATE_PROOF=$G9_GATE_PROOF is set in a production gate run: proof mode and fixture overrides are refused"
    G9_GATE_PROOF=0
    export G9_GATE_PROOF
  fi
  if [ -n "${G9_KLD_VERIFY:-}" ] || [ -n "${G9_KLD_CMD:-}" ]; then
    res full.gate-proof-mode FAIL "G9_KLD_VERIFY/G9_KLD_CMD are set in a production gate run: the repository verifier and the built evaluator are required"
    unset G9_KLD_VERIFY G9_KLD_CMD
  fi
}

kld_gate_row() {
  local name="$1" kb="$2" M="$3" kmax="$4"
  local vf="$OUT/G-$name-kldverify.txt" vrc=0 vline vst rc=0 k prop cmp verify
  if [ -n "${G9_KLD_VERIFY:-}" ] || [ -n "${G9_KLD_CMD:-}" ]; then
    if [ "${G9_GATE_PROOF:-0}" != 1 ]; then
      res G.$name.kld-base FAIL "refusing fixture overrides (G9_KLD_VERIFY/G9_KLD_CMD): a real gate run uses the repository verifier and the built evaluator"
      res G.$name.kld FAIL "reference base not verified, g9-kld not run ($kb)"
      return
    fi
  fi
  verify="${G9_KLD_VERIFY:-$T/kldverify.py}"
  case "$kb" in
    /*) ;;
    *) res G.$name.kld-base FAIL "base path is not absolute, so two consumers could select two files: $kb"
       res G.$name.kld FAIL "reference base not verified, g9-kld not run ($kb)"; return ;;
  esac
  if [ ! -f "$kb" ]; then
    res G.$name.kld-base FAIL "reference base absent: $kb (this row has no pinned record without it)"
    res G.$name.kld FAIL "reference base absent, g9-kld not run ($kb)"
    return
  fi
  python3 -I "$verify" --records "$T/kld.records.json" --row "$name" --base "$kb" --model-abs "$M" \
      --bases-root "$KLDD" --repo-root "$T/.." ${G9_REF_ROOT:+--ref-root "$G9_REF_ROOT"} > "$vf" 2>&1
  vrc=$?
  vline=$(tail -1 "$vf")
  if [[ "$vline" =~ ^PASS[[:space:]]+$name:[[:space:]] ]]; then vst=PASS; else vst=FAIL; fi
  if [ $vrc -ne 0 ] || [ "$vst" != PASS ]; then
    res G.$name.kld-base FAIL "verifier exit $vrc, result line says $vst: ${vline:-no result line}"
    res G.$name.kld FAIL "reference base not verified, g9-kld not run ($kb)"
    return
  fi
  res G.$name.kld-base PASS "$vline"
  if [ -n "${G9_KLD_CMD:-}" ]; then
    timeout 600 "$G9_KLD_CMD" "$M" "$kb" --chunks 8 > "$OUT/G-$name-kld.txt" 2>&1 < /dev/null; rc=$?
  else
    timeout 3600 bash scripts/run.sh build/bin/g9-kld "$M" "$kb" --chunks 8 > "$OUT/G-$name-kld.txt" 2>&1 < /dev/null; rc=$?
  fi
  if [ $rc -ne 0 ]; then res G.$name.kld FAIL "g9-kld exited $rc, its output is not a measurement (G-$name-kld.txt)"; return; fi
  k=$(python3 - "$OUT/G-$name-kld.txt" <<'PY'
import math, re, sys
txt = open(sys.argv[1], errors = "replace").read()
if len(re.findall(r"Mean KLD:", txt)) != 1:
    print("")                       # zero or several aggregate labels: which one is the measurement?
    sys.exit()
m = re.search(r"Mean KLD:\s*(\S+)", txt)
tok = m.group(1) if m else ""
if not re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tok):
    print("")                       # nan, a malformed suffix, or a missing value
    sys.exit()
v = float(tok)
print(tok if math.isfinite(v) and v >= 0 else "")     # the parsed value, unrounded, is what gets compared
PY
)
  if [ -z "$k" ]; then res G.$name.kld FAIL "need exactly one aggregate label with a complete finite Mean KLD (G-$name-kld.txt)"; return; fi
  if [ "$BLESS" = 1 ]; then
    prop=$(python3 -c "
import math, sys
v = float(sys.argv[1]) * 1.05 + 0.0002
print('%.6f' % v if math.isfinite(v) and v > 0 else '')" "$k")
    if [ -z "$prop" ]; then res G.$name.kld FAIL "the bound proposed for mean KLD $k is not a finite positive number"; return; fi
    res G.$name.kld PASS "mean KLD $k (bless proposes: put $prop in gate.conf)"
    res G.$name.kld-bless NOTE "no file was written: $kb is byte-for-byte the verified input"
    return
  fi
  if [ "$kmax" = - ] || [ -z "$kmax" ]; then res G.$name.kld FAIL "mean KLD $k, but gate.conf has no bound for $name (run with --bless)"; return; fi
  cmp=$(python3 -c "
import math, sys
a, b = float(sys.argv[1]), float(sys.argv[2])
print('bad' if not (math.isfinite(a) and math.isfinite(b)) else ('over' if a > b else 'ok'))" "$k" "$kmax" 2>/dev/null || echo bad)
  case "$cmp" in
    ok)   res G.$name.kld PASS "mean KLD $k (bound $kmax)" ;;
    over) res G.$name.kld FAIL "mean KLD $k over the bound $kmax" ;;
    bad)  res G.$name.kld FAIL "metric '$k' or bound '$kmax' is not a finite number" ;;
    *)    res G.$name.kld FAIL "bound comparison returned '$cmp'; only ok, over or bad are accepted" ;;
  esac
}
