#!/bin/bash
# qwen38_ts_opts.sh: option matrix for Qwen3.8-27B under the tensor split (G9_TSPLIT=0,1), reusing g9-gen and g9-kld.
#
#   tests/qwen38_ts_opts.sh [BIN_DIR] MODEL [KLD_BASE]
#
# BIN_DIR   directory with g9-gen and g9-kld (positional 1, or the BIN_DIR env; default build/bin)
# MODEL     Qwen3.8-27B GGUF (positional 2, or the MODEL env)
# KLD_BASE  g9-kld base file (positional 3, or the TS_KLD_BASE env); missing -> KLD checks SKIP (exit 3)
#
# Checks, all with G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 G9_TS_KB=4096:
#   text: G9_ATTN_PF_MAX=0, G9_DRAFT_SHORTLIST=1, G9_ATTNQ_Q8=1 must leave greedy text unchanged (g9-gen stdout, md5)
#   size: a prompt of about 2,500 tokens gives the same text at G9_TS_KB=1024, 4096 and 65536 (cards that reach each
#         other's memory keep one exchange buffer in VRAM: it has to grow with G9_TS_KB too)
#   KLD : G9_TS_EXCH=f16, bf16, i8 each must pass the gate (mean <= 0.01, same top >= 95 %, g9-kld's own verdict)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN_DIR=${1:-${BIN_DIR:-$ROOT/build/bin}}
MODEL=${2:-${MODEL:-}}
KLD_BASE=${3:-${TS_KLD_BASE:-}}
[ -n "$MODEL" ] || { echo "usage: $0 [BIN_DIR] MODEL [KLD_BASE]  (or BIN_DIR / MODEL / TS_KLD_BASE env)" >&2; exit 2; }
GEN=$BIN_DIR/g9-gen; KLD=$BIN_DIR/g9-kld
[ -x "$GEN" ] || { echo "qwen38_ts_opts.sh: no g9-gen at $GEN" >&2; exit 2; }
[ -x "$KLD" ] || { echo "qwen38_ts_opts.sh: no g9-kld at $KLD" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "qwen38_ts_opts.sh: no model at $MODEL" >&2; exit 2; }
TMP=$(mktemp -d /tmp/qwen38_ts_opts.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
PROMPT="The history of the Roman Empire is long. Summarise it in two sentences."
BASE=(env G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 G9_TS_KB=4096)
gen(){ # out extra_env...
  local out=$1; shift
  timeout 900 "${BASE[@]}" "$@" "$GEN" "$MODEL" -p "$PROMPT" --temp 0 -n 32 --mtp 4 --mtp-gap 2 --mtp-file none --ctx 4096 > "$out" 2> "$out.err"
}
fail=0; skip=0
echo "== Qwen3.8 TS greedy text invariance (g9-gen stdout md5)"
gen "$TMP/base.txt"
if [ ! -s "$TMP/base.txt" ]; then
  echo "FAIL text[base]: no output (see below)"; tail -5 "$TMP/base.txt.err" | sed 's/^/    /'; fail=1
else
  base_md5=$(md5sum "$TMP/base.txt" | awk '{print $1}')
  echo "PASS text[base] md5=$base_md5 bytes=$(wc -c < "$TMP/base.txt")"
  for opt in G9_ATTN_PF_MAX=0 G9_DRAFT_SHORTLIST=1 G9_ATTNQ_Q8=1; do
    gen "$TMP/opt.txt" "$opt"
    if [ -s "$TMP/opt.txt" ] && [ "$(md5sum "$TMP/opt.txt" | awk '{print $1}')" = "$base_md5" ]; then
      echo "PASS text[$opt] == baseline"
    else
      echo "FAIL text[$opt] differs or no output"
      tail -5 "$TMP/opt.txt.err" | sed 's/^/    /'
      fail=1
    fi
  done
fi
echo "== a longer prompt at every exchange size"
head -c 9000 "$ROOT/docs/api.md" > "$TMP/long.in"
long(){ timeout 300 "${BASE[@]}" "$@" "$GEN" "$MODEL" -f "$TMP/long.in" --temp 0 -n 32 --mtp 0 --ctx 8192 2> "$TMP/long.err" | md5sum | cut -d' ' -f1; return "${PIPESTATUS[0]}"; }
want=$(long G9_TS_KB=1024); rc=$?
if [ $rc -ne 0 ]; then echo "FAIL size[1024] exit=$rc"; tail -4 "$TMP/long.err" | sed 's/^/    /'; fail=1; fi
for kb in 4096 65536; do
  got=$(long G9_TS_KB=$kb); rc=$?
  if [ $rc -eq 0 ] && [ "$got" = "$want" ]; then echo "PASS size[$kb] == 1024"
  else echo "FAIL size[$kb] exit=$rc, text $([ "$got" = "$want" ] && echo same || echo differs)"; tail -4 "$TMP/long.err" | sed 's/^/    /'; fail=1; fi
done
echo "== Qwen3.8 TS KLD gate (g9-kld; base ${KLD_BASE:-unset})"
if [ -z "$KLD_BASE" ] || [ ! -f "$KLD_BASE" ]; then
  echo "SKIP kld: base file ${KLD_BASE:-unset} not found (set TS_KLD_BASE)"
  skip=1
else
  for mode in f16 bf16 i8; do
    log="$TMP/kld_$mode.log"
    timeout 1800 "${BASE[@]}" G9_TS_EXCH="$mode" "$KLD" "$MODEL" "$KLD_BASE" --chunks 4 > "$log" 2>&1
    rc=$?
    if ! grep -aq "$mode.* all-reduce exchange" "$log"; then echo "FAIL kld[$mode] the exchange was not switched on (an old g9-kld?)"; fail=1
    elif [ $rc -eq 0 ] && grep -q 'KLD GATE PASS' "$log"; then
      mean=$(grep -a 'Mean KLD:' "$log" | tail -1 | sed 's/^ *//')
      top=$(grep -a 'Same top p:' "$log" | tail -1 | sed 's/^ *//')
      echo "PASS kld[$mode] $mean | $top"
    else
      echo "FAIL kld[$mode] exit=$rc"
      grep -aE 'Mean KLD|Same top p|KLD GATE|error|Error' "$log" | tail -4 | sed 's/^/    /'
      fail=1
    fi
  done
fi
if [ $fail -ne 0 ]; then echo "qwen38_ts_opts: FAILURES"; exit 1; fi
if [ $skip -ne 0 ]; then echo "qwen38_ts_opts: TEXT PASS, KLD SKIP"; exit 3; fi
echo "qwen38_ts_opts: ALL PASS"
exit 0
