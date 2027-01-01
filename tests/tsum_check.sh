#!/bin/bash
# tests/tsum_check.sh: the tensor-split exchange (G9_TS_EXCH) model check for Qwen3.8-27B.
#
# Usage: tests/tsum_check.sh [BIN_DIR] MODEL [--widths LIST] [--ctx N]
#   BIN_DIR        directory with g9-vbench (positional 1, or the BIN_DIR env; default build/bin)
#   MODEL          a Qwen3.8-27B GGUF (positional 2, or the MODEL env)
#   --widths LIST  the forward_n widths to check (default: g9-vbench's own, 1,2,...,8)
#   --ctx N        context size (default 4096; --check reads 64 prompt + 48 decode tokens, so 4096 is roomy)
#
# What it checks: g9-vbench --check (tools/g9-vbench.cpp) prefills 64 tokens, decodes 48 more token at a time (the
# reference logits), then replays the same tokens as forward_n columns of every width and compares every column's
# logits with decode()'s, bit for bit ("check width W: N of M columns differ -> PASS/FAIL"; exit 1 when any column
# differs). No new kernel here: the run goes through the engine's own prefill / forward_n / all-reduce path, so
# whatever G9_TS_EXCH does to the tensor-split sums shows up as differing columns. The four exchange modes run in
# turn, each a fresh process:
#
#   fp32   G9_TS_EXCH unset (the fp32 exchange, the reference)
#   f16    G9_TS_EXCH=f16      f16 exchange buffer
#   bf16   G9_TS_EXCH=bf16     bf16 exchange buffer
#   i8     G9_TS_EXCH=i8       symmetric int8, fp32 scale a 32-group
#
# each as:  G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 [G9_TS_EXCH=mode] g9-vbench MODEL --check [--widths ...] [--ctx ...]
#
# G9_SPLIT is NOT needed and must stay unset: G9_TSPLIT=0,1 tensor-splits Qwen3.8-27B over the two cards by itself
# and excludes G9_SPLIT / G9_RSPLIT (docs/env.md); Qwen4 refuses tensor split, so MODEL must be a Qwen3.8-27B file.
# G9_ATTN_PF_Q8 only acts on a q8_0 / tq4 KV cache and g9-vbench keeps the default f16 KV, so it changes nothing
# here; it is set because it is part of the tensor-split benchmark env the other checks (qwen38_ts_opts.sh) use.
#
# Env overrides: BIN_DIR, MODEL, TS_VBENCH_TIMEOUT (seconds per mode, default 3600; 0 = no timeout). The f16 / bf16 /
# i8 sums change at their mantissa / int8 rounding, but --check compares logits with decode() of the same run, so
# every mode must stay bit-identical at every width. Prints one PASS / FAIL line per mode and a summary; exits
# non-zero when any mode fails or cannot be judged ("can't run = FAIL", tests/README.md). Logs stay in a directory
# under /tmp and its path is printed.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }

BIN_DIR=${BIN_DIR:-$ROOT/build/bin}
MODEL=${MODEL:-}
WIDTHS=${WIDTHS:-}
CTX=${CTX:-4096}
TS_VBENCH_TIMEOUT=${TS_VBENCH_TIMEOUT:-3600}

pos=()
while [ $# -gt 0 ]; do
  case "$1" in
    --widths) WIDTHS=${2:?--widths needs a list}; shift 2 ;;
    --ctx) CTX=${2:?--ctx needs a number}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; while [ $# -gt 0 ]; do pos+=("$1"); shift; done ;;
    -*) echo "tsum_check: unknown option $1" >&2; usage >&2; exit 2 ;;
    *) pos+=("$1"); shift ;;
  esac
done
[ "${#pos[@]}" -ge 1 ] && BIN_DIR=${pos[0]}
[ "${#pos[@]}" -ge 2 ] && MODEL=${pos[1]}
[ "${#pos[@]}" -gt 2 ] && { echo "tsum_check: too many arguments" >&2; usage >&2; exit 2; }
[ -n "$MODEL" ] || { echo "tsum_check: MODEL not set (positional 2 or MODEL env)" >&2; usage >&2; exit 2; }

fails=0
check() {   # check NAME STATUS DETAIL
  printf '%-6s %s: %s\n' "$2" "$1" "$3"
  [ "$2" = FAIL ] && fails=$((fails + 1))
  return 0
}

if [ ! -x "$BIN_DIR/g9-vbench" ]; then
  check tsum.g9-vbench FAIL "no executable $BIN_DIR/g9-vbench (BIN_DIR env or positional 1)"
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  check tsum.model FAIL "model file missing: $MODEL (MODEL env or positional 2; must be Qwen3.8-27B: Qwen4 refuses tensor split)"
  exit 1
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/tsum_check.XXXXXX")
echo "tsum_check: BIN_DIR=$BIN_DIR MODEL=$MODEL widths=${WIDTHS:-default} ctx=$CTX logs: $WORK"

run_mode() {   # run_mode MODE: one g9-vbench --check under one exchange mode; PASS / FAIL on stdout's last line
  local mode=$1 log rc lines nfail detail
  log="$WORK/vbench-$mode.log"
  if [ "$mode" = fp32 ]; then
    env -u G9_TS_EXCH G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 timeout "$TS_VBENCH_TIMEOUT" \
      "$BIN_DIR/g9-vbench" "$MODEL" --check ${WIDTHS:+--widths "$WIDTHS"} --ctx "$CTX" > "$log" 2>&1 < /dev/null
  else
    env G9_TSPLIT=0,1 G9_ATTN_PF_Q8=1 G9_TS_EXCH="$mode" timeout "$TS_VBENCH_TIMEOUT" \
      "$BIN_DIR/g9-vbench" "$MODEL" --check ${WIDTHS:+--widths "$WIDTHS"} --ctx "$CTX" > "$log" 2>&1 < /dev/null
  fi
  rc=$?
  lines=$(grep -c '^check width' "$log" 2>/dev/null || true); lines=${lines:-0}
  nfail=$(grep '^check width' "$log" 2>/dev/null | grep -c 'FAIL' || true); nfail=${nfail:-0}
  if [ "$rc" -eq 0 ] && [ "$lines" -gt 0 ] && [ "$nfail" -eq 0 ]; then
    check "tsum.$mode" PASS "all widths bit-identical to decode() ($lines width lines, $log)"
  elif [ "$rc" -eq 124 ]; then
    check "tsum.$mode" FAIL "timed out after ${TS_VBENCH_TIMEOUT}s ($log)"
  elif [ "$lines" -eq 0 ]; then
    detail=$(tail -3 "$log" | tr '\n' ' ')
    check "tsum.$mode" FAIL "no check-width lines, exit $rc ($log): $detail"
  else
    detail=$(grep '^check width' "$log" | grep FAIL | tr '\n' ';')
    check "tsum.$mode" FAIL "exit $rc, differing columns: $detail ($log)"
  fi
}

for mode in fp32 f16 bf16 i8; do run_mode "$mode"; done

if [ "$fails" -eq 0 ]; then
  echo "TS-EXCH CHECK: PASS (fp32, f16, bf16, i8 all bit-identical)"
  exit 0
fi
echo "TS-EXCH CHECK: FAIL ($fails of 4 modes failed; logs: $WORK)"
exit 1
