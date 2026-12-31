#!/bin/bash
# scripts/lab.sh: the live kernel-swap bench (tools/g9-lab.cpp).
#   lab.sh serve MODEL [g9-lab args]   run g9-lab on the fifo build/lab/fifo, replies in build/lab/log. GPU work: start
#                                      it as a gpuq job (gpuq add -n lab -C <repo> -- scripts/lab.sh serve MODEL
#                                      --idle-exit 1800); it holds the GPU until quit or the idle timeout.
#   lab.sh cmd "COMMAND" [TIMEOUT]     send one command and print its reply (waits for "## done", default 900 s)
#   lab.sh co SRC.hip [OUT.co] [LIKE]  device code object of SRC with the engine's compile flags for LIKE (an engine
#                                      source; default SRC itself when it is one, else src/kernels/mv.hip — note mv.hip
#                                      is dispatch-only, so pass a unit from src/kernels/mv/*.hip to time a matvec kernel), nice 19.
#                                      Rebuilding an engine source unchanged gives the no-op swap (swapall OUT.co).
#                                      The matvec kernels are in src/kernels/mv/*.hip (by type), mv_wide.hip, mv_ink.hip and
#                                      mv_rs_fold.hip; mv.hip itself has only the q8_1 quantiser and the fp32 matvecs.
#   lab.sh syms FILE.co [PATTERN]      the kernels a code object defines (mangled, then demangled)
cd "$(dirname "$0")/.."
ROOT=$(pwd)
D=$ROOT/build/lab; mkdir -p $D
case "${1:-}" in
serve)
  shift; M=$1; shift
  [ -p $D/fifo ] || mkfifo $D/fifo
  echo "== $(date +%H:%M:%S) g9-lab serve $M $*" > $D/log
  scripts/run.sh build/bin/g9-lab "$M" --fifo $D/fifo "$@" >> $D/log 2>&1
  rc=$?; echo "== $(date +%H:%M:%S) g9-lab exit $rc" >> $D/log; exit $rc ;;
cmd)
  [ -p $D/fifo ] || { echo "no fifo: is the lab serving?"; exit 1; }
  grep -q "## ready" $D/log 2>/dev/null || { echo "the lab is not ready yet (see $D/log)"; exit 1; }
  n0=$(grep -c "^## done" $D/log)
  printf '%s\n' "$2" | timeout 10 tee $D/fifo > /dev/null || { echo "cannot write to the fifo"; exit 1; }
  t=${3:-900}; s=$(date +%s)
  while [ $(grep -c "^## done" $D/log) -le $n0 ]; do
    grep -q "g9-lab exit" $D/log && { tail -5 $D/log; exit 1; }
    [ $(( $(date +%s) - s )) -gt $t ] && { echo "timeout after $t s"; exit 1; }
    sleep 0.2
  done
  awk -v n=$n0 '/^## done/ { c++; if (c > n) exit } c == n && !/^## done/' $D/log | sed '/^## ready/d' ;;
co)
  SRC=$2; OUT=${3:-$D/$(basename ${SRC%.*}).co}; LIKE=${4:-}
  if [ -z "$LIKE" ]; then case $(realpath $SRC) in $ROOT/src/*) LIKE=${SRC#$ROOT/};; *) LIKE=src/kernels/mv.hip;; esac; fi
  LIKE=$(realpath --relative-to=$ROOT $LIKE)
  B=$(awk -v s="$ROOT/$LIKE" '$1 == "build" && index($0, s " ") { f = 1; next } f && /^  (DEFINES|INCLUDES|FLAGS) = / { sub(/^  [A-Z]+ = /, ""); printf "%s ", $0 } f && /^$/ { exit }' build/build.ninja)
  [ -n "$B" ] || { echo "no compile flags for $LIKE in build/build.ninja"; exit 1; }
  s=$(date +%s)
  G9_ENV="${G9_ENV:-}" scripts/run.sh nice -n 19 /opt/rocm/llvm/bin/clang++ $B -x hip --cuda-device-only --no-gpu-bundle-output \
    -o $(realpath -m $OUT) $(realpath $SRC)
  rc=$?; echo "co $SRC (flags of $LIKE) -> $OUT: exit $rc in $(( $(date +%s) - s )) s"; exit $rc ;;
syms)
  scripts/run.sh bash -c "/opt/rocm/llvm/bin/llvm-readelf -sW $(realpath $2) | awk '\$4 == \"FUNC\" && (\$5 == \"GLOBAL\" || \$5 == \"WEAK\") { print \$8 }' | sort -u" \
    | grep -v "^$" | { [ -n "${3:-}" ] && grep -- "$3" || cat; } | while read s; do printf "%s\n    %s\n" "$s" "$(echo $s | c++filt)"; done ;;
*) sed -n 2,12p "$0"; exit 1 ;;
esac
