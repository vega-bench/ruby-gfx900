# tests/lib.sh: helpers for tests/release.sh (sourced)
PORT=${G9_TEST_PORT:-18190}
# G9_GATE_LABEL: this run's container label and name prefix (two gate jobs at once, one a GPU, each its own)
TLAB=${G9_GATE_LABEL:-1}; TPRE=ruby-test${G9_GATE_LABEL:+-$G9_GATE_LABEL}
UNIT="g9-fast-test g9-iq3-items-test g9-read-order-test g9-read-cuts-test g9-sampler-test g9-release-units g9-clef-test g9-api-test g9-stream-test g9-inkstream-test g9-inktools-test g9-grammar-test g9-q4tools-test g9-q4fuzz g9-q4bool-test g9-loader-test g9-native-runtime-test g9-responses-ws-test g9-pipe-test g9-fit-test"
FAILS=0
# G9_GATE_PART: only these parts of the gate run, "A,B,T" (unset: all), so one gate can be many small jobs on two cards.
# A B C M R as the layers; D agent, SDKs, chat; T tools.py ("T:1/2": half its requests, judged by tools_merge.py); E G H;
# IE edits with slots, IS soak a model; IL long prompt, I4 I8 soaks, IA agents, ID desk, IK checkpoint spill; S.
part() { [ -z "${G9_GATE_PART:-}" ] || [[ ",$G9_GATE_PART," == *",$1,"* || ",$G9_GATE_PART," == *",$1:"* ]]; }
TPART=$(echo ",${G9_GATE_PART:-}," | grep -oE ",T:[0-9]+/[0-9]+," | tr -d ",T:")

res() {   # res NAME PASS|FAIL DETAIL: a FAIL that tests/waivers.txt lists (unexpired) becomes WAIVED
  local name=$1 st=$2 w; shift 2; local d="$*"   # w local: the D and E loops call res inside their own "for w"
  if [ "$st" = FAIL ] && w=$(waiver "$name"); then st=WAIVED; d="$d [waiver: $w]"; fi
  [ "$st" = FAIL ] && FAILS=$((FAILS + 1)) && echo 1 >> "$OUT/.fails"
  printf '%-6s %s: %s\n' "$st" "$name" "$d" | tee -a "$OUT/SUMMARY.txt"
  python3 -I -c 'import json,sys; print(json.dumps({"check": sys.argv[1], "status": sys.argv[2], "detail": sys.argv[3]}))' "$name" "$st" "$d" >> "$OUT/results.jsonl"
}
waiver() {   # "check  YYYY-MM-DD(expiry)  reason" lines; prints the reason of an unexpired match
  [ -f "$T/waivers.txt" ] || return 1
  awk -v c="$1" -v today="$(date +%F)" '$1 == c && $2 >= today { $1 = ""; $2 = ""; sub(/^ +/, ""); print; f = 1; exit } END { exit !f }' "$T/waivers.txt"
}
# A check program's lines count only when it also ended properly: a crash, a timeout or an empty log is a FAIL by itself.
ended() {   # ended NAME LOG EXIT
  local name=$1 log=$2 rc=$3
  if ! grep -qE '^(PASS|FAIL) ' "$log" 2>/dev/null; then res "$name" FAIL "no results, exit $rc ($(basename "$log"))"
  elif [ "$rc" -ge 124 ] || { [ "$rc" != 0 ] && ! grep -q '^FAIL ' "$log"; }; then res "$name" FAIL "stopped before its end, exit $rc ($(basename "$log"))"; fi
}
checks() {   # checks NAME LOG PREFIX COMMAND...: run it, report its lines as PREFIX<check>, and that it ended
  local name=$1 log=$2 pre=$3 rc st c detail; shift 3
  "$@" > "$log" 2> "$log.err" < /dev/null; rc=$?
  while read -r st c detail; do res "$pre$c" "$st" "$detail"; done < <(grep -E '^[A-Z]+ ' "$log")
  ended "$name" "$log" "$rc"
}
layer() { echo "-- $1. $2" | tee -a "$OUT/SUMMARY.txt"; }
finish() {
  docker ps -aq --filter label=ruby.test=$TLAB | xargs -r docker rm -f > /dev/null 2>&1
  local n; n=$( [ -f "$OUT/.fails" ] && wc -l < "$OUT/.fails" || echo 0)
  echo "== $(date '+%F %T') $([ "$n" = 0 ] && echo "GATE PASS" || echo "GATE FAIL: $n failed checks")" | tee -a "$OUT/SUMMARY.txt"
  rm -f "$OUT/.fails"; [ "$n" = 0 ]; exit $?
}
trap 'docker ps -aq --filter label=ruby.test=$TLAB | xargs -r docker rm -f > /dev/null 2>&1' EXIT

models_dir() { [ -f scripts/local.env ] && . scripts/local.env; echo "${G9_MODELS:-${G9_MOUNT:-$HOME/models}}"; }
models_conf() { if [ -f "$T/models.local" ]; then cat "$T/models.local"; else cat "$T/models.conf"; fi; }

gpu_card() {   # sysfs dir of this job's GPU (the first one in ROCR_VISIBLE_DEVICES; else card of GPU 0)
  local u=${ROCR_VISIBLE_DEVICES%%,*} c
  for c in /sys/class/drm/card[0-9]*/device; do
    [ -f "$c/gpu_busy_percent" ] || continue
    if [ -z "$u" ] || [ "GPU-$(cat "$c/unique_id" 2>/dev/null)" = "$u" ]; then echo "$c"; return; fi
  done
}
gpu_clean() {   # no test containers left, VRAM back under 1 GB (waits up to 60 s: freeing is a little late)
  local c u i; c=$(gpu_card)
  if [ -n "$(docker ps -aq --filter label=ruby.test=$TLAB)" ]; then res "clean.$1" FAIL "test containers still there"; return 1; fi
  [ -n "$c" ] || { res "clean.$1" FAIL "cannot find this job's GPU in sysfs"; return 1; }
  for i in $(seq 60); do u=$(cat "$c/mem_info_vram_used"); [ "$u" -lt 1000000000 ] && return 0; sleep 1; done
  res "clean.$1" FAIL "VRAM in use: $((u / 1048576)) MB on $(basename "$(readlink -f "$c")")"; return 1
}
srv_start() {   # srv_start NAME MODELDIR FILE [ENV=VAL ...]: a named, labelled server on 127.0.0.1:PORT; waits for ready
  local name=$1 d=$2 f=$3 e="" i; shift 3
  for i in "$@"; do e="$e -e $i"; done
  docker rm -f "$TPRE-$name" > /dev/null 2>&1
  docker run -d --name "$TPRE-$name" --label ruby.test=$TLAB --device=/dev/kfd --device=/dev/dri --group-add video \
    --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined ${SRV_DOCKER:-} -p 127.0.0.1:$PORT:8080 \
    -v "$d:/models:ro" ${SRV_VOL:-} -e MODEL="$f" -e CTX=${G9_TEST_CTX:-32768} $e "$IMG" > /dev/null || return 1
  SRV_S=0
  for i in $(seq 300); do
    docker logs "$TPRE-$name" 2>&1 | grep -q "g9-server: .* on http://" && return 0
    [ "$(docker inspect -f '{{.State.Running}}' "$TPRE-$name" 2>/dev/null)" = true ] || return 1
    sleep 2; SRV_S=$((SRV_S + 2))
  done
  return 1
}
srv_stop() { docker logs "$TPRE-$1" > "$OUT/$1-server.log" 2>&1; docker rm -f "$TPRE-$1" > /dev/null 2>&1; pauses "$1"; }
# the server's own "slow step" lines (a step of the writing chats over 250 ms; the Qwen engines log them): one over 1.5 s
# fails. Not judged under the memory limit of I-ckpt, which starves the server on purpose.
pauses() {
  local l="$OUT/$1-server.log" m n; grep -aq "g9-server: .* on http://" "$l" || return 0
  case "$1" in *-prev|*-I-ckpt) return 0 ;; esac
  n=$(grep -ac "slow step:" "$l"); m=$(grep -a "slow step:" "$l" | grep -oE ", [0-9]+ ms \(" | grep -oE "[0-9]+" | sort -n | tail -1); m=${m:-0}
  if [ "$m" -gt 1500 ]; then res "P.$1.pauses" FAIL "$n slow steps, the longest $m ms ($1-server.log)"; else res "P.$1.pauses" PASS "$n slow steps, the longest $m ms"; fi
}
