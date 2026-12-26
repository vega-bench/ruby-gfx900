#!/usr/bin/env bash
# mi25-thermal.sh against a fake hwmon tree: no card, no root. Prints "thermal: N checks, all passed" or FAILs (exit 1).
set -u
T=$(cd "$(dirname "$0")" && pwd)/mi25-thermal.sh
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
ok=0; bad=0
check() { if eval "$2"; then ok=$((ok + 1)); else bad=$((bad + 1)); echo "FAIL $1"; fi; }
card() {   # hwmon index, edge, junction, hbm (C)
  local h=$D/hwmon$1; mkdir -p "$h/device"
  echo amdgpu > "$h/name"; echo 0x6861 > "$h/device/device"
  echo $(($2 * 1000)) > "$h/temp1_input"; echo $(($3 * 1000)) > "$h/temp2_input"; echo $(($4 * 1000)) > "$h/temp3_input"
  echo 120000000 > "$h/power1_average"; echo 250000000 > "$h/power1_cap"; echo 250000000 > "$h/power1_cap_max"
}
capof() { echo $(($(cat "$D/hwmon$1/power1_cap") / 1000000)); }
export HWMON_ROOT=$D
mkdir -p "$D/hwmon0"; echo coretemp > "$D/hwmon0/name"   # not a card
card 1 40 45 42; card 2 41 47 43

out=$($T status); check "status: a line a card" '[[ $(grep -c "cap 250 W" <<< "$out") == 2 ]]'
$T cool 50; check "cool: already cool" '(($? == 0))'

$T run --cap 200 -- bash -c "cat $D/hwmon1/power1_cap $D/hwmon2/power1_cap > $D/seen; exit 7" 2> "$D/err"; rc=$?
check "run: the command's exit code" '((rc == 7))'
check "run --cap 200: both cards capped meanwhile" '[[ $(sort -u "$D/seen") == 200000000 ]]'
check "run: caps restored" '[[ $(capof 1) == 250 && $(capof 2) == 250 ]]'
check "run: a peak line a card" '[[ $(grep -c "peak edge" "$D/err") == 2 ]]'

$T run --cap 300 -- touch "$D/ran" 2> /dev/null; rc=$?
check "cap above the card's maximum refused, nothing run" '((rc == 2)) && [[ ! -e $D/ran ]]'
$T run --cap 20 -- touch "$D/ran" 2> /dev/null; rc=$?
check "cap below MIN_W refused" '((rc == 2)) && [[ ! -e $D/ran ]] && [[ $(capof 1) == 250 ]]'

(sleep 1; echo 86000 > "$D/hwmon2/temp2_input") &
s=$SECONDS; $T run --cap 220 --on-stop "touch $D/hook" --log "$D/log" -- sleep 30 2> "$D/err"; rc=$?
check "junction limit: stopped, exit 99" '((rc == 99 && SECONDS - s < 10))'
check "junction limit: the --on-stop command ran, caps restored" '[[ -e $D/hook && $(capof 1) == 250 && $(capof 2) == 250 ]]'
check "log: a line a card and sample" 'grep -q ",86,43,120,220" "$D/log"'
card 2 41 47 43

(sleep 1; echo 82000 > "$D/hwmon1/temp2_input"; sleep 6; echo 60000 > "$D/hwmon1/temp2_input") &
(sleep 6.5; echo "$(capof 1) $(capof 2)" > "$D/mid") &
$T run --floor 230 -- sleep 14 2> "$D/err"; rc=$?
check "--floor: the hot card stepped down to the floor, the other one left alone" '[[ $(cat "$D/mid") == "230 250" ]]'
check "--floor: back up once cool" '((rc == 0)) && grep -q "cap 250 W" "$D/err" && [[ $(capof 1) == 250 ]]'
card 1 40 45 42

$T run --cap 200 -- sleep 30 2> /dev/null & p=$!; sleep 1.5; kill -TERM $p; wait $p
check "killed: caps restored" '[[ $(capof 1) == 250 && $(capof 2) == 250 ]]'

(sleep 1; echo 170000000 > "$D/hwmon1/power1_cap") &
$T run --cap 200 -- sleep 3 2> "$D/err"
check "another writer's cap is left and reported" '[[ $(capof 1) == 170 && $(capof 2) == 250 ]] && grep -q "another writer" "$D/err"'
card 1 40 45 42; card 2 41 47 43

rm -f "$D/hwmon2/temp3_input"
$T status >/dev/null 2> "$D/err"; rc=$?
check "dead HBM sensor: status fails closed" '((rc == 2)) && grep -q "temp3_input" "$D/err"'
$T run -- touch "$D/dead_ran" 2> "$D/err"; rc=$?
check "dead HBM sensor: run refuses to start" '((rc == 2)) && [[ ! -e $D/dead_ran ]]'
card 2 41 47 43

rm -f "$D/dead_hook"
(sleep 1; echo 0 > "$D/hwmon2/temp2_input") &
s=$SECONDS; $T run --cap 220 --on-stop "touch $D/dead_hook" -- sleep 30 2> "$D/err"; rc=$?
check "dead sensor mid-run: stopped fail-closed, exit 99" '((rc == 99 && SECONDS - s < 10)) && grep -q "failing closed" "$D/err"'
check "dead sensor mid-run: --on-stop ran and caps restored" '[[ -e $D/dead_hook && $(capof 1) == 250 && $(capof 2) == 250 ]]'

((bad)) && { echo "thermal: $bad of $((ok + bad)) checks FAILED"; exit 1; }
echo "thermal: $ok checks, all passed"
