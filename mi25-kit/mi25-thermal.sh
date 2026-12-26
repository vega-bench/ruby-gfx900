#!/usr/bin/env bash
# Sustained-load thermal guardrails for MI25 / WX 9100 (Vega 10) cards: telemetry, a power cap for the length of one
# command, and a watchdog. Uses only the amdgpu hwmon files; no VBIOS, pp_table or clock writes.
#
#   mi25-thermal.sh status                 a line a card: edge / junction / HBM, watts, cap (no root)
#   mi25-thermal.sh cool [EDGE_C]          wait until every card's edge is below EDGE_C (default 50; no root)
#   mi25-thermal.sh run [options] -- CMD.. run CMD under the watchdog, then print each card's peaks (root only for --cap / --floor)
#   mi25-thermal.sh cap WATTS              set every card's cap and leave it (root)
#
# run options:
#   --cap W          power cap while CMD runs
#   --floor W        pace: step the cap down 10 W at a time to W while a card's junction is at --soft or above, back up once it
#                    is 6 C below. Per card, and never above the cap it started from (or --cap)
#   --soft C         where pacing starts (default 80)
#   --junction C, --hbm C, --edge C    hard limits (85, 80, 75): CMD is stopped at once and the exit code is 99
#   --on-stop CMD    also run this shell command on a stop. `docker run` needs it (e.g. "docker kill NAME"): a signal to
#                    the client may not stop the container
#   --log FILE       a CSV line a card and sample: seconds,card,edge,junction,hbm,watts,cap
#
# Every cap is put back on exit, Ctrl-C and kill included (not on kill -9: `cap` with the card's power1_cap_default). If
# something else changed a cap meanwhile (a fan / power daemon), that value stays and is reported: a run whose cap moved is
# not a measurement at that cap. MIN_W (100) and the card's own power1_cap_max bound every write.
set -uo pipefail
export LC_ALL=C

HWMON_ROOT="${HWMON_ROOT:-/sys/class/hwmon}"   # a fake tree for tests
MIN_W="${MIN_W:-100}"
die() { echo "mi25-thermal: $*" >&2; exit 2; }

CARDS=(); NAMES=()
for h in "$HWMON_ROOT"/hwmon*; do
  [[ "$(cat "$h/name" 2>/dev/null)" == amdgpu ]] || continue
  case "$(cat "$h/device/device" 2>/dev/null)" in 0x6860 | 0x6861) ;; *) continue ;; esac
  CARDS+=("$h"); NAMES+=("$(basename "$(readlink -f "$h/device")")")
done

rd_u() { local v=""; read -r v 2>/dev/null < "$1" || return 1; [[ "$v" =~ ^[0-9]+$ ]] || return 1; echo "$v"; }
rd_temp() { local v; v=$(rd_u "$1") || return 1; ((v > 0)) || return 1; echo $((v / 1000)); }
rd_cap() { local v; v=$(rd_u "${CARDS[$1]}/power1_cap") || return 1; echo $((v / 1000000)); }
sample() {   # card index -> E J M (C), P C (W); returns non-zero if any temperature sensor is unreadable or <= 0 mC
  local h=${CARDS[$1]} p v
  SENSOR_ERR=""
  E=$(rd_temp "$h/temp1_input") || { SENSOR_ERR="temp1_input (edge)"; return 1; }
  J=$(rd_temp "$h/temp2_input") || { SENSOR_ERR="temp2_input (junction)"; return 1; }
  M=$(rd_temp "$h/temp3_input") || { SENSOR_ERR="temp3_input (HBM)"; return 1; }
  p=$h/power1_average; [[ -e $p ]] || p=$h/power1_input
  v=$(rd_u "$p") || v=0; P=$((v / 1000000))
  v=$(rd_u "$h/power1_cap") || v=0; C=$((v / 1000000))
}
set_cap() {   # card index, watts; checks that it took
  local h=${CARDS[$1]} w=$2 mx cur
  mx=$(rd_u "$h/power1_cap_max") || { echo "mi25-thermal: ${NAMES[$1]}: cannot read power1_cap_max" >&2; return 1; }
  mx=$((mx / 1000000))
  ((w >= MIN_W && w <= mx)) || { echo "mi25-thermal: ${NAMES[$1]}: $w W is outside $MIN_W .. $mx W" >&2; return 1; }
  { echo $((w * 1000000)) > "$h/power1_cap"; } 2>/dev/null || { echo "mi25-thermal: ${NAMES[$1]}: cannot write power1_cap (root?)" >&2; return 1; }
  cur=$(rd_cap "$1") && ((cur == w)) || { echo "mi25-thermal: ${NAMES[$1]}: the cap did not take" >&2; return 1; }
}
num() { [[ "${2:-}" =~ ^[0-9]+$ ]] || die "$1 needs a whole number"; }

((${#CARDS[@]})) || die "no MI25 / WX 9100 found"
sub=${1:-status}; (($#)) && shift
case "$sub" in
status)
  for i in "${!CARDS[@]}"; do
    sample "$i" || die "${NAMES[$i]}: unreadable/dead sensor $SENSOR_ERR"
    echo "${NAMES[$i]}: edge $E C, junction $J C, HBM $M C, $P W (cap $C W)"
  done ;;
cool)
  lim=${1:-50}; num cool "$lim"
  while :; do
    hot=0; for i in "${!CARDS[@]}"; do sample "$i" || die "${NAMES[$i]}: unreadable/dead sensor $SENSOR_ERR"; ((E < lim)) || hot=1; done
    ((hot)) || exit 0
    sleep 2
  done ;;
cap)
  num cap "${1:-}"
  for i in "${!CARDS[@]}"; do set_cap "$i" "$1" || exit 2; done ;;
run)
  cap=0 floor=0 soft=80 lj=85 lm=80 le=75 stopcmd="" log=""
  while (($#)); do
    case "$1" in
      --cap) num "$1" "${2:-}"; cap=$2; shift 2 ;;
      --floor) num "$1" "${2:-}"; floor=$2; shift 2 ;;
      --soft) num "$1" "${2:-}"; soft=$2; shift 2 ;;
      --junction) num "$1" "${2:-}"; lj=$2; shift 2 ;;
      --hbm) num "$1" "${2:-}"; lm=$2; shift 2 ;;
      --edge) num "$1" "${2:-}"; le=$2; shift 2 ;;
      --on-stop) stopcmd=${2:-}; shift 2 || die "--on-stop needs a command" ;;
      --log) log=${2:-}; shift 2 || die "--log needs a file" ;;
      --) shift; break ;;
      *) die "unknown option $1 (the command goes after --)" ;;
    esac
  done
  (($#)) || die "run: no command"
  ((!floor || soft < lj)) || die "--soft must be below --junction"
  orig=() top=() want=() pe=() pj=() pm=() pp=() sum=() n=0 pid="" moved=0 stopped=0
  for i in "${!CARDS[@]}"; do
    sample "$i" || die "${NAMES[$i]}: unreadable/dead sensor $SENSOR_ERR"
    orig[i]=$C; want[i]=$C; top[i]=$C; pe[i]=0; pj[i]=0; pm[i]=0; pp[i]=0; sum[i]=0
  done
  restore() {
    trap - EXIT; trap '' INT TERM HUP   # nothing may cut the restore short
    local i cur ok=1
    [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null && kill -TERM -- "-$pid" 2>/dev/null
    for i in "${!CARDS[@]}"; do
      ((want[i] == orig[i])) && continue          # never touched
      cur=$(rd_cap "$i") || cur=-1
      if ((cur >= 0 && cur != want[i])); then echo "mi25-thermal: ${NAMES[$i]}: another writer set the cap to $cur W; left as it is" >&2; continue; fi
      set_cap "$i" "${orig[$i]}" || ok=0
    done
    ((ok)) || { echo "mi25-thermal: A CAP WAS NOT RESTORED: check status" >&2; exit 3; }
  }
  trap restore EXIT; trap 'exit 130' INT TERM HUP
  if ((cap)); then
    for i in "${!CARDS[@]}"; do set_cap "$i" "$cap" || exit 2; want[i]=$cap; top[i]=$cap; done
  fi
  [[ -n $log ]] && echo "s,card,edge,junction,hbm,watts,cap" > "$log"
  set -m; "$@" & pid=$!; set +m                    # its own process group: a stop reaches its children
  t0=$SECONDS
  while kill -0 "$pid" 2>/dev/null; do
    n=$((n + 1))
    for i in "${!CARDS[@]}"; do
      if ! sample "$i"; then
        if ((!stopped)); then
          echo "mi25-thermal: STOP: ${NAMES[$i]}: unreadable/dead sensor $SENSOR_ERR (failing closed)" >&2
          stopped=1
          kill -TERM -- "-$pid" 2>/dev/null
          [[ -n $stopcmd ]] && bash -c "$stopcmd" >&2
          { sleep 5; kill -KILL -- "-$pid" 2>/dev/null; } &
        fi
        continue
      fi
      ((E > pe[i])) && pe[i]=$E; ((J > pj[i])) && pj[i]=$J; ((M > pm[i])) && pm[i]=$M; ((P > pp[i])) && pp[i]=$P
      sum[i]=$((sum[i] + P))
      [[ -n $log ]] && echo "$((SECONDS - t0)),${NAMES[$i]},$E,$J,$M,$P,$C" >> "$log"
      ((C == want[i])) || moved=1
      if ((!stopped && (J >= lj || M >= lm || E >= le))); then
        echo "mi25-thermal: STOP: ${NAMES[$i]} edge $E C, junction $J C, HBM $M C (limits $le / $lj / $lm)" >&2
        stopped=1
        kill -TERM -- "-$pid" 2>/dev/null
        [[ -n $stopcmd ]] && bash -c "$stopcmd" >&2
        { sleep 5; kill -KILL -- "-$pid" 2>/dev/null; } &
      elif ((floor && C == want[i] && n % 4 == 0)); then   # every 2 s: the junction follows a cap step within about one
        w=$C
        ((J >= soft)) && w=$((C - 10 > floor ? C - 10 : floor))
        ((J <= soft - 6)) && w=$((C + 10 < top[i] ? C + 10 : top[i]))
        ((w != C)) && { set_cap "$i" "$w" || exit 2; want[i]=$w; }
      fi
    done
    sleep 0.5
  done
  wait "$pid"; rc=$?
  pid=""
  for i in "${!CARDS[@]}"; do
    echo "mi25-thermal: ${NAMES[$i]}: peak edge ${pe[$i]} C, junction ${pj[$i]} C, HBM ${pm[$i]} C, ${pp[$i]} W (mean $((n ? sum[i] / n : 0)) W over $((SECONDS - t0)) s), cap ${want[$i]} W" >&2
  done
  ((moved)) && echo "mi25-thermal: NOTE: another writer changed a cap during the run" >&2
  ((stopped)) && rc=99
  exit $rc ;;
*) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
