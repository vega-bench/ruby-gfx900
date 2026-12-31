# tests/full.sh: layers D-I of tests/release.sh (sourced). Every comparison is with --prev on this machine, this
# session: the same request, the same model, the two images one after the other.
#   D. tool calls: tools.py (287 requests: schemas, values, multi-turn loops), agent.py, the OpenAI SDK checks,
#      chatdemo.py (Ruby-Harness end to end: tools, refusals, speed line, /v1/diag, n_ctx, edit, AGENTS.md, modules,
#      prompt files, sessions, /model, --root, /issue; its image check runs in E)
#   E. vision: four fixed image requests (vision.py), replies equal to the previous release's
#   G. numerics: greedy text equal to the previous release's, --check-n, short KLD under gate.conf's bound
#   H. speed (cool GPU): pp512, decode at MTP 0 and 1; -5 % or worse than the previous release is a FAIL
#   I. long context and load: a ~200K-token streamed prompt with keep-alives (host KV), a slots soak (solo == concurrent)
GATE=$T/gate.conf; [ -f "$T/gate.local" ] && GATE=$T/gate.local
KLDD=${G9_KLD:-$HOME/LLMs/gfx906-engine/kld}
NODE=${G9_TEST_NODE:-$(command -v node || echo $HOME/.local/opt/node/bin/node)}
export G9_TEST_OPENAI=${G9_TEST_OPENAI:-$HOME/.local/opt/node/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/openai/index.mjs}
export G9_TEST_ANTHROPIC=${G9_TEST_ANTHROPIC:-$HOME/.local/opt/node/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/@anthropic-ai/sdk/index.mjs}
! part G || [ -x build/bin/g9-kld ] || bash scripts/build.sh g9-kld > "$OUT/G-build.log" 2>&1 || res G.build FAIL "g9-kld did not build (G-build.log)"
gate() { awk -v n="$1" -v c="$2" '$1 == n { print $c }' "$GATE"; }
# G9_GATE_PAPER=FILE: the previous release's recorded figures ("name test value": tools = tool-call failures of 287;
# pp, d0, d1, d3 = tok/s). A check with a figure there does not run the previous image; one without runs it as before.
PAPER=${G9_GATE_PAPER:-}; [ -z "$PAPER" ] || [ -f "$PAPER" ] || { res full.paper FAIL "no file $PAPER"; finish; }
paper() { [ -n "$PAPER" ] && awk -v n="$1" -v t="$2" '$1 == n && $2 == t { print $3; exit }' "$PAPER"; }
# G9_GATE_SCOPE=FILE (tests/scope-2.1.1.conf): a patch release's gate leaves out what its diff does not touch.
# G9_GATE_RECORDED=DIR: the previous release's own gate output (DIR/*/): its texts are compared with, not made again.
SCOPE=${G9_GATE_SCOPE:-}; [ -z "$SCOPE" ] || [ -f "$SCOPE" ] || { res full.scope FAIL "no file $SCOPE"; finish; }
scope() { [ -n "$SCOPE" ] && awk -v k="$1" -v n="$2" -v c="${3:-}" '$1 == k && $2 == n && (c == "" || $3 == c) { $1 = $2 = ""; if (c != "") $3 = ""; sub(/^ +/, ""); print; f = 1; exit } END { exit !f }' "$SCOPE"; }
skips() { local r; r=$(scope skip "$1" "$2") || return 1; [ -n "${3:-}" ] || echo "SKIP   $1.$2: $r" | tee -a "$OUT/SUMMARY.txt"; }
recorded() { [ -n "${G9_GATE_RECORDED:-}" ] && ls "$G9_GATE_RECORDED"/*/"$1" 2>/dev/null | head -1; }
if [ -z "$PREV" ]; then res full.prev FAIL "layers D-I compare with the last release: pass --prev IMAGE"; finish; fi
docker image inspect "$PREV" > /dev/null 2>&1 || { res full.prev FAIL "no image $PREV"; finish; }
[ -x "$NODE" ] && [ -f "$G9_TEST_OPENAI" ] || res D.sdk.setup FAIL "node ($NODE) or the OpenAI SDK (G9_TEST_OPENAI=$G9_TEST_OPENAI) missing"
[ -f "$G9_TEST_ANTHROPIC" ] || res D.sdk.setup-anthropic FAIL "the Anthropic SDK (G9_TEST_ANTHROPIC=$G9_TEST_ANTHROPIC) missing"
gen() {   # gen WHICH(cur|prev) MODELPATH ARGS...: g9-gen from the image, the model's folder at /models
  local im=$IMG; [ "$1" = prev ] && im=$PREV; local m=$2; shift 2
  timeout 1800 docker run --rm --label ruby.test=$TLAB --device=/dev/kfd --device=/dev/dri --group-add video --group-add "$(getent group render | cut -d: -f3)" \
    --security-opt seccomp=unconfined -v "$(dirname "$m"):/models:ro" "$im" g9-gen "/models/$(basename "$m")" "$@" < /dev/null
}
cool() {   # wait (up to 10 min) for the GPU edge under 45 C: speed numbers come from a cool card
  local c h i; c=$(gpu_card); h=$(ls "$c"/hwmon/hwmon*/temp1_input 2>/dev/null | head -1); [ -n "$h" ] || return 0
  for i in $(seq 120); do [ "$(cat "$h")" -lt 45000 ] && return 0; sleep 5; done
}
cmpjson() {   # cmpjson CHECK A.json B.json: PASS if every reply is equal
  python3 -I - "$@" <<'PY'
import json, sys
c, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
try: A = json.load(open(a)); B = json.load(open(b))
except Exception as e: print("FAIL %s cannot read %s" % (c, e)); sys.exit()
bad = [k for k in B if A.get(k) != B[k]]
print(("PASS %s all %d replies equal to the previous release" % (c, len(B))) if not bad else
      ("FAIL %s differ from the previous release: %s; first: %r vs prev %r" % (c, bad, (A.get(bad[0]) or "")[:80], B[bad[0]][:80])))
PY
}
SRV_IMG_SAVE=$IMG
declare -A ENDED
while read -r name dir file env; do
  case "$name" in ""|\#*) continue ;; esac
  [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
  M=$(models_dir)/$dir/$file; [ -f "$M" ] || { res D.$name.model FAIL "model file missing: $M"; continue; }
  mp=$(gate $name 2); kb=$(gate $name 3); kmax=$(gate $name 4)

  if part D || part T; then
  layer D "tool calls: $name"
  for k in tools chat sdk; do if [ $k = tools ]; then part T; else part D; fi && skips $name $k; done
  tq=; scope quick $name tools > /dev/null && tq=--quick; rt=$(recorded "D-$name-tools-cur.json")
  ptools=$(paper $name tools); dws="cur prev"
  if [ -n "$tq" ]; then
    if [ -n "$rt" ]; then dws=cur
    else rt="$OUT/D-$name-tools-prev.json"
    fi
  elif [ -n "$ptools" ]; then dws=cur
  fi
  ENDED=(); ra=0; rc=0; rs=0; rt2=0
  for w in $dws; do
    IMG=$SRV_IMG_SAVE; [ $w = prev ] && IMG=$PREV
    if ! srv_start "$name-D-$w" "$(dirname "$M")" "$(basename "$M")" $env; then res D.$name.start-$w FAIL "server did not come up"; srv_stop "$name-D-$w"; continue; fi
    ! part T || skips $name tools q || timeout 5400 python3 -I "$T/tools.py" $PORT "$OUT/D-$name-tools-$w.json" $tq ${TPART:+--part $TPART} > "$OUT/D-$name-tools-$w.txt" 2>&1
    ! part D || timeout 1800 python3 -I "$T/agent.py" $PORT "$OUT" "D-$name-agent-$w" > "$OUT/D-$name-agent-$w.txt" 2>&1; ra=$?
    ! part D || skips $name chat q || timeout 2700 python3 -I "$T/chatdemo.py" $PORT "$OUT" "D-$name-chat-$w" > "$OUT/D-$name-chat-$w.txt" 2>&1; rc=$?
    ! part D || skips $name sdk q || [ ! -x "$NODE" ] || timeout 1800 "$NODE" "$T/sdk.mjs" $PORT > "$OUT/D-$name-sdk-$w.txt" 2>&1; rs=$?
    ! part D || skips $name sdk q || [ ! -x "$NODE" ] || timeout 1800 "$NODE" "$T/sdk-anthropic.mjs" $PORT >> "$OUT/D-$name-sdk-$w.txt" 2>&1; rt2=$?
    [ "$w" = cur ] && { ENDED[agent]=$ra; ENDED[chat]=$rc; ENDED[sdk]=$(( rs > rt2 ? rs : rt2 )); }
    if part D && [ "$w" = cur ] && ! skips "$name" sdk q && [ -x "$NODE" ]; then
      responses_log="$OUT/D-$name-responses-cur.txt"
      if ! timeout 1800 "$NODE" "$T/sdk-responses.mjs" "$PORT" > "$responses_log" 2>&1 ||
         [ "$(grep -c '^PASS D.sdk-responses[.]' "$responses_log")" != 6 ] || grep -q '^FAIL ' "$responses_log"; then
        res "D.$name.responses" FAIL "missing or failed Responses SDK checks in $responses_log"
      else
        res "D.$name.responses" PASS "6 Responses SDK checks"
      fi
    fi
    srv_stop "$name-D-$w"; gpu_clean "after $name D $w" || break 2
  done
  IMG=$SRV_IMG_SAVE
  fc=$(grep -oE '[0-9]+ FAILED' "$OUT/D-$name-tools-cur.txt" | grep -oE '^[0-9]+'); fp=$(grep -oE '[0-9]+ FAILED' "$OUT/D-$name-tools-prev.txt" 2>/dev/null | grep -oE '^[0-9]+')
  [ -n "$ptools" ] && fp=$ptools
  if ! part T || skips $name tools q; then :
  elif [ -n "$TPART" ] && [ -z "$tq" ]; then
    if grep -q "^SUM" "$OUT/D-$name-tools-cur.txt" 2>/dev/null; then res D.$name.tools-part PASS "part $TPART ran, judged with the others (tools_merge.py): $(grep SUM "$OUT/D-$name-tools-cur.txt" | cut -c6-90)"
    else res D.$name.tools-part FAIL "no result (D-$name-tools-cur.txt)"; fi
  elif [ -n "$tq" ]; then while read -r st c detail; do res "$c" "$st" "$detail"; done < <(python3 -I "$T/tools_same.py" D.$name.tools-quick "$OUT/D-$name-tools-cur.json" "$rt" 2>&1 || echo "FAIL D.$name.tools-quick no comparison")
  elif [ -z "$fc" ] || [ -z "$fp" ]; then res D.$name.tools FAIL "no result (cur '${fc}', prev '${fp}'; D-$name-tools-*.txt)"
  elif [ "$fc" -le "$fp" ]; then res D.$name.tools PASS "$(grep SUM "$OUT/D-$name-tools-cur.txt" | cut -c1-90) (prev: $fp failed)"
  else res D.$name.tools FAIL "$fc failed, the previous release $fp ($(grep SUM "$OUT/D-$name-tools-cur.txt" | cut -c6-90))"; fi
  for k in agent sdk chat; do
    part D || break
    skips $name $k q && continue
    ended D.$name.$k-end "$OUT/D-$name-$k-cur.txt" "${ENDED[$k]:-1}"
    while read -r st c detail; do   # a check failing here and on the previous release is not a regression: PASS, noted
      [ "$st" = FAIL ] && grep -q "^FAIL $c " "$OUT/D-$name-$k-prev.txt" 2>/dev/null && { st=PASS; detail="fails on the previous release too: $detail"; }
      res "${c/D./D.$name.}" "$st" "$detail"
    done < <(grep -E '^(PASS|FAIL) ' "$OUT/D-$name-$k-cur.txt")
  done
  fi

  si=$(scope image $name)
  if ! part E; then :
  elif [ -n "$si" ]; then   # the short image check
    layer E "images, short: $name"; skips $name vision; skips $name video
    al=alone; [ $name = qwen4 ] && al=
    pj=$(recorded "E-$name-cur.json"); ws=cur; [ -z "$pj" ] && { ws="cur prev"; pj="$OUT/E-$name-image-prev.json"; }
    for w in $ws; do
      IMG=$SRV_IMG_SAVE; [ $w = prev ] && { IMG=$PREV; al=alone; }
      if SRV_VOL="-v $(models_dir):/all:ro" srv_start "$name-E-$w" "$(dirname "$M")" "$(basename "$M")" $env $([ -z "$al" ] && echo SLOTS=2 CTX=16384) MMPROJ="/all/$si"; then
        timeout 1800 python3 -I "$T/vision_busy.py" $PORT "$OUT/E-$name-image-$w.json" "$T/img" $al > "$OUT/E-$name-image-$w.txt" 2>&1; rc=$?
        [ $w = cur ] && while read -r st c detail; do res "${c/E./E.$name.}" "$st" "$detail"; done < <(grep -E '^(PASS|FAIL) ' "$OUT/E-$name-image-cur.txt")
        [ $w != cur ] || ended E.$name.image-end "$OUT/E-$name-image-cur.txt" $rc
      else res E.$name.start-$w FAIL "server did not come up"; fi
      srv_stop "$name-E-$w"; gpu_clean "after $name E $w" || break 2
    done
    IMG=$SRV_IMG_SAVE
    if python3 -I -c 'import json, sys; a, b = (json.load(open(x))["one"] for x in sys.argv[1:]); sys.exit(a != b)' "$OUT/E-$name-image-cur.json" "$pj" 2>/dev/null; then res E.$name.image.same-as-prev PASS "the reply equals the previous release's"
    else res E.$name.image.same-as-prev FAIL "differs from the previous release ($pj)"; fi
  elif [ "$mp" != - ] && [ -n "$mp" ]; then
    layer E "vision: $name"
    for w in cur prev; do
      IMG=$SRV_IMG_SAVE; [ $w = prev ] && IMG=$PREV
      if ! SRV_VOL="-v $(models_dir):/all:ro" srv_start "$name-E-$w" "$(dirname "$M")" "$(basename "$M")" $env MMPROJ="/all/$mp"; then res E.$name.start-$w FAIL "server did not come up"; srv_stop "$name-E-$w"; continue; fi
      timeout 1800 python3 -I "$T/vision.py" $PORT "$OUT/E-$name-$w.json" "$T/img" > "$OUT/E-$name-$w.txt" 2>&1; rc=$?
      [ $w != cur ] || ENDED[vision]=$rc
      timeout 900 python3 -I "$T/chatdemo.py" $PORT "$OUT" "E-$name-chat-$w" image > "$OUT/E-$name-chat-$w.txt" 2>&1; rc=$?
      [ $w != cur ] || ENDED[vchat]=$rc
      [ $w = cur ] && [[ $name == qwen* ]] && { timeout 1800 python3 -I "$T/video.py" $PORT "$OUT/E-$name-video.json" "$T/img" > "$OUT/E-$name-video.txt" 2>&1; ENDED[video]=$?; }
      srv_stop "$name-E-$w"; gpu_clean "after $name E $w" || break 2
    done
    IMG=$SRV_IMG_SAVE
    while read -r st c detail; do res "${c/E./E.$name.}" "$st" "$detail"; done < <(grep -E '^(PASS|FAIL) ' "$OUT/E-$name-cur.txt")
    while read -r st c detail; do res "${c/D.chat./E.$name.chat-}" "$st" "$detail"; done < <(grep -E '^(PASS|FAIL) ' "$OUT/E-$name-chat-cur.txt")
    ended E.$name.vision-end "$OUT/E-$name-cur.txt" "${ENDED[vision]:-1}"
    ended E.$name.chat-end "$OUT/E-$name-chat-cur.txt" "${ENDED[vchat]:-1}"
    if [[ $name == qwen* ]]; then   # video (new in 2.0: no previous-release comparison; the checks are exact on their own)
      ended E.$name.video-end "$OUT/E-$name-video.txt" "${ENDED[video]:-1}"
      while read -r st c detail; do res "${c/V./E.$name.video.}" "$st" "$detail"; done < <(grep -E '^(PASS|FAIL) ' "$OUT/E-$name-video.txt" 2>/dev/null)
    fi
    read -r st c detail < <(cmpjson E.$name.same-as-prev "$OUT/E-$name-cur.json" "$OUT/E-$name-prev.json"); res "$c" "$st" "$detail"
  fi

  if ! part G || skips $name numerics; then :; else
  layer G "numerics: $name"
  P="The history of the Roman Empire, from the founding of the city to the fall of Constantinople, is long"
  rt=$(recorded "G-$name-text-cur.txt"); ws="cur prev"; [ -n "$rt" ] && { ws=cur; cp "$rt" "$OUT/G-$name-text-prev.txt"; }
  for w in $ws; do gen $w "$M" -p "$P" --temp 0 -n 128 --mtp 0 > "$OUT/G-$name-text-$w.txt" 2> "$OUT/G-$name-text-$w.err"; done
  if [ ! -s "$OUT/G-$name-text-cur.txt" ]; then res G.$name.greedy FAIL "no text (G-$name-text-cur.err)"
  elif cmp -s "$OUT/G-$name-text-cur.txt" "$OUT/G-$name-text-prev.txt"; then res G.$name.greedy PASS "128 greedy tokens equal to the previous release"
  else res G.$name.greedy FAIL "greedy text differs from the previous release (G-$name-text-*.txt)"; fi
  if [[ $name == qwen* ]]; then   # under 26 tokens a prompt is read by the draft-check path, in passes of up to 8 tokens
    k=0; bad=
    for q in "The capital of France is" "Water boils at a lower temperature on a mountain because the air" "def fibonacci(n):"; do k=$((k + 1))
      for w in cur prev; do gen $w "$M" -p "$q" --temp 0 -n 48 --mtp 0 > "$OUT/G-$name-short$k-$w.txt" 2> "$OUT/G-$name-short$k-$w.err"; done
      [ -s "$OUT/G-$name-short$k-cur.txt" ] && cmp -s "$OUT/G-$name-short$k-cur.txt" "$OUT/G-$name-short$k-prev.txt" || bad="$bad $k"
    done
    [ -z "$bad" ] && res G.$name.short-prompts PASS "3 prompts under 26 tokens: 48 greedy tokens equal to the previous release" \
                  || res G.$name.short-prompts FAIL "text of short prompt$bad differs from the previous release (G-$name-short*.txt)"
  fi
  if [ $name = qwen4 ]; then
    layer G "a prompt read between two parts of another: $name"
    if srv_start "$name-G-nest" "$(dirname "$M")" "$(basename "$M")" $env G9_OVERLAP=0 SLOTS=4 CTX=16384; then
      read -r st detail < <(timeout 200 python3 -I "$T/nested_read.py" $PORT "$T/longprompt.txt" 2>&1 | tail -1); [ "$st" = PASS ] || st=FAIL; res G.$name.nested-read $st "$detail"
    else res G.$name.nested-read FAIL "server did not come up"; fi
    srv_stop "$name-G-nest"; gpu_clean "after $name G nest"
  fi
  if [ $name = inkling ]; then res G.$name.check-n PASS "n/a: Inkling decodes one token a step (g9-gen: plain decode and --check-pf only)"; else
  gen cur "$M" -p "$P" --check-n > "$OUT/G-$name-checkn.txt" 2>&1
  r=$(grep -oE 'check-n:.*' "$OUT/G-$name-checkn.txt" | head -1)
  [[ "$r" == *PASS* ]] && res G.$name.check-n PASS "$r" || res G.$name.check-n FAIL "${r:-no result} (G-$name-checkn.txt)"
  fi
  if [[ $name == qwen* ]]; then   # MTP 3 (Qwen3.8: adaptive depth) must give the plain greedy text
    gen cur "$M" -p "$P" --temp 0 -n 128 --mtp 3 > "$OUT/G-$name-mtp3.txt" 2> "$OUT/G-$name-mtp3.err"
    if [ ! -s "$OUT/G-$name-mtp3.txt" ]; then res G.$name.mtp3-greedy FAIL "no text (G-$name-mtp3.err)"
    elif cmp -s "$OUT/G-$name-mtp3.txt" "$OUT/G-$name-text-cur.txt"; then res G.$name.mtp3-greedy PASS "128 tokens at --mtp 3 equal to --mtp 0"
    else res G.$name.mtp3-greedy FAIL "--mtp 3 text differs from --mtp 0 (G-$name-mtp3.txt, G-$name-text-cur.txt)"; fi
  fi
  if [ "$kb" != - ] && [ -n "$kb" ] && ! skips $name kld; then
    case "$kb" in /*) ;; *) kb=$KLDD/$kb ;; esac
    if [ ! -f "$kb" ] || [ ! -x build/bin/g9-kld ]; then res G.$name.kld FAIL "no KLD base $kb or no build/bin/g9-kld"
    else
      timeout 3600 bash scripts/run.sh build/bin/g9-kld "$M" "$kb" --chunks 8 > "$OUT/G-$name-kld.txt" 2>&1 < /dev/null
      k=$(grep -oE 'Mean KLD[^0-9]*[0-9.]+' "$OUT/G-$name-kld.txt" | grep -oE '[0-9.]+$' | head -1)
      if [ -z "$k" ]; then res G.$name.kld FAIL "no Mean KLD (G-$name-kld.txt)"
      elif [ $BLESS = 1 ]; then res G.$name.kld PASS "mean KLD $k (bless: put $(python3 -c "print(round($k*1.05+0.0002,6))") in gate.conf)"
      elif [ "$kmax" = - ] || [ -z "$kmax" ]; then res G.$name.kld FAIL "mean KLD $k, but gate.conf has no bound for $name (run with --bless)"
      elif python3 -c "import sys; sys.exit(0 if $k <= $kmax else 1)"; then res G.$name.kld PASS "mean KLD $k (bound $kmax)"
      else res G.$name.kld FAIL "mean KLD $k over the bound $kmax"; fi
    fi
  fi
  fi

  if part IE && [ $name = inkling ]; then   # --edit-checkpoint with slots: edits reuse the prompt, the first prompt again gives the same reply
    layer I "edited prompts with slots: $name"
    for sl in 2 4; do
      if srv_start $name-I-edit$sl "$(dirname "$M")" "$(basename "$M")" $env CTX=16384 SLOTS=$sl G9_EDIT_CHECKPOINT=1; then
        if timeout 900 python3 -I "$T/edited_prefix.py" http://127.0.0.1:$PORT --ink-slots $sl > "$OUT/I-$name-edit$sl.txt" 2>&1; then res I.$name.edit$sl PASS "$(tail -1 "$OUT/I-$name-edit$sl.txt")"
        else res I.$name.edit$sl FAIL "$(tail -1 "$OUT/I-$name-edit$sl.txt" | cut -c1-200)"; fi
      else res I.$name.edit$sl.start FAIL "server did not come up with SLOTS=$sl"; fi
      srv_stop $name-I-edit$sl; gpu_clean "after $name edit$sl" || break 2
    done
  fi
  if part IS && so=$(scope soak $name); then
    read -r sl sc <<< "$so"; layer I "slots soak: $name"
    if srv_start $name-I-soak "$(dirname "$M")" "$(basename "$M")" $env CTX=$sc SLOTS=$sl; then
      timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/I-$name-soak.json" 48 $sl "$T/longprompt.txt" > "$OUT/I-$name-soak.txt" 2>&1
      l=$(grep -E '^soak:' "$OUT/I-$name-soak.txt")
      [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res I.$name.soak PASS "$l" || res I.$name.soak FAIL "${l:-no result} (I-$name-soak.txt)"
    else res I.$name.soak.start FAIL "server did not come up with SLOTS=$sl"; fi
    srv_stop $name-I-soak; gpu_clean "after $name soak" || break
  fi

  if ! part H || skips $name speed; then :; else
  layer H "speed (cool GPU): $name"
  for run in pp:"--pp 512" d0:"-p \"$P\" --temp 0 -n 256 --mtp 0" d1:"-p \"$P\" --temp 0 -n 256 --mtp 1" d3:"-p \"$P\" --temp 0 -n 256 --mtp 3"; do
    t=${run%%:*}; a=${run#*:}
    [ $name = inkling ] && [ $t != d0 ] && continue   # Inkling: plain decode only in g9-gen (no --pp, no MTP)
    [ $t = d3 ] && [ $name != qwen38 ] && continue   # MTP 3 is the Qwen3.8 default (adaptive depth)
    pv=$(paper $name $t); hws="cur prev cur prev"; [ -n "$pv" ] && { hws="cur cur"; echo "(paper) decode 0 tokens 0 s ($pv tok/s)" > "$OUT/H-$name-$t-prev.txt"; }
    for w in $hws; do cool; eval gen $w "\"$M\"" $a >> "$OUT/H-$name-$t-$w.txt" 2>&1; done
    sc=$(grep -oE '\(([0-9.]+) tok/s\)' "$OUT/H-$name-$t-cur.txt" | tail -n +1 | grep -oE '[0-9.]+' ); sp=$(grep -oE '\(([0-9.]+) tok/s\)' "$OUT/H-$name-$t-prev.txt" | grep -oE '[0-9.]+')
    [ $t = pp ] || { sc=$(grep -oE 'decode [0-9]+ tokens [0-9.]+ s \([0-9.]+ tok/s\)' "$OUT/H-$name-$t-cur.txt" | grep -oE '[0-9.]+ tok/s' | grep -oE '[0-9.]+');
                     sp=$(grep -oE 'decode [0-9]+ tokens [0-9.]+ s \([0-9.]+ tok/s\)' "$OUT/H-$name-$t-prev.txt" | grep -oE '[0-9.]+ tok/s' | grep -oE '[0-9.]+'); }
    read -r st d < <(python3 -I - "$sc" "$sp" <<'PY'
import sys
c = [float(x) for x in sys.argv[1].split()]; p = [float(x) for x in sys.argv[2].split()]
if not c or not p: print("FAIL no numbers (cur %s, prev %s)" % (c, p)); sys.exit()
mc, mp = max(c), max(p); r = mc / mp - 1
st = "FAIL" if r < -0.05 else "PASS"
print(("%s %.1f tok/s vs %.1f the previous release" + (" (paper)" if len(p) == 1 else "") + " (%+.1f %%%s)") % (st, mc, mp, 100 * r, ", over -3 %: look at it" if -0.05 <= r < -0.03 else ""))
PY
)
    [ -n "$st" ] || { st=FAIL; d="no verdict (the comparison printed nothing; H-$name-$t-*.txt)"; }
    res H.$name.$t "$st" "$d"
  done
  fi
  gpu_clean "after $name G/H" || break
done < <(models_conf)
IMG=$SRV_IMG_SAVE

ipart() { part IL || part I4 || part I8 || part IA || part ID || part IK; }
ipart && layer I "long context and load (Qwen4)"
if ! ipart; then :
elif [ -n "$ONLY" ] && [[ ",$ONLY," != *",qwen4,"* ]]; then res I.skipped PASS "qwen4 not in --models $ONLY (layer I runs in the qwen4 job)"; else
read -r _ dir file env < <(models_conf | awk '$1 == "qwen4"')
M=$(models_dir)/$dir/$file
if [ ! -f "$M" ]; then res I.model FAIL "no qwen4 model in models.conf"
else
  if part IL; then
  if srv_start qwen4-I-long "$(dirname "$M")" "$(basename "$M")" $env CTX=262144 G9_KV_HOST=1; then
    if [ -x "$NODE" ]; then
      timeout 3600 "$NODE" "$T/longka.mjs" $PORT "$T/longprompt.txt" 37 > "$OUT/I-long.txt" 2>&1
      read -r st c d < <(grep -E '^(PASS|FAIL) ' "$OUT/I-long.txt"); res "${c:-I.long-keepalive}" "${st:-FAIL}" "${d:-no result (I-long.txt)}"
    else res I.long-keepalive FAIL "no node"; fi
  else res I.long.start FAIL "server did not come up with CTX=262144 G9_KV_HOST=1"; fi
  srv_stop qwen4-I-long; gpu_clean "after I long" || finish
  fi
  if part I4; then
  if srv_start qwen4-I-soak "$(dirname "$M")" "$(basename "$M")" $env CTX=16384 SLOTS=4; then
    timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/I-soak.json" 48 4 "$T/longprompt.txt" > "$OUT/I-soak.txt" 2>&1
    l=$(grep -E '^soak:' "$OUT/I-soak.txt")
    [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res I.soak PASS "$l" || res I.soak FAIL "${l:-no result} (I-soak.txt)"
  else res I.soak.start FAIL "server did not come up with SLOTS=4"; fi
  srv_stop qwen4-I-soak; gpu_clean "after I soak" || finish
  fi
  if part I8; then
  if srv_start qwen4-I-soak8 "$(dirname "$M")" "$(basename "$M")" $env CTX=16384 SLOTS=8; then
    timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/I-soak8.json" 64 8 "$T/longprompt.txt" > "$OUT/I-soak8.txt" 2>&1
    l=$(grep -E '^soak:' "$OUT/I-soak8.txt")
    [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res I.soak8 PASS "$l" || res I.soak8 FAIL "${l:-no result} (I-soak8.txt)"
  else res I.soak8.start FAIL "server did not come up with SLOTS=8"; fi
  srv_stop qwen4-I-soak8; gpu_clean "after I soak8" || finish
  fi
  # a main chat and 3 subagents on one card (bench/agent_slots.py): every reply equal to its solo one, no pause over 1.5 s
  if part IA; then
  if srv_start qwen4-I-agents "$(dirname "$M")" "$(basename "$M")" $env CTX=32768 SLOTS=4; then
    rm -f "$OUT/I-agents.json"
    timeout 1800 python3 -I bench/agent_slots.py http://127.0.0.1:$PORT --doc third_party/llama.cpp/src --main 8000 --sub 6000 --subs 3 --turns 6 --main-max 8000 --json "$OUT/I-agents.json" > "$OUT/I-agents.txt" 2>&1
    l=$(grep -E '^shared:' "$OUT/I-agents.txt")
    if ! grep -q '^AGENT PASS' "$OUT/I-agents.txt"; then res I.agents FAIL "a reply differs from its solo one, or no result (I-agents.txt) $l"
    elif python3 -c "import json, sys; sys.exit(json.loads(open('$OUT/I-agents.json').readlines()[-1])['main_longest_pause_s'] > 1.5)"; then res I.agents PASS "$l"
    else res I.agents FAIL "a pause over 1.5 s: $l"; fi
  else res I.agents.start FAIL "server did not come up with SLOTS=4"; fi
  srv_stop qwen4-I-agents; gpu_clean "after I agents" || finish
  fi
  # the same beside one agent with host KV in the pinned pool (a long-context desk setup): 2 slots, about 10 minutes
  if ! part ID || skips qwen4 desk; then :; else
  if srv_start qwen4-I-desk "$(dirname "$M")" "$(basename "$M")" $env CTX=262144 SLOTS=2 G9_KV_HOST=1; then
    rm -f "$OUT/I-desk.json"
    timeout 2400 python3 -I bench/agent_slots.py http://127.0.0.1:$PORT --doc third_party/llama.cpp/src --main 20000 --sub 8000 --subs 1 --turns 40 --main-max 30000 --json "$OUT/I-desk.json" > "$OUT/I-desk.txt" 2>&1
    l=$(grep -E '^shared:' "$OUT/I-desk.txt")
    if ! grep -q '^AGENT PASS' "$OUT/I-desk.txt"; then res I.desk FAIL "a reply differs from its solo one, or no result (I-desk.txt) $l"
    elif docker logs "$TPRE-qwen4-I-desk" 2>&1 | grep -q "movable memory"; then res I.desk FAIL "the host KV did not fit the pinned pool: not the setup this check is for"
    elif python3 -c "import json, sys; sys.exit(json.loads(open('$OUT/I-desk.json').readlines()[-1])['main_longest_pause_s'] > 1.5)"; then res I.desk PASS "$l"
    else res I.desk FAIL "a pause over 1.5 s: $l"; fi
  else res I.desk.start FAIL "server did not come up with host KV and SLOTS=2"; fi
  srv_stop qwen4-I-desk; gpu_clean "after I desk" || finish
  fi
  if ! declare -F part >/dev/null || part IK; then
  # chat resume on slots that have read an image (resume_image.py): chats kept in host RAM come back with the replies of
  # their first read, and are not read again
  mp=$(gate qwen4 2)
  if [ -z "$mp" ] || [ "$mp" = - ]; then res I.resimg.start FAIL "no projector for qwen4 in gate.conf"
  elif SRV_VOL="-v $(models_dir):/all:ro" srv_start qwen4-I-resimg "$(dirname "$M")" "$(basename "$M")" $env CTX=16384 SLOTS=2 G9_CHAT_RESUME_MB=8192 MMPROJ="/all/$mp"; then
    if timeout -k 15 2400 python3 -I "$T/resume_image.py" "$PORT" "$T/img" --seed 234567 > "$OUT/I-resimg.txt" 2>&1; then
      if python3 -I "$T/resume_image_verdict.py" "$OUT/I-resimg.txt"; then
        while read -r st c detail; do res "$c" "$st" "$detail"; done < "$OUT/I-resimg.txt"
      else res I.resimg FAIL "incomplete or invalid output (I-resimg.txt)"; fi
    else res I.resimg FAIL "runner exit $? (I-resimg.txt)"; fi
  else res I.resimg.start FAIL "server did not come up with SLOTS=2, chat resume and a projector"; fi
  srv_stop qwen4-I-resimg; gpu_clean "after I resimg" || finish
  fi
  # prompt checkpoints spilling to host RAM in a container with a memory limit: a failed host allocation drops
  # checkpoints and the server keeps going (PR 16)
  if part IK; then
  if SRV_DOCKER="--memory=8g" srv_start qwen4-I-ckpt "$(dirname "$M")" "$(basename "$M")" $env; then
    checks I.ckpt.end "$OUT/I-ckpt.txt" "" timeout 2400 python3 -I "$T/ckpt_spill.py" $PORT
    s=$(docker inspect -f '{{.State.Running}} oom={{.State.OOMKilled}} exit={{.State.ExitCode}}' $TPRE-qwen4-I-ckpt 2>&1)
    [[ "$s" == "true oom=false"* ]] && res I.ckpt.alive PASS "server still up under --memory=8g" || res I.ckpt.alive FAIL "server state after: $s"
  else res I.ckpt.start FAIL "server did not come up under --memory=8g"; fi
  srv_stop qwen4-I-ckpt; gpu_clean "after I ckpt" || finish
  fi
fi

fi
# S: tests/split.sh. G9_GATE_NO_S=1 leaves it to its own two-GPU job (release.sh with G9_GATE_ONLY_S=1).
if [ -n "${G9_GATE_NO_S:-}" ]; then echo "-- S. layer split: runs in its own two-GPU job (G9_GATE_ONLY_S)" | tee -a "$OUT/SUMMARY.txt"
elif part S; then . "$T/split.sh"; fi
