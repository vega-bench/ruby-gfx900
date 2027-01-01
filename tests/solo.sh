# tests/solo.sh, sourced by release.sh. Layer SO: the models with one chat (tests/solo.conf: NemoChonk, Nemotron Cascade-3).
# Their server checks (solo_server.py), tool calls at temperature 0 (tools.py --quick) and a short KLD against llama.cpp.
# They have one slot and no images, so the other layers' slot, golden-reply and vision checks do not apply to them.
[ -x build/bin/g9-kld ] || bash scripts/build.sh g9-kld > "$OUT/SO-build.log" 2>&1 || res SO.build FAIL "g9-kld did not build (SO-build.log)"
while read -r name dir file kb kmax tmax lmax drafts env; do
  case "$name" in ""|\#*) continue ;; esac
  case "$dir" in /*) ;; *) dir=$(models_dir)/$dir ;; esac
  case "$kb" in /*) ;; *) kb=$(models_dir)/$kb ;; esac
  M=$dir/$file
  if [ ! -f "$M" ]; then res SO.$name.model FAIL "model file missing: $M"; continue; fi
  if ! srv_start "$name" "$dir" "$file" $env; then res SO.$name.start FAIL "server did not come up ($name-server.log)"; srv_stop "$name"; continue; fi
  res SO.$name.start PASS "ready in ${SRV_S}s"
  checks SO.$name.server-end "$OUT/SO-$name-server.txt" "SO.$name." timeout 900 python3 -I "$T/solo_server.py" $PORT --ctx ${G9_TEST_CTX:-32768} $([ "$drafts" = yes ] && echo --expect-drafts)
  timeout 1500 python3 -I "$T/tools.py" $PORT "$OUT/SO-$name-tools.json" --quick --max-tokens 8000 > "$OUT/SO-$name-tools.txt" 2>&1 < /dev/null
  # thinking on: the single requests and the tasks of several turns, each "failed total"
  for part in "tools $tmax" "tasks $lmax"; do
    set -- $part
    n=$(python3 - "$OUT/SO-$name-tools.json" "$1" 2> /dev/null << 'PY'
import json, sys
r = [bool(x["probs"]) for x in json.load(open(sys.argv[1])) if x["think"] and (x["kind"] == "loop") == (sys.argv[2] == "tasks")]
if r: print(sum(r), len(r))
PY
)
    if [ -z "$n" ]; then res SO.$name.$1 FAIL "no result (SO-$name-tools.txt)"
    elif [ "${n% *}" -le "$2" ]; then res SO.$name.$1 PASS "${n% *} of ${n#* } failed with thinking on (bound $2)"
    else res SO.$name.$1 FAIL "${n% *} of ${n#* } failed with thinking on (bound $2)"; fi
  done
  srv_stop "$name"
  gpu_clean "after $name" || break
  # the kernels of long chats on their own: the short KLD below never gets that far
  if [ "$name" = nemochonk ]; then
    [ -x build/bin/g9-nemochonk-test ] || bash scripts/build.sh g9-nemochonk-test > "$OUT/SO-build-kernels.log" 2>&1
    if timeout 300 bash scripts/run.sh build/bin/g9-nemochonk-test --gpu-math > "$OUT/SO-$name-kernels.txt" 2>&1 < /dev/null; then res SO.$name.kernels PASS "$(grep -c PASS "$OUT/SO-$name-kernels.txt") checks"
    else res SO.$name.kernels FAIL "$(tail -1 "$OUT/SO-$name-kernels.txt" | cut -c1-200)"; fi
  fi
  if [ ! -f "$kb" ]; then res SO.$name.kld FAIL "no KLD base $kb"; continue; fi
  G9_ENV="${G9_ENV:-} -v $dir:$dir:ro -v $(dirname "$kb"):$(dirname "$kb"):ro" timeout 1200 bash scripts/run.sh build/bin/g9-kld "$M" "$kb" --prefill --chunks 8 > "$OUT/SO-$name-kld.txt" 2>&1 < /dev/null
  k=$(grep -oE 'Mean KLD[^0-9]*[0-9.]+' "$OUT/SO-$name-kld.txt" | grep -oE '[0-9.]+$' | head -1)
  if [ -z "$k" ]; then res SO.$name.kld FAIL "no Mean KLD (SO-$name-kld.txt)"
  elif python3 -c "import sys; sys.exit(0 if $k <= $kmax else 1)"; then res SO.$name.kld PASS "mean KLD $k (bound $kmax)"
  else res SO.$name.kld FAIL "mean KLD $k over the bound $kmax"; fi
  gpu_clean "after $name kld" || break
done < "$T/solo.conf"
