#!/bin/bash
# tests/plug_cpu.sh OUT: the plug-in point's tests on the CPU, one PASS / FAIL line each for tests/release.sh (layer EP).
# It builds the CPU test server and runs tests/testbed/plug.py with a made-up engine. No GPU and no ROCm; the model file is
# read for its tokenizer and chat template only. The same test server then runs tests/serving224_test.py: full, stuck, stopping,
# clients that leave, refusals; templates.py; and suite.py, the HTTP checks of every API.
set -u
OUT=$1; T=$(cd "$(dirname "$0")" && pwd)
M=${PLUG_MODEL:?set PLUG_MODEL to the Qwen4 GGUF}
if [ ! -f "$M" ]; then echo "FAIL EP.model no file $M"; exit 1; fi
if ! bash "$T/testbed/build.sh" > "$OUT/EP-build.log" 2>&1; then echo "FAIL EP.build the CPU test server did not build (EP-build.log)"; exit 1; fi
G=$(python3 -B "$T/serving224_test.py" --list)
for g in $G; do TESTBED_MODEL="$M" timeout 120 python3 -B "$T/serving224_test.py" "$g" > "$OUT/EP-serving-$g.txt" 2>&1 < /dev/null & done; wait
for g in $G; do
  if grep -q '^serving224: all passed$' "$OUT/EP-serving-$g.txt"; then echo "PASS EP.serving-$g $(grep -c ^PASS "$OUT/EP-serving-$g.txt") checks"
  else echo "FAIL EP.serving-$g $(grep -m1 ^FAIL "$OUT/EP-serving-$g.txt" | cut -c1-120) (EP-serving-$g.txt)"; fi
done
for t in templates suite; do   # chat template settings; every API's replies, streams and errors
  TESTBED_MODEL="$M" timeout 300 python3 -B "$T/testbed/$t.py" > "$OUT/EP-$t.txt" 2>&1 < /dev/null; rc=$?
  n=$(grep -c ^PASS "$OUT/EP-$t.txt")
  if [ $rc = 0 ] && [ "$n" -gt 10 ] && tail -1 "$OUT/EP-$t.txt" | grep -q '^OK'; then echo "PASS EP.$t $n checks"
  else echo "FAIL EP.$t exit $rc, $(grep -m1 ^FAIL "$OUT/EP-$t.txt" | cut -c1-120) (EP-$t.txt)"; fi
done
timeout 900 python3 -B "$T/testbed/plug.py" --model "$M" > "$OUT/EP-plug.txt" 2>&1; rc=$?
sed -nE 's/^(PASS|FAIL)  ([a-z0-9-]+) \(([0-9.]+ s)\).*/\1 EP.\2 \3 (EP-plug.txt)/p' "$OUT/EP-plug.txt"
n=$(grep -cE '^(PASS|FAIL)  ' "$OUT/EP-plug.txt"); want=$(grep -c '^@check$' "$T/testbed/plug.py")
# the other model families, each with its own way to write a reply: the whole suite again (PLUG_FAMILIES: NAME=FILE ...; no file: a SKIP line)
S=/mnt/models/nemotron
F=${PLUG_FAMILIES:-qwen35-4b=/mnt/models/dust9b/qwen35-4b/Qwen3.5-4B-IQ4_XS.gguf qwen38=$HOME/LLMs/qwen27b/models/ud/Qwen3.8-27B-UD-IQ3_XXS.gguf
   glimmer=/mnt/models/glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf nemochonk=$S/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf cascade3=$S/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf
   inkling=$HOME/LLMs/inkling/models/Inkling-2-Mini-UD-Q4_K_XL.gguf flint=/mnt/models/flint/models/flint-UD-Q4_K_XL.gguf}
# Gemma 4: a made-up file with its sizes, control tokens and reply format
python3 -B "$T/testbed/gemma4_file.py" "$OUT/EP-gemma4.gguf" && F="$F gemma4=$OUT/EP-gemma4.gguf" || echo "FAIL EP.plug-gemma4 no test file"
family() {
  local f=${1%%=*} m=${1#*=} rc
  if [ ! -f "$m" ]; then echo "SKIP EP.plug-$f no file $m"; return; fi
  timeout 900 python3 -B "$T/testbed/plug.py" --model "$m" > "$OUT/EP-plug-$f.txt" 2>&1; rc=$?
  if [ $rc = 0 ] && grep -q '^OK: 2[0-9] passed' "$OUT/EP-plug-$f.txt"; then echo "PASS EP.plug-$f $(tail -1 "$OUT/EP-plug-$f.txt")"
  else echo "FAIL EP.plug-$f exit $rc, $(grep -m1 ^FAIL "$OUT/EP-plug-$f.txt" | cut -c1-120) (EP-plug-$f.txt)"; fi
}
k=0; for x in $F; do family "$x" & k=$((k + 1)); [ $((k % 3)) != 0 ] || wait; done; wait   # three at a time
if [ "$n" = "$want" ] && [ $rc -le 1 ]; then echo "PASS EP.complete $n of $want checks ran"; else echo "FAIL EP.complete $n of $want checks ran, exit $rc (EP-plug.txt)"; fi
