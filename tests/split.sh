# tests/split.sh: layer S of tests/release.sh (sourced by full.sh, or alone with G9_GATE_ONLY_S=1). Needs two GPUs.
layer S "layer split: two cards capped at 16 GB each, golden replies as in C (Qwen3.8, Qwen4)"
if [ "$(echo "${ROCR_VISIBLE_DEVICES:-}" | tr , "\n" | grep -c .)" -lt 2 ]; then
  res S.gpus FAIL "the split layer needs two GPUs: run the gate with gpuq --gpus 0,1"
else
  for name in qwen38 qwen4; do
    [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
    read -r _ dir file env < <(models_conf | awk -v n=$name "\$1 == n")
    M=$(models_dir)/$dir/$file; [ -f "$M" ] || { res S.$name.model FAIL "model file missing: $M"; continue; }
    if ! srv_start "$name-S" "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=1,0 G9_VRAM_LIMIT_GB=16; then
      res S.$name.start FAIL "split server did not come up ($name-S-server.log)"; srv_stop "$name-S"; continue; fi
    python3 -I "$T/contract.py" $PORT "$name" "$T/golden/$name.json" "$OUT" | while read -r st c detail; do res "${c/C./S.}" "$st" "$detail"; done
    srv_stop "$name-S"
    l=$(grep -E "layer split: layers" "$OUT/$name-S-server.log" | head -1)
    [ -n "$l" ] && res S.$name.on PASS "$l" || res S.$name.on FAIL "the server did not split ($name-S-server.log)"
    gpu_clean "after $name S" || break
  done
  # the pipelined split decode (two slot groups in flight, on by default with the split): concurrent = solo replies
  read -r _ dir file env < <(models_conf | awk '$1 == "qwen4"')
  M=$(models_dir)/$dir/$file
  if [ -z "$ONLY" ] || [[ ",$ONLY," == *",qwen4,"* ]]; then
    if srv_start qwen4-S-pipe "$(dirname "$M")" "$(basename "$M")" $env G9_SPLIT=1,0 G9_VRAM_LIMIT_GB=16 CTX=16384 SLOTS=4; then
      timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/S-pipe-soak.json" 32 4 > "$OUT/S-pipe-soak.txt" 2>&1
      l=$(grep -E '^soak:' "$OUT/S-pipe-soak.txt")
      [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.qwen4.pipe-soak PASS "$l" || res S.qwen4.pipe-soak FAIL "${l:-no result} (S-pipe-soak.txt)"
    else res S.qwen4.pipe.start FAIL "split server with SLOTS=4 did not come up"; fi
    srv_stop qwen4-S-pipe; gpu_clean "after qwen4 S pipe" || true
    # row split (both cards on every token) and --cards (the whole model on each card): the golden replies, and concurrent = solo
    for kind in rsplit:G9_RSPLIT cards:G9_CARDS; do
      k=${kind%%:*}; v=${kind#*:}
      if srv_start "qwen4-S-$k" "$(dirname "$M")" "$(basename "$M")" $env $v=0,1 CTX=16384 SLOTS=4; then
        python3 -I "$T/contract.py" $PORT qwen4 "$T/golden/qwen4.json" "$OUT" | while read -r st c detail; do res "${c/C./S.$k.}" "$st" "$detail"; done
        timeout 3600 python3 -I "$T/soak.py" $PORT "$OUT/S-$k-soak.json" 32 4 > "$OUT/S-$k-soak.txt" 2>&1
        l=$(grep -E ^soak: "$OUT/S-$k-soak.txt")
        [[ "$l" == *" 0 failures, 0 text mismatches"* ]] && res S.qwen4.$k-soak PASS "$l" || res S.qwen4.$k-soak FAIL "${l:-no result} (S-$k-soak.txt)"
      else res S.qwen4.$k.start FAIL "server with $v=0,1 did not come up"; fi
      srv_stop "qwen4-S-$k"; gpu_clean "after qwen4 S $k" || true
    done
    # Issue #57: cancel between committed forward_n batches with the built-in MTP head.
    if srv_start qwen4-S-row-abort "$(dirname "$M")" "$(basename "$M")" $env G9_RSPLIT=0,1 G9_PREFILL_N=1 \
      CTX=16384 SLOTS=4 MTP=2 KV=q8_0 ALIAS=qwen4-35b-a3b; then
      if python3 -I "$T/row_abort.py" "$PORT" --forward-n > "$OUT/S-row-abort.txt" 2>&1; then
        res S.qwen4.row-abort PASS "slot released and kept prefix reused (S-row-abort.txt)"
      else
        res S.qwen4.row-abort FAIL "row-split cancellation or retry failed (S-row-abort.txt)"
      fi
    else res S.qwen4.row-abort.start FAIL "row-split forward_n server did not come up"; fi
    srv_stop qwen4-S-row-abort
    gpu_clean "after qwen4 S row abort" || true
  fi
fi
