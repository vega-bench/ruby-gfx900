#!/bin/bash
# tests/release.sh IMAGE [--prev IMAGE] [--quick] [--out DIR] [--bless] [--models a,b]: the release gate for an image.
# Run it through gpuq on one GPU (the docker shim gives every container that GPU):
#   gpuq add -n gate --gpu 1 -- tests/release.sh ghcr.io/g0ldd1/ruby-gfx906:1.1.9-rc --prev ghcr.io/g0ldd1/ruby-gfx906:1.1.8
# Writes OUT/SUMMARY.txt (one PASS / FAIL / WAIVED line a check) and OUT/results.jsonl; exits 1 on any FAIL.
# Rules (tests/README.md): exact checks, a check that cannot run is a FAIL, a clean GPU before and after every server,
# known failures only through tests/waivers.txt. Two GPUs at once: tests/README.md (G9_GATE_LABEL, G9_GATE_NO_S,
# G9_GATE_ONLY_S, G9_GATE_COMMON). --quick: layers A, B, C, F (about 25 min). --bless: write the golden
# replies from this image (review the diff before committing them).
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd); T=$ROOT/tests
IMG=""; PREV=""; QUICK=0; BLESS=0; OUT=""; ONLY=""
while [ $# -gt 0 ]; do case "$1" in
  --prev) PREV=$2; shift 2 ;; --quick) QUICK=1; shift ;; --bless) BLESS=1; shift ;; --out) OUT=$2; shift 2 ;;
  --models) ONLY=$2; shift 2 ;; -*) echo "release.sh: unknown option $1" >&2; exit 2 ;; *) IMG=$1; shift ;; esac; done
[ -n "$IMG" ] || { sed -n 2,9p "$0"; exit 2; }
OUT=${OUT:-$T/out/$(echo "$IMG" | sed 's#.*/##; s#:#-#')-$(date +%m%d-%H%M)}
mkdir -p "$OUT"
. "$T/lib.sh"
echo "== $(date '+%F %T') release gate: $IMG$([ -n "$PREV" ] && echo " (previous: $PREV)") -> $OUT" | tee "$OUT/SUMMARY.txt"
echo "   source $(git log --oneline -1 | cut -c1-60)$(git diff --quiet || echo ' + working tree'), GPU ${ROCR_VISIBLE_DEVICES:-all}" | tee -a "$OUT/SUMMARY.txt"
docker image inspect "$IMG" > /dev/null 2>&1 || { res image.present FAIL "no image $IMG"; finish; }
part_gpu() { [[ ! ",${G9_GATE_PART:-all}," =~ ^,((A|B|EP),)+$ ]]; }   # A, B and EP need no GPU: no card to check
! part_gpu || gpu_clean start || finish
# G9_GATE_ONLY_S=1: only layer S (the two-GPU part, when the rest runs as one job a GPU)
[ -n "${G9_GATE_ONLY_S:-}" ] && { . "$T/split.sh"; finish; }
# G9_GATE_COMMON=0: skip the model-independent layers A, B, EP, M and R (they run in the other GPU's job)
COMMON=${G9_GATE_COMMON:-1}
if [ "$COMMON" = 1 ]; then

# ---- A. CPU unit tests (the source tree's test programs, built here)
if part A; then layer A "unit tests"
if [ -n "${G9_SKIP_BUILD:-}" ] || bash scripts/build.sh $UNIT > "$OUT/A-build.log" 2>&1; then
  Q4M=$(models_dir)/$(models_conf | awk '$1 == "qwen4" { print $2 "/" $3 }')
  python3 -I "$T/gguf_template.py" "$Q4M" "$OUT/qwen4.jinja" || res A.template FAIL "cannot read the Qwen4 chat template from $Q4M"
  for u in $UNIT; do
    if [ ! -x build/bin/$u ]; then res A.$u FAIL "not built"; continue; fi
    case $u in   # the programs that need a model file or its chat template
      g9-grammar-test|g9-q4bool-test|g9-loader-test) args="$Q4M" ;; g9-q4tools-test) args="$OUT/qwen4.jinja $Q4M" ;; g9-q4fuzz) args="$OUT/qwen4.jinja" ;; *) args="" ;; esac
    G9_CPU_TEST=1 timeout 600 bash scripts/run.sh build/bin/$u $args > "$OUT/A-$u.log" 2>&1 < /dev/null
    rc=$?; [ $rc = 0 ] && res A.$u PASS "$(tail -1 "$OUT/A-$u.log" | cut -c1-100)" || res A.$u FAIL "exit $rc (A-$u.log)"
  done
else res A.build FAIL "build failed (A-build.log)"; fi
# Host-only fixtures run against this exact tree, without inference devices or outside services.
for suite in kit_test plan224_test update224_test console224_test console_profiles224_test gate_test audit224_test install224_test playground224_test ops224_router_test api81_management_test api81_smoke_test profile224_test q4s_pack_test; do
  if timeout 120 python3 -IB "$T/$suite.py" > "$OUT/A-$suite.txt" 2>&1; then
    res "A.$suite" PASS "$(grep '^Ran ' "$OUT/A-$suite.txt" | tail -1)"
  else
    res "A.$suite" FAIL "see A-$suite.txt"
  fi
done
checks A.harness "$OUT/A-harness.txt" "" timeout 900 python3 -I "$T/harness_unit.py"   # Ruby-Harness against stub servers (no GPU)
# What the engine reads out of a GGUF, on made-up files (CPU): layer kinds and KV counts, refused hybrid configurations, header checks
mkdir -p build
if [ -n "${G9_SKIP_BUILD:-}" ] || bash scripts/build.sh g9-info g9-ggufscan g9-loader-test g9-fit-test > "$OUT/A-build-gguf.log" 2>&1; then
  for suite in kindcontract configneg gguf_scan models_qualify_test; do
    W="$ROOT/build/$suite-$TLAB"; [ $suite = gguf_scan ] && W="$ROOT/build"   # inside the tree, so scripts/run.sh sees the files
    if G9_CPU_TEST=1 G9_CONTRACT_WORK="$W" G9_CFG_WORK="$W" G9_SCAN_WORK="$W" timeout 900 python3 -IB "$T/$suite.py" > "$OUT/A-$suite.txt" 2>&1; then
      res "A.$suite" PASS "$(grep -E '^(== |Ran )' "$OUT/A-$suite.txt" | head -1 | cut -c1-140)"
    else
      res "A.$suite" FAIL "see A-$suite.txt"
    fi
  done
else res A.build-gguf FAIL "build failed (A-build-gguf.log)"; fi

fi
# ---- B. image contents
if part B; then layer B "image contents"
checks B.image-py "$OUT/B-image.txt" "" python3 -I "$T/image.py" "$IMG" "$ROOT" "$OUT"
fi
# ---- EP. the plug-in point for engines, on the CPU with a made-up engine
if part EP; then layer EP "engine plug-in point (CPU)"
Q4M=$(models_dir)/$(models_conf | awk '$1 == "qwen4" { print $2 "/" $3 }')
checks EP.plug "$OUT/EP-lines.txt" "" env PLUG_MODEL="$Q4M" bash "$T/plug_cpu.sh" "$OUT"
fi

fi
# ---- C + F. server contract and load log, per model
if part C; then layer C "server contract (golden replies, endpoints, streaming, keep-alive, disconnect; Ollama, Anthropic, structured output) + F load log"
while read -r name dir file env; do
  case "$name" in ""|\#*) continue ;; esac
  [ -z "$ONLY" ] || [[ ",$ONLY," == *",$name,"* ]] || continue
  M=$(models_dir)/$dir/$file
  if [ ! -f "$M" ]; then res C.$name.model FAIL "model file missing: $M"; continue; fi
  if ! srv_start "$name" "$(dirname "$M")" "$(basename "$M")" $env; then res C.$name.start FAIL "server did not come up ($name-server.log)"; srv_stop "$name"; continue; fi
  res C.$name.start PASS "ready in ${SRV_S}s"
  checks C.$name.contract-end "$OUT/C-$name-contract.txt" "" timeout 3600 python3 -I "$T/contract.py" $PORT "$name" "$T/golden/$name.json" "$OUT" $([ $BLESS = 1 ] && echo --bless)
  checks C.$name.rag-off-end "$OUT/C-$name-rag-off.txt" "C.$name." timeout 600 python3 -I "$T/rag_check.py" off http://127.0.0.1:$PORT
  checks C.$name.api-end "$OUT/C-$name-api.txt" "" timeout 1800 python3 -I "$T/api.py" $PORT "$name"
  checks C.$name.sampler-end "$OUT/C-$name-sampler.txt" "" timeout 1800 python3 -I "$T/sampler.py" $PORT "$name"
  srv_stop "$name"
  checks C.$name.loadlog-end "$OUT/C-$name-loadlog.txt" "" python3 -I "$T/loadlog.py" "$OUT/$name-server.log" "$M" "$ROOT/tune" "$name"
  gpu_clean "after $name" || break
done < <(models_conf)
fi

if [ "$COMMON" = 1 ]; then
# ---- M. model management: ruby pull plans and downloads (from a fake hub), ruby serve (fake backends; full: real ones)
if part M; then layer M "model management (ruby pull / list / serve)"
checks M.end "$OUT/M.txt" "" timeout 3600 python3 "$T/models_test.py" --image "$IMG" --out "$OUT" $([ $QUICK = 1 ] && echo --no-gpu)
gpu_clean "after M" || finish
fi
# ---- R. embeddings and reranking: an EMBED + RERANK server (no chat model) against llama.cpp's vectors and scores
# (tests/golden/rag-*.json, blessed from llama-server on the same GGUFs: tests/rag_check.py bless)
if part R; then layer R "embeddings and reranking (--embed / --rerank) vs llama.cpp"
RAGD=$(models_dir)/${G9_RAG_DIR:-rag/models}
RAGE=${G9_RAG_EMBED:-Qwen3-Embedding-0.6B-Q8_0.gguf}; RAGR=${G9_RAG_RERANK:-qwen3-reranker-0.6b-q8_0.gguf}
if [ ! -f "$RAGD/$RAGE" ] || [ ! -f "$RAGD/$RAGR" ]; then res R.models FAIL "missing $RAGD/$RAGE or $RAGR"
elif ! srv_start rag "$RAGD" "" EMBED=$RAGE RERANK=$RAGR; then res R.start FAIL "server did not come up (rag-server.log)"; srv_stop rag
else
  res R.start PASS "ready in ${SRV_S}s"
  for k in embed rerank; do
    checks R.$k-end "$OUT/R-$k.txt" "R." timeout 900 python3 -I "$T/rag_check.py" check $k http://127.0.0.1:$PORT "$T/golden/rag-$k.json"
  done
  srv_stop rag
  gpu_clean "after rag"
fi
fi

# ---- SO. the models with one chat
if part SO; then layer SO "one-chat models (server checks, tool calls, KLD)"
. "$T/solo.sh"
fi
fi
[ $QUICK = 1 ] && finish
late() { local p; for p in D T E G H IE IS IL I4 I8 IA ID IK S; do part $p && return; done; return 1; }
late || finish
. "$T/full.sh"   # layers D-I
finish
