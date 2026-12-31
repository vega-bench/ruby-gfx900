#!/bin/bash
# tests/card/build.sh [OUT]: compiles observe.so (the kernel counter) in the ROCm image and tries it on a stand-in libamdhip64. No GPU.
set -euo pipefail
cd "$(dirname "$0")"; O=$(readlink -m "${1:-$HOME/LLMs/ruby-card-tests}"); I=${CARD_IMAGE:-rocm-gfx906:latest}; T=$(mktemp -d); trap 'rm -r "$T"' EXIT
q=${BUILDQ:-$HOME/LLMs/gfx906-tooling/buildq/buildq}; run=(); [ -x "$q" ] && run=("$q" -n card-observe -p 5 --)
"${run[@]}" docker run --rm --pull=never --network=none --user "$(id -u):$(id -g)" -v "$PWD:/s:ro" -v "$T:/t" --entrypoint bash "$I" -ec '
  F="-std=c++17 -O2 -Wall -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -Wno-deprecated-declarations"
  g++ $F -shared -fPIC /s/observe.cpp -o /t/observe.so -ldl
  g++ $F -shared -fPIC -DSTUB /s/observe_test.cpp -o /t/libstub.so
  g++ $F /s/observe_test.cpp -o /t/observe_test -L/t -lstub -Wl,-rpath,/t
  CARD_OBSERVE=/t/kernels LD_PRELOAD=/t/observe.so /t/observe_test'
python3 -B - "$T/kernels" <<'PY'
import sys; from pathlib import Path; sys.path.insert(0, "."); import card
k = card.kernels(Path(sys.argv[1]))
assert k == {"void g9::k_a<3>(int*)": (3, [(4, 1, 1), (5, 2, 1)]), "k_plain": (1, [(7, 1, 1)]), "(graph launches)": (2, [])}, k
assert card.check_kernels(k, ["k_a"], ["k_b"]) == [] and card.check_kernels(k, ["k_b", "/k_a<3>/"], ["k_a"]) == ["k_b never ran", "k_a ran and should not have"]
print("observe.so: PASS")
PY
install -m755 "$T/observe.so" "$O/observe.so"; echo "$O/observe.so"
