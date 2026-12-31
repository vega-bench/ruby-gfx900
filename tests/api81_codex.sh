#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export G9_TEST_OPENAI=${G9_TEST_OPENAI:-$HOME/.local/opt/node/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/openai/index.mjs}
node=${G9_TEST_NODE:-$(command -v node || echo "$HOME/.local/opt/node/bin/node")}
ll=third_party/llama.cpp
test -x "$node" && test -f "$G9_TEST_OPENAI" || exit 1
cmd=(g++ -std=c++17 -O0 -ffunction-sections -fdata-sections -Wl,--gc-sections -Itools -I"$ll/common" -I"$ll/include" -I"$ll/ggml/include" -I"$ll/vendor" tests/api81_codex.cpp -o build-api81/codex-test)
if [[ ${1:-} == --dry-run ]];then printf '%q ' "${cmd[@]}"; echo;exit;fi
mkdir -p build-api81
"$HOME/LLMs/gfx906-tooling/buildq/buildq" -n api81-codex-unit -- "${cmd[@]}"
build-api81/codex-test | "$node" tests/api81_codex.mjs
