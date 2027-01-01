#!/bin/sh
# Standalone C++17 build and synthetic CPU tests. No model files or GPU required.
set -eu
out=${1:?specify a build directory}
src=$(CDPATH= cd -- "$(dirname -- "$0")/../../src/image" && pwd)
cmake -S "$src" -B "$out" -DBUILD_TESTING=ON
cmake --build "$out"
ctest --test-dir "$out" --output-on-failure
