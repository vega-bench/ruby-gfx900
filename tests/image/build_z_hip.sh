#!/bin/sh
# Offline only. No HIP runtime call, architecture probe or device enumeration.
set -eu
cd "$(dirname "$0")/../.."
out=${1:?build directory}
torch=${2:?pinned CPU torch package directory}
mkdir -p "$out"
llama=third_party/llama.cpp
cxx=${CXX:-g++}
rocm=${ROCM_PATH:-/opt/rocm}
lib="$torch/lib"
set -- -O2 -std=c++17 -Wall -Wextra -Werror -Isrc/image -isystem "$llama/vendor" -isystem "$llama/src"
if [ -n "${ZLIB_INCLUDE:-}" ]; then set -- "$@" -isystem "$ZLIB_INCLUDE"; fi
"$cxx" "$@" -Wno-unused-function -c "$llama/src/unicode.cpp" -o "$out/unicode.o"
"$cxx" "$@" -c "$llama/src/unicode-data.cpp" -o "$out/unicode-data.o"
"$cxx" "$@" -mavx2 -mfma -ffp-contract=fast -DCPU_CAPABILITY_AVX2 -isystem "$torch/include" \
    -c src/image/z_noise.cpp -o "$out/z_noise.o"
set -- "$@" -DG9_IMAGE_DIRECT_F32 -DG9_Z_BLAS
case "${Z_PRODUCT_PRECISION:-default}" in
    default) ;;
    panel) set -- "$@" -DG9_Z_PANEL_SUM ;;
    *) echo "Z_PRODUCT_PRECISION must be default or panel" >&2; exit 2 ;;
esac
case "${Z_ROTARY_PRECISION:-default}" in
    default) ;;
    separate) set -- "$@" -DG9_Z_SEPARATE_ROTARY ;;
    *) echo "Z_ROTARY_PRECISION must be default or separate" >&2; exit 2 ;;
esac
"$rocm/llvm/bin/clang++" "$@" -fPIC -x hip --offload-arch=gfx900 -c tests/image/z_hip_hybrid.hip -o "$out/z_hip.o"
case "${Z_ENCODER_PRECISION:-improved}" in
    improved) ;;
    pinned)
        "$cxx" "$@" -isystem "$torch/include" -c src/image/z_pinned.cpp -o "$out/z_pinned.o"
        set -- "$@" -DG9_Z_PINNED "$out/z_pinned.o" "$lib/libc10.so"
        ;;
    *) echo "Z_ENCODER_PRECISION must be improved or pinned" >&2; exit 2 ;;
esac
"$cxx" "$@" -DG9_Z_HYBRID -DG9IMAGE_VAE_SGEMM -DG9_Z_ENCODER_BLAS -DG9_Z_ENCODER_RMS \
    -pthread tests/image/z_render.cpp "$out/unicode.o" "$out/unicode-data.o" "$out/z_noise.o" \
    "$out/z_hip.o" "$lib/libtorch_cpu.so" "-Wl,-rpath,$lib" -l:libz.so.1 "-L$rocm/lib" \
    "-Wl,-rpath,$rocm/lib" -lamdhip64 -o "$out/z_hip_runner"
