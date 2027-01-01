#!/bin/sh
# Offline x86-64 Linux CPU renderer. Keep AVX math local to the RNG.
set -eu
cd "$(dirname "$0")/../.."
out=${1:?build directory required}
torch=${2:?pinned CPU torch package directory required}
case "${Z_ENCODER_PRECISION:-scalar}" in
    scalar|improved|pinned) ;;
    *) echo "Z_ENCODER_PRECISION must be scalar, improved or pinned" >&2; exit 2 ;;
esac
mkdir -p "$out"
llama=third_party/llama.cpp
cxx=${CXX:-c++}
lib="$torch/lib"
set -- -O2 -std=c++17 -Wall -Wextra -Werror -Isrc/image -isystem "$llama/vendor" -isystem "$llama/src"
if [ -n "${ZLIB_INCLUDE:-}" ]; then set -- "$@" -isystem "$ZLIB_INCLUDE"; fi
"$cxx" "$@" -Wno-unused-function -c "$llama/src/unicode.cpp" -o "$out/unicode.o"
"$cxx" "$@" -c "$llama/src/unicode-data.cpp" -o "$out/unicode-data.o"
"$cxx" "$@" -mavx2 -mfma -ffp-contract=fast -DCPU_CAPABILITY_AVX2 -isystem "$torch/include" \
    -c src/image/z_noise.cpp -o "$out/z_noise.o"
set -- "$@" -DG9_IMAGE_DIRECT_F32 -DG9_Z_BLAS -DG9IMAGE_VAE_SGEMM
# Keep ATen and the noise-specific AVX flags in separate translation units.
case "${Z_ENCODER_PRECISION:-scalar}" in
    improved) set -- "$@" -DG9_Z_ENCODER_BLAS -DG9_Z_ENCODER_RMS ;;
    pinned)
        "$cxx" "$@" -isystem "$torch/include" -c src/image/z_pinned.cpp -o "$out/z_pinned.o"
        set -- "$@" -DG9_Z_PINNED "$out/z_pinned.o"
        ;;
esac
set -- "$@" tests/image/z_render.cpp "$out/unicode.o" "$out/unicode-data.o" "$out/z_noise.o" "$lib/libtorch_cpu.so"
if [ "${Z_ENCODER_PRECISION:-scalar}" = pinned ]; then set -- "$@" "$lib/libc10.so"; fi
"$cxx" "$@" "-Wl,-rpath,$lib" -l:libz.so.1 -o "$out/z_render"
