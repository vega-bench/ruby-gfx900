#!/bin/sh
# Standalone Z component checks. No checkpoint or GPU access during build.
set -eu
cd "$(dirname "$0")/../.."
out=${1:?specify a build directory}
case "${Z_ENCODER_PRECISION:-scalar}" in
    scalar|improved|pinned) ;;
    *) echo "Z_ENCODER_PRECISION must be scalar, improved or pinned" >&2; exit 2 ;;
esac
if [ "${Z_ENCODER_PRECISION:-scalar}" = improved ] && [ -z "${Z_BLAS_LIB:-}" ]; then
    echo "improved encoder requires Z_BLAS_LIB" >&2
    exit 2
fi
if [ "${Z_ENCODER_PRECISION:-scalar}" = pinned ]; then
    Z_BLAS_LIB=${Z_BLAS_LIB:-}
    lib=$(dirname "$Z_BLAS_LIB")
    if [ "${Z_BLAS_LIB##*/}" != libtorch_cpu.so ] || [ ! -f "$Z_BLAS_LIB" ] || [ ! -f "$lib/libc10.so" ] || [ ! -f "$lib/../include/ATen/ATen.h" ]; then
        echo "pinned encoder requires Z_BLAS_LIB pointing to torch/lib/libtorch_cpu.so and matching CPU headers" >&2
        exit 2
    fi
fi
mkdir -p "$out"
llama=third_party/llama.cpp
cxx=${CXX:-c++}
set -- -O2 -std=c++17 -Wall -Wextra -Werror -Isrc/image -isystem "$llama/vendor" -isystem "$llama/src"
"$cxx" "$@" tests/image/weight_read.cpp -o "$out/weight_read"
"$out/weight_read"
"$cxx" "$@" tests/image/z_attention.cpp -o "$out/z_attention"
"$out/z_attention"
"$cxx" "$@" tests/image/vae.cpp -o "$out/vae"
"$out/vae"
# Upstream defines an unused static conversion helper.
"$cxx" "$@" -Wno-unused-function -c "$llama/src/unicode.cpp" -o "$out/unicode.o"
"$cxx" "$@" -c "$llama/src/unicode-data.cpp" -o "$out/unicode-data.o"
"$cxx" "$@" tests/image/z_tokenizer.cpp "$out/unicode.o" "$out/unicode-data.o" -o "$out/z_tokenizer"
if [ "${Z_ENCODER_PRECISION:-scalar}" = pinned ]; then
    "$cxx" "$@" -DG9_IMAGE_DIRECT_F32 -isystem "$lib/../include" \
        -c src/image/z_pinned.cpp -o "$out/z_pinned.o"
    "$cxx" "$@" -DG9_IMAGE_DIRECT_F32 -DG9_Z_PINNED tests/image/z_encode.cpp \
        "$out/unicode.o" "$out/unicode-data.o" "$out/z_pinned.o" "$Z_BLAS_LIB" \
        "$lib/libc10.so" "-Wl,-rpath,$lib" -o "$out/z_encode"
elif [ "${Z_ENCODER_PRECISION:-scalar}" = improved ]; then
    set -- "$@" -DG9_Z_ENCODER_BLAS -DG9_Z_ENCODER_RMS
    "$cxx" "$@" -DG9_Z_BLAS tests/image/z_encoder_layers.cpp \
        "$Z_BLAS_LIB" "-Wl,-rpath,$(dirname "$Z_BLAS_LIB")" -o "$out/z_encoder_layers"
    "$cxx" "$@" -DG9_Z_BLAS tests/image/z_encode.cpp \
        "$out/unicode.o" "$out/unicode-data.o" "$Z_BLAS_LIB" "-Wl,-rpath,$(dirname "$Z_BLAS_LIB")" -o "$out/z_encode"
else
    "$cxx" "$@" tests/image/z_encode.cpp "$out/unicode.o" "$out/unicode-data.o" -o "$out/z_encode"
fi
# Optional LP64 SGEMM library. Keep the default build independent of Torch.
if [ -n "${Z_BLAS_LIB:-}" ]; then
    set -- "$@" -DG9_Z_BLAS -DG9IMAGE_VAE_SGEMM
fi
for name in z_block z_transformer vae_checkpoint; do
    if [ -n "${Z_BLAS_LIB:-}" ]; then
        "$cxx" "$@" "tests/image/$name.cpp" "$Z_BLAS_LIB" "-Wl,-rpath,$(dirname "$Z_BLAS_LIB")" -o "$out/$name"
    else
        "$cxx" "$@" "tests/image/$name.cpp" -o "$out/$name"
    fi
done
"$out/z_block"
if [ -n "${Z_BLAS_LIB:-}" ]; then
    "$cxx" "$@" tests/image/z_hip_host.cpp "$Z_BLAS_LIB" "-Wl,-rpath,$(dirname "$Z_BLAS_LIB")" -o "$out/z_hip_host"
else
    "$cxx" "$@" tests/image/z_hip_host.cpp -o "$out/z_hip_host"
fi
"$out/z_hip_host"
