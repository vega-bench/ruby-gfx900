#!/bin/bash
# docker/runtime-files.sh OUT: copy what the server needs of ROCm at run time to OUT (used by the Dockerfile's build stage).
# The libraries the programs load, rocBLAS's gfx906 kernels, and rocminfo / rocm-smi for troubleshooting. The compiler,
# headers and the libraries Ruby does not use stay behind: they are most of the ROCm image.
set -euo pipefail
OUT=$1
R=$(readlink -f "${ROCM_PATH:-/opt/rocm}/lib"); R=${R%/lib}          # the real tree: /opt/rocm/core-7.14
SMI=$(dirname "$(readlink -f "$R/bin/rocm-smi")")
mkdir -p "$OUT"
keep() { cp -a --parents "$@" "$OUT"; }

[ -d "$R/lib/rocblas/library" ] || { echo "runtime-files: no rocBLAS kernels in $R" >&2; exit 1; }
bins=(/usr/local/bin/g9-server /usr/local/bin/g9-gen /usr/local/bin/g9-info "$(readlink -f "$R/bin/rocminfo")" "$R"/lib/librocm_smi64.so)
missing=$(ldd "${bins[@]}" | grep 'not found' || true)
[ -z "$missing" ] || { echo "runtime-files: $missing" >&2; exit 1; }
{ ldd "${bins[@]}" | awk '/=> \//{print $3}'; echo "$R/lib/librocm_smi64.so"; } | while read -r f; do readlink -f "$f"; done | sort -u | grep "^$R/" |
while read -r f; do
    keep "$f"
    for l in "$(dirname "$f")"/*.so*; do                                # the names it is loaded by
        if [ -L "$l" ] && [ "$(readlink -f "$l")" = "$f" ]; then keep "$l"; fi
    done
done
keep "$R/lib/rocblas/library" "$R/bin/rocminfo" "$R/bin/rocm-smi" "$SMI"
rm -rf "$OUT$SMI/__pycache__"
ln -s "$R/lib" "$OUT/opt/rocm/lib"; ln -s "$R/bin" "$OUT/opt/rocm/bin"
mkdir -p "$OUT/etc/ld.so.conf.d"
echo /opt/rocm/lib > "$OUT/etc/ld.so.conf.d/rocm.conf"
# their licences
for d in "$R"/share/doc/*; do case "$(basename "$d")" in *blas*|*solver*|*rocroller*|*hip*|*clr*|*comgr*|*hsa*|*rocr*|*smi*|*rocminfo*|*llvm*|*LLVM*|*profiler-register*|*roctracer*) keep "$d" ;; esac; done
du -sh "$OUT" >&2
