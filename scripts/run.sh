#!/bin/bash
# scripts/run.sh CMD...: run an engine binary in a ROCm gfx906 container, the repo as the working dir.
# Settings (env, or scripts/local.env, which is not committed): G9_IMAGE the image (default: the Dockerfile's base),
# G9_MOUNT the host directory mounted at the same path (default: the repo's parent, so models next to it are seen),
# G9_MEMLOCK the container's limit of locked memory (default: none; host KV pins GBs, Docker's own default can be 8 MB),
# G9_ENV extra docker run arguments (e.g. "-e G9_INK_KV=q8_0").
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
DEVICES=()
if [ "${G9_CPU_TEST:-0}" != 1 ]; then
  RENDER=$(getent group render | cut -d: -f3)
  DEVICES=(--device=/dev/kfd --device=/dev/dri --group-add video ${RENDER:+--group-add $RENDER})
fi
exec docker run --rm --user "$(id -u):$(id -g)" "${DEVICES[@]}" \
  --ipc=host --security-opt seccomp=unconfined --ulimit core=0 --ulimit memlock=${G9_MEMLOCK:--1:-1} -e HOME=/tmp ${G9_ENV} -v "$MNT:$MNT" -w "$ROOT" \
  ${G9_IMAGE:-mixa3607/rocm-gfx906:7.14-complete} "$@"
