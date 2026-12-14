#!/usr/bin/env bash
# Launch ruby-gfx900's g9-server inside a ROCm 6.3.4 container with dual-MI25 settings.
# Usage:
#   MODELS_DIR=/path/to/models RUBY_DIR=/path/to/ruby-gfx900 ./run-ruby-docker.sh \
#     --ctx 196608 --mtp auto --mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf \
#     /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
set -euo pipefail

IMG="${IMG:-rocm/dev-ubuntu-24.04:6.3.4-complete}"
MODELS_DIR="${MODELS_DIR:?Set MODELS_DIR to your local GGUF directory}"
RUBY_DIR="${RUBY_DIR:?Set RUBY_DIR to your built ruby-gfx900 checkout}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
G9_RSPLIT="${G9_RSPLIT:-0,1}"
G9_KV_HOST="${G9_KV_HOST:-1}"

VIDEO_GID="$(getent group video | cut -d: -f3)"
RENDER_GID="$(getent group render | cut -d: -f3)"

exec docker run --rm -it \
  --name ruby-gfx900-server \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add "${VIDEO_GID}" \
  --group-add "${RENDER_GID}" \
  --security-opt seccomp=unconfined \
  -e "G9_RSPLIT=${G9_RSPLIT}" \
  -e "G9_KV_HOST=${G9_KV_HOST}" \
  -v "${RUBY_DIR}:/ruby:ro" \
  -v "${MODELS_DIR}:/models:ro" \
  "${IMG}" \
  /ruby/build/bin/g9-server --host "${HOST}" --port "${PORT}" "$@"
