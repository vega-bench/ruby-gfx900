#!/bin/bash
# Format local safetensors metadata for the inspection CLI. Never emit tensor payloads.
set -euo pipefail
adapter=false
for f in "$@"; do
    if [[ $f == --adapter ]]; then adapter=true; continue; fi
    test -f "$f"
    size=$(stat -c %s -- "$f")
    n=$(head -c 8 -- "$f" | od -An -tu8)
    (( n > 0 && n <= 33554432 && n <= size - 8 ))
    jq -cn --arg file "${f##*/}" --argjson size "$size" --argjson adapter "$adapter" \
        '{file:$file,size:$size,adapter:$adapter}'
    head -c "$((8+n))" -- "$f"
done
