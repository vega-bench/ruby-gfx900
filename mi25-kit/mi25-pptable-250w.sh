#!/usr/bin/env bash
# Raise Vega 10 (MI25 / WX 9100) SocketPowerLimit via soft pp_table while keeping AVFS active.
# Usage: sudo ./mi25-pptable-250w.sh [WATTS]
# Env overrides: UPP=/path/to/upp  AVFS_SRC=/usr/src/vega10-avfs-keep-1.1
set -euo pipefail

WATTS="${1:-250}"
UPP="${UPP:-$(command -v upp || true)}"
AVFS_SRC="${AVFS_SRC:-/usr/src/vega10-avfs-keep-1.1}"
BACKUP_DIR="/var/backups/mi25-pptable"

if [[ -z "$UPP" || ! -x "$UPP" ]]; then
  echo "mi25-pptable: 'upp' not found in PATH (pip install upp, or pass UPP=/path/to/upp)" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"

# Load kprobe BEFORE writing pp_table so amdgpu keeps AVFS enabled (~140 mV lower voltage under load).
if ! modprobe vega10_avfs_keep 2>/dev/null; then
  KVER="$(uname -r)"
  if [[ -d "$AVFS_SRC" && -d "/lib/modules/$KVER/build" ]]; then
    echo "mi25-pptable: building vega10_avfs_keep for $KVER..."
    make -C "/lib/modules/$KVER/build" M="$AVFS_SRC" clean >/dev/null 2>&1 || true
    make -C "/lib/modules/$KVER/build" M="$AVFS_SRC" modules
    make -C "/lib/modules/$KVER/build" M="$AVFS_SRC" modules_install
    depmod -a "$KVER"
    modprobe vega10_avfs_keep
  else
    echo "mi25-pptable: WARNING vega10_avfs_keep not loaded; amdgpu will disable AVFS on pp_table write" >&2
  fi
fi

# Wait up to 90s for every AMD MI25 (0x6860) / WX 9100 (0x6861) device to expose writable pp_table.
expected=()
for dev in /sys/bus/pci/devices/*; do
  [[ "$(cat "$dev/vendor" 2>/dev/null || true)" == "0x1002" ]] || continue
  did="$(cat "$dev/device" 2>/dev/null || true)"
  [[ "$did" == "0x6861" || "$did" == "0x6860" ]] || continue
  expected+=("$(basename "$dev")")
done
(( ${#expected[@]} > 0 )) || { echo "mi25-pptable: no MI25/WX9100 cards found" >&2; exit 1; }

declare -A done_devs=()
deadline=$(( SECONDS + 90 ))
while :; do
  for bdf in "${expected[@]}"; do
    [[ -n "${done_devs[$bdf]:-}" ]] && continue
    ppt="/sys/bus/pci/devices/$bdf/pp_table"
    [[ -w "$ppt" ]] || continue

    orig="$BACKUP_DIR/pp_table_${bdf}.orig.bin"
    if [[ ! -f "$orig" ]]; then
      cp "$ppt" "$orig"
    fi
    tmp="$(mktemp "/tmp/pp_table_${bdf}.XXXXXX.bin")"
    cp "$ppt" "$tmp"
    "$UPP" --pp-file="$tmp" set "/PowerTuneTable/SocketPowerLimit=${WATTS}" -w
    cat "$tmp" > "$ppt"
    rm -f "$tmp"
    echo manual > "/sys/bus/pci/devices/$bdf/power_dpm_force_performance_level"
    echo 5 > "/sys/bus/pci/devices/$bdf/pp_power_profile_mode"
    echo "mi25-pptable: $bdf SocketPowerLimit -> ${WATTS}W (avfs_keep flips=$(cat /sys/module/vega10_avfs_keep/parameters/flips 2>/dev/null || echo n/a))"
    done_devs[$bdf]=1
  done
  (( ${#done_devs[@]} == ${#expected[@]} )) && exit 0
  (( SECONDS >= deadline )) && { echo "mi25-pptable: timed out waiting for pp_table" >&2; exit 1; }
  sleep 1
done
