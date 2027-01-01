"""Weight-free CLI contract checks. Checkpoint parity uses the separate reference suite."""
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(binary, *args, expected=0):
    result = subprocess.run([binary, *args], capture_output=True, timeout=10)
    if result.returncode != expected or (expected and result.stdout):
        raise AssertionError((binary, args, result.returncode, result.stderr[:200]))
    return result.stdout


def check(noise, frozen):
    a = run(noise, "17")
    if len(a) != 16 * 64 * 64 * 4 or not all(math.isfinite(x) for x, in struct.iter_unpack("<f", a)):
        raise AssertionError("invalid FP32 sample")
    if run(noise, "17") != a or run(noise, "42") == a:
        raise AssertionError("seed repeatability")
    for seed in ("", "17x", "-1", "+1", "4294967296"):
        run(noise, seed, expected=1)
    run(frozen, expected=1)
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "missing.safetensors"
        for mode in ("invalid", "cpu", "host"):
            run(frozen, mode, missing, missing, missing, missing, expected=1)


if __name__ == "__main__":
    check(*sys.argv[1:])
