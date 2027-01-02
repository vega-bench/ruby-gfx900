"""Fast, weight-free checks of the standalone render CLI's refusal paths."""
from pathlib import Path
import subprocess
import sys
import tempfile


def check(binary):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        marker = b"synthetic-private-input"

        def reject(seed, path, data):
            result = subprocess.run([binary, base / "missing", seed, path], input=data,
                                    capture_output=True, timeout=20)
            if (result.returncode != 1 or marker in result.stderr + result.stdout
                    or (path / "complete.json").exists()):
                raise AssertionError("failure handling")

        for seed in ("", "-1", "+2", "17x", "4294967296"):
            reject(seed, base / "bad-seed", marker)
        reject("17", base / "too-long", marker + b"x" * 4097)
        if list(base.iterdir()):
            raise AssertionError("invalid request created output")
        reject("17", base / "no-model", marker)
        existing = base / "existing"
        existing.mkdir()
        (existing / "native.png").write_bytes(marker)
        reject("17", existing, marker)
        if (existing / "native.png").read_bytes() != marker:
            raise AssertionError("overwrote existing output")


if __name__ == "__main__":
    check(sys.argv[1])
