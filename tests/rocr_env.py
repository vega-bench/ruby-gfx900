#!/usr/bin/env python3
"""Exercise the real startup initializer in fresh CPU processes on Linux."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM", "GPU_FORCE_BLIT_COPY_SIZE")
PREFIX = "7f0000-7f1000 r-xp 0 08:01 1 /opt/rocm/lib/libhsa-runtime64.so."
MODERN = PREFIX + "1.22.0"
ABSENT = "<unset>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    args = parser.parse_args()
    args.build_dir.mkdir(parents=True, exist_ok=True)
    probe = (args.build_dir / "rocr-env-probe").resolve()
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17",
                    "-I", str(ROOT / "tests/ckpt-image/hip_shim"),
                    "-I", str(ROOT / "src/core"), str(ROOT / "tests/rocr-env.cpp"),
                    "-Wl,--wrap=fopen,--wrap=setenv", "-o", str(probe)], check=True)
    cases = (
        ("legacy production", PREFIX + "1.18.0", None, {}, ("0", ABSENT, "64")),
        ("legacy patch and deleted map", PREFIX + "1.18.2 (deleted)", None, {}, ("0", ABSENT, "64")),
        ("nonruntime filename", PREFIX + "1.18.0.backup", None, {}, ("0", "0", "64")),
        ("basename with extra words", PREFIX + "1.18.0 copy", None, {}, ("0", "0", "64")),
        ("mapped data beside 1.22", PREFIX.replace("r-xp", "r--p") + "1.18.0\n" + MODERN, None, {}, ("0", "0", "64")),
        ("legacy mapped code", PREFIX.replace("r-xp", "r--p") + "1.18.0\n" + PREFIX + "1.18.0", None, {}, ("0", ABSENT, "64")),
        ("installed version fixture", PREFIX + "1.21.0", None, {}, ("0", "0", "64")),
        ("1.22 SVM write fails", MODERN, None, {"TEST_SVM_FAIL": "1"}, (ABSENT, ABSENT, "64")),
        ("1.22 explicit empty SVM", MODERN, None, {NAMES[1]: ""}, (ABSENT, "", "64")),
        ("1.22 forced USERPTR on", MODERN, 0, {NAMES[0]: "1", NAMES[1]: "0"}, ("1", "0", "64")),
        ("new thunk", MODERN, None, {}, ("0", "0", "64")),
        ("unknown runtime", None, None, {}, ("0", "0", "64")),
        ("pool below reserve", MODERN, (1536 << 20) - 1, {}, (ABSENT, ABSENT, "64")),
        ("pool at reserve", MODERN, 1536 << 20, {}, ("0", "0", "64")),
        ("explicit userptr zero with low pool", MODERN, 0, {NAMES[0]: "0"}, ("0", "0", "64")),
        ("explicit userptr on", MODERN, None, {NAMES[0]: "1"}, ("1", ABSENT, "64")),
        ("explicit empty userptr", MODERN, None, {NAMES[0]: ""}, ("", ABSENT, "64")),
        ("explicit SVM", MODERN, None, {NAMES[1]: "1"}, (ABSENT, "1", "64")),
        ("explicit SVM off", MODERN, None, {NAMES[1]: "0"}, ("0", "0", "64")),
        ("both overrides and custom blit", MODERN, None, dict(zip(NAMES, ("0", "1", "32"))), ("0", "1", "32")),
    )
    env = {key: value for key, value in os.environ.items()
           if key not in (*NAMES, "TEST_ROCR_MAPS", "TEST_GTT_ROOM", "TEST_SVM_FAIL", "TEST_REAL_MAPS")}
    for label, maps, room, overrides, expected in cases:
        child = dict(env, **overrides)
        if maps is not None:
            child["TEST_ROCR_MAPS"] = maps
        if room is not None:
            child["TEST_GTT_ROOM"] = str(room)
        output = subprocess.check_output([str(probe)], env=child, text=True)
        actual = dict(line.split("=", 1) for line in output.splitlines())
        if actual != dict(zip(NAMES, expected)):
            raise SystemExit(f"{label}: expected {expected}, got {actual}")
        print(f"PASS {label}")


if __name__ == "__main__":
    main()
