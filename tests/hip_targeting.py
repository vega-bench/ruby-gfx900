#!/usr/bin/env python3
"""Check CPU-side CMake targeting for Ruby and its vendored HIP backend."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXACT = "gfx906:sramecc+:xnack-"
COMPILERS = {
    "C": "/opt/rocm/llvm/bin/clang",
    "CXX": "/opt/rocm/llvm/bin/clang++",
    "HIP": "/opt/rocm/llvm/bin/clang++",
}


def architectures(entries):
    return {tuple(word.split("=", 1)[1] for word in shlex.split(entry["command"])
                  if word.startswith("--offload-arch=")) for entry in entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--compile", action="store_true", help="compile a real Ruby HIP object for each configuration")
    args = parser.parse_args()
    args.build_dir.mkdir(parents=True, exist_ok=True)
    cases = (
        ("generic", [], ("gfx906",)),
        ("ruby-override", [f"-DRUBY_HIP_ARCH={EXACT}"], (EXACT,)),
        ("cmake-override", [f"-DCMAKE_HIP_ARCHITECTURES={EXACT}"], (EXACT,)),
        ("explicit-list", ["-DRUBY_HIP_ARCH=gfx906;gfx90a", f"-DCMAKE_HIP_ARCHITECTURES={EXACT}"],
         ("gfx906", "gfx90a")),
    )
    env = {key: value for key, value in os.environ.items() if key not in ("HIPCXX", "HIPFLAGS")}
    for label, overrides, expected in cases:
        dest = (args.build_dir / label).resolve()
        dest.mkdir()
        command = ["cmake", "-S", str(ROOT), "-B", str(dest), "-G", "Ninja",
                   "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                   "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=gfx906", "-DGPU_TARGETS=gfx906",
                   *(f"-DCMAKE_{lang}_COMPILER={path}" for lang, path in COMPILERS.items()), *overrides]
        with (dest / "configure.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        entries = json.loads((dest / "compile_commands.json").read_text())
        core = [entry for entry in entries if entry["file"].endswith(".hip") and
                "/g9core.dir/" in entry["command"]]
        vendor = [entry for entry in entries if "/ggml-hip.dir/" in entry["command"]
                  and entry["file"].endswith(".cu")]
        for name, group in (("Ruby", core), ("ggml-hip", vendor)):
            if not group or architectures(group) != {expected}:
                raise SystemExit(f"{label} {name}: expected {expected}, got {architectures(group)}")
        if args.compile:
            with (dest / "compile.log").open("w") as log:
                subprocess.run(["ninja", "-C", str(dest), "CMakeFiles/g9core.dir/src/core/dgraph.hip.o"],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"PASS {label}: {';'.join(expected)}", flush=True)


if __name__ == "__main__":
    main()
