"""CPU-only frozen step 07 replay. Never invoke HIP or update any input trace."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors.numpy import save_file

from check_render import measure, read, require

N = 1056 * 3840


def stats(x, y):
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite layer")
    a, b = x.astype(np.float64), y.astype(np.float64)
    return dict(relative_l2=float(np.linalg.norm(a-b) / np.linalg.norm(b)),
                max_abs=float(np.max(np.abs(a-b))), exact=np.array_equal(x, y))


def main(args):
    saved = [json.loads((root / "complete.json").read_text())
             for root in (args.hybrid, args.cpu, args.reference)]
    for info in saved:
        require(info["seed"] == 17 and info["family"] == "z" and info["forwards"] == 9
                and info["timesteps"] == saved[0]["timesteps"], "expected case 0")
    shards = sorted(args.transformer.glob("diffusion_pytorch_model-*-of-00003.safetensors"))
    require(len(shards) == 3, "missing shards")
    caption = read(args.hybrid, "conditioning")
    require(np.array_equal(caption, read(args.cpu, "conditioning")), "conditioning changed")
    args.output.mkdir(mode=0o700)
    fixture = args.output / "input.safetensors"
    save_file(dict(latent=read(args.hybrid, "latent-06").reshape(16, 64, 64), caption=caption,
                   time=(1000 - np.array([saved[0]["timesteps"][7]], dtype=np.float32))/1000), fixture)
    traces = {}
    report = {}
    key = "prediction-07"
    for mode in ("cpu", "host"):
        path = args.output / (mode + ".bin")
        with path.open("xb") as stream:
            subprocess.run([args.binary.resolve(), mode, fixture, *shards], stdout=stream, check=True)
        trace = np.memmap(path, mode="r", dtype=np.float32)
        require(trace.size == 31*N + 65536, "invalid trace")
        traces[mode] = trace[:31*N].reshape(31, N)
        result = trace[-65536:].reshape(16, 1, 64, 64)
        report[mode] = dict(frozen_vs_hybrid=stats(result, read(args.hybrid, key)),
                            changed_input_vs_cpu=stats(result, read(args.cpu, key)),
                            reference=measure(key, read(args.reference, key), result))
        print(mode, json.dumps(report[mode], allow_nan=False), flush=True)
    report["host_vs_cpu"] = [stats(x, y) for x, y in zip(traces["host"], traces["cpu"])]
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "transformer", "reference", "cpu", "hybrid", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
