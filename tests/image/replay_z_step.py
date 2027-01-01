"""Isolate conditioning and incoming latent drift at a single case 0 forward."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from check_render import REVISION, measure, read
from test_z_transformer import run


def stats(actual, target):
    diff = actual.double() - target.double()
    peak = diff.abs().max().item()
    return dict(relative_l2=(diff.norm() / target.double().norm()).item(),
                max_abs=peak, peak_ratio=peak / target.abs().max().item(),
                exact=torch.equal(actual, target))


def replay(args):
    ref, native = args.reference, args.native
    meta, saved = [json.loads((root / "complete.json").read_text()) for root in (ref, native)]
    if (meta["revision"] != REVISION or meta["case"] != 0 or meta["family"] != "z" or
            meta["seed"] != 17 or meta["forwards"] != 9 or
            any(meta[k] != saved[k] for k in ("seed", "family", "timesteps", "sigmas", "forwards"))):
        raise ValueError("expected matching case 0 traces")
    if json.loads((ref / "tokens.json").read_text()) != json.loads((native / "tokens.json").read_text()):
        raise ValueError("token mismatch")
    shards = sorted(args.transformer.glob("diffusion_pytorch_model-*-of-00003.safetensors"))
    if len(shards) != 3:
        raise ValueError("expected three verified Z shards")
    step = args.step
    target = f"prediction-{step:02}"
    incoming = f"latent-{step - 1:02}" if step else "initial"
    time = (1000 - torch.tensor([meta["timesteps"][step]], dtype=torch.float32)) / 1000
    baseline = torch.from_numpy(read(ref, target))
    original = torch.from_numpy(read(native, target))
    roots = {"R": ref, "N": native}
    args.output.mkdir(mode=0o700, exist_ok=False)
    report = dict(step=step, order="latent then conditioning", incoming=incoming, runs={})
    outputs = {}
    for pair in (("RR",) if args.reference_only else ("RR", "NR", "RN", "NN")):
        data = dict(latent=torch.from_numpy(read(roots[pair[0]], incoming)).reshape(16, 64, 64),
                    caption=torch.from_numpy(read(roots[pair[1]], "conditioning")), time=time)
        result = run(args.binary.resolve(), "predict", data, shards).reshape_as(baseline)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite prediction")
        outputs[pair] = result
        save_file({"value": result}, args.output / (pair + ".safetensors"))
        metrics = measure(target, baseline.numpy(), result.numpy())
        report["runs"][pair] = dict(reference=metrics, original=stats(result, original))
        print(pair, json.dumps(report["runs"][pair], allow_nan=False), flush=True)
    if args.reference_only:
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if not report["runs"]["RR"]["reference"]["passed"]:
            raise ValueError("local prediction exceeded trace tolerance")
        return
    report["contrasts"] = {a + "-" + b: stats(outputs[a], outputs[b])
                           for a, b in (("NR", "RR"), ("RN", "RR"), ("NN", "NR"), ("NN", "RN"))}
    print(json.dumps(report["contrasts"], allow_nan=False))
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not torch.equal(outputs["NN"], original):
        raise ValueError("original prediction did not reproduce exactly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "transformer", "reference", "native", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--step", type=int, choices=range(9), default=7)
    parser.add_argument("--reference-only", action="store_true",
                        help="isolate one local prediction using both saved reference inputs")
    replay(parser.parse_args())
