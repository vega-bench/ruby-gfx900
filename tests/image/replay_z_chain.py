"""Controlled case 0 replay with reference conditioning and no latent resets."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from check_render import measure, read
from check_z_drift import diagnose, transition
from replay_z_step import stats
from test_z_transformer import run


def replay(args):
    ref, native = args.reference, args.native
    diagnose(ref, native)
    meta = json.loads((ref / "complete.json").read_text())
    if json.loads((ref / "tokens.json").read_text()) != json.loads((native / "tokens.json").read_text()):
        raise ValueError("token mismatch")
    shards = sorted(args.transformer.glob("diffusion_pytorch_model-*-of-00003.safetensors"))
    if len(shards) != 3:
        raise ValueError("expected three verified Z shards")
    state = read(native, "initial").reshape(1, 16, 64, 64)
    caption = torch.from_numpy(read(ref, "conditioning"))
    args.output.mkdir(mode=0o700, exist_ok=False)
    checks = {}
    # Stop after the last nonzero interval. Call 08 cannot change the image.
    for i in range(8):
        time = (1000 - torch.tensor([meta["timesteps"][i]], dtype=torch.float32)) / 1000
        data = dict(latent=torch.from_numpy(state).reshape(16, 64, 64), caption=caption, time=time)
        pred = run(args.binary.resolve(), "predict", data, shards).reshape(16, 1, 64, 64)
        state = transition(state, pred.numpy().reshape(state.shape), meta["sigmas"], i)
        for key, value in ((f"prediction-{i:02}", pred), (f"latent-{i:02}", torch.from_numpy(state))):
            if not torch.isfinite(value).all():
                raise ValueError(key)
            save_file({"value": value}, args.output / (key + ".safetensors"))
            item = measure(key, read(ref, key), value.numpy())
            item["vs_native"] = stats(value, torch.from_numpy(read(native, key)))
            checks[key] = item
            print(key, item["relative_l2"], item["peak_ratio"], item["passed"], flush=True)
    report = dict(conditioning="reference", initial="native", checks=checks,
                  failures=[k for k, v in checks.items() if not v["passed"]])
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return not report["failures"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "transformer", "reference", "native", "output"):
        parser.add_argument(key, type=Path)
    raise SystemExit(0 if replay(parser.parse_args()) else 1)
