"""Prepare the pinned first joint block on CPU. No HIP runtime or device access."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from check_render import REVISION, read
from test_z_transformer import run


def prepare(binary, transformer, reference, output):
    meta = json.loads((reference / "complete.json").read_text())
    if (meta["revision"] != REVISION or meta["case"] != 0 or meta["family"] != "z"
            or meta["seed"] != 17 or meta["timesteps"][0] != 1000):
        raise ValueError("expected case 0")
    shards = sorted(transformer.glob("diffusion_pytorch_model-*-of-00003.safetensors"))
    if len(shards) != 3:
        raise ValueError("expected verified transformer shards")
    data = dict(latent=torch.from_numpy(read(reference, "initial")).reshape(16, 64, 64),
                caption=torch.from_numpy(read(reference, "conditioning")), time=torch.zeros(1))
    output.mkdir(mode=0o700, exist_ok=False)
    raw = run(binary.resolve(), "block-input", data, shards)
    if raw.numel() != 256 + 1056 * 3840 or not torch.isfinite(raw).all():
        raise ValueError("invalid refiner output")
    pos = torch.zeros((1056, 3), dtype=torch.int32)
    pos[:1024, 0] = 33
    pos[:1024, 1] = torch.arange(1024) // 32
    pos[:1024, 2] = torch.arange(1024) % 32
    pos[1024:, 0] = torch.arange(1, 33)
    save_file(dict(time_embedding=raw[:256].clone(), hidden=raw[256:].reshape(1056, 3840).clone(),
                   positions=pos), output / "inputs.safetensors")
    rows = run(binary.resolve(), "first", data, shards).reshape(1056, 3840)
    target = torch.from_numpy(read(reference, "first-block")).reshape_as(rows)
    error = float((rows.double() - target).norm() / target.double().norm())
    if not error <= 1e-4:
        raise ValueError("first block failed")
    save_file(dict(value=rows), output / "expected.safetensors")
    print("first block CPU relative L2", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "transformer", "reference", "output"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
