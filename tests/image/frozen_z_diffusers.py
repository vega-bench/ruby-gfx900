"""Compare the frozen CPU trace with pinned CPU Diffusers continuously and locally."""
import json
from pathlib import Path
import sys

import diffusers
import numpy as np
from safetensors.torch import load_file
import torch

from frozen_z_step import N, stats


@torch.inference_mode()
def compare(model, root):
    if diffusers.__version__ != "0.37.0" or torch.__version__ != "2.8.0+cpu":
        raise ValueError("expected pinned CPU environment")
    net = diffusers.ZImageTransformer2DModel.from_pretrained(
        model, local_files_only=True, torch_dtype=torch.float32).eval()
    data = load_file(root / "input.safetensors")
    trace = np.memmap(root / "cpu.bin", dtype=np.float32, mode="r")
    states = trace[:31*N].reshape(31, 1, 1056, 3840)
    records = []

    def capture(module, args, output):
        index = len(records)
        own_input = torch.from_numpy(states[index].copy())
        local = module.forward(own_input, *args[1:])
        row = dict(layer=index, incoming=stats(states[index], args[0].numpy()),
                   continuous=stats(states[index+1], output.numpy()),
                   local=stats(states[index+1], local.numpy()))
        records.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)

    for block in net.layers:
        block.register_forward_hook(capture)
    pred = net([data["latent"].unsqueeze(1)], data["time"], [data["caption"]],
               return_dict=False)[0][0]
    if len(records) != 30:
        raise ValueError("incomplete trace")
    summary = dict(prediction=stats(trace[31*N:], pred.numpy().reshape(-1)), layers=records)
    print(summary["prediction"])
    (root / "diffusers.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
