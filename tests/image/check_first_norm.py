"""Compare active rows of layer 0 using pinned Qwen3 RMS math on the CPU."""
import json
from pathlib import Path
import subprocess
import sys

from safetensors import safe_open
from safetensors.torch import load, load_file
import torch


def measure(candidate, reference):
    if (candidate.shape != reference.shape or candidate.dtype != torch.float32
            or not torch.isfinite(candidate).all() or not torch.isfinite(reference).all()
            or reference.norm() == 0):
        raise ValueError("invalid comparison")
    delta = (candidate.double() - reference.double())
    return dict(changed=int((delta != 0).sum()), max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm() / reference.double().norm()))


def compare(executable, root, capture):
    raw = subprocess.check_output([executable, root, capture, "--first-norm"], timeout=120)
    native = load(raw)["value"]
    path = root / "text_encoder"
    key = "model.layers.0.input_layernorm.weight"
    index = json.loads((path / "model.safetensors.index.json").read_text())
    name = index["weight_map"][key]
    if Path(name).name != name:
        raise ValueError("invalid shard path")
    with safe_open(path / name, framework="pt", device="cpu") as weights:
        gain = weights.get_tensor(key).float()
    x = load_file(capture / "states.safetensors")["value"][0]
    if x.dtype != torch.float32 or gain.shape != (2560,):
        raise ValueError("invalid first layer")
    # Pinned Qwen3RMSNorm.forward in the reference environment.
    variance = x.pow(2).mean(-1, keepdim=True)
    reference = gain * (x * torch.rsqrt(variance + 1e-6))
    wide = x.double().square().mean(-1, keepdim=True).float()
    control = gain * (x * torch.rsqrt(wide + 1e-6))
    return dict(native=measure(native, reference), wide=measure(control, reference),
                native_vs_wide=measure(native, control))


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), allow_nan=False))
