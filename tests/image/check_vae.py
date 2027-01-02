"""Offline Z case 0 decoder comparison. All inputs and outputs stay on the weight host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import diffusers
import torch
from safetensors.torch import load_file, save_file


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def metrics(actual, expected):
    require(actual.shape == expected.shape and torch.isfinite(expected).all()
            and torch.isfinite(actual).all(), "bad decode")
    delta = (actual - expected).abs().double()
    codes = ((actual * 255).round() - (expected * 255).round()).abs()
    peak = delta.max().item()
    rms = delta.square().mean().sqrt().item()
    largest = int(codes.max())
    return dict(max_abs=peak, rmse=rms, max_code_error=largest,
                changed_channels=int(codes.count_nonzero()),
                passed=peak <= 0.005 and rms <= 1e-4 and largest <= 1)


def check(args):
    torch.set_num_threads(1)
    require(diffusers.__version__ == "0.37.0", "wrong Diffusers version")
    weights = args.vae / "diffusion_pytorch_model.safetensors"
    for path, digest in [
        (weights, "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"),
        (args.vae / "config.json", "e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd")
    ]:
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "VAE digest mismatch")
    meta = json.loads((args.capture / "complete.json").read_text())
    require(meta["case"] == 0 and meta["seed"] == 17 and meta["family"] == "z"
            and meta["revision"] == "f332072aa78be7aecdf3ee76d5c247082da564a6"
            and meta["forwards"] == 9, "expected pinned Z case 0")
    latent = load_file(args.capture / "latent-08.safetensors")["value"]
    require(latent.shape == (1, 16, 64, 64) and latent.dtype == torch.float32
            and torch.isfinite(latent).all(), "invalid captured latent")
    side = args.side
    start = (64 - side) // 2
    latent = latent[:, :, start:start+side, start:start+side]
    model = diffusers.AutoencoderKL.from_pretrained(
        str(args.vae), torch_dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).eval()
    sample = (latent / model.config.scaling_factor + model.config.shift_factor).contiguous()
    reference = model.decode(sample).sample
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.safetensors"
        save_file({"latent": sample}, path)
        output = subprocess.check_output([args.executable.resolve(), weights, path], timeout=600)
    require(len(output) == 4 * reference.numel(), "invalid native byte count")
    raw = torch.frombuffer(bytearray(output), dtype=torch.float32).reshape_as(reference)
    require(torch.isfinite(raw).all(), "nonfinite native output")
    pixels = (raw / 2 + 0.5).clamp(0, 1)
    expected = (reference / 2 + 0.5).clamp(0, 1)
    comparisons = {"fresh": metrics(pixels, expected)}
    if side == 64:
        saved = load_file(args.capture / "pixels.safetensors")["value"]
        comparisons["saved"] = metrics(pixels, saved)
        comparisons["reference_vs_saved"] = metrics(expected, saved)
    args.output.mkdir(mode=0o700, exist_ok=False)
    report = dict(side=side, comparisons=comparisons, raw_peak=float((raw-reference).abs().max()),
                  passed=all(item["passed"] for item in comparisons.values()))
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text)
    save_file({"value": pixels}, args.output / "native-pixels.safetensors")
    print(text)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "vae", "capture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--side", type=int, choices=(4, 64), default=4)
    with torch.inference_mode():
        raise SystemExit(0 if check(parser.parse_args()) else 1)
