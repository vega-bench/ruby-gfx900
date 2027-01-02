"""CPU-only Z block and prediction parity with the pinned offline pipeline."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors.torch import load_file, save_file


def compare(name, raw, expected, tolerance):
    if raw.numel() != expected.numel() or not torch.isfinite(raw).all():
        raise ValueError(name)
    delta = raw.double() - expected.flatten().double()
    relative = (delta.norm() / expected.double().norm()).item()
    print(name, "peak", delta.abs().max().item(), "relative L2", relative, flush=True)
    if not relative <= tolerance:
        raise ValueError(name + " relative error")


def run(binary, mode, data, shards=()):
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "input.safetensors"
        save_file(data, source)
        blob = subprocess.check_output([binary, mode, source, *shards])
    return torch.frombuffer(bytearray(blob), dtype=torch.float32)


def tiny(binary):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel

    torch.manual_seed(17)
    net = ZImageTransformer2DModel(dim=128, n_heads=1, n_kv_heads=1, cap_feat_dim=16,
                                  n_refiner_layers=1, n_layers=2).eval()
    net.x_pad_token.normal_()
    net.cap_pad_token.normal_()
    first = []
    net.layers[0].register_forward_hook(lambda module, args, out: first.append(out.clone()))
    for count, time in [(17, 0.), (32, .375), (33, 1.)]:
        data = dict(net.state_dict(), latent=torch.randn(16, 8, 8),
                    caption=torch.randn(count, 16), time=torch.tensor([time]))
        pred = net([data["latent"].unsqueeze(1)], data["time"], [data["caption"]], return_dict=False)[0][0]
        result = run(binary, "tiny", data)
        split = first[-1].numel()
        compare("synthetic block", result[:split], first[-1], 2e-5)
        compare("synthetic prediction", result[split:], pred, 3e-5)


def checkpoint(args):
    def read(name):
        return load_file(args.reference / (name + ".safetensors"))["value"]

    data = dict(latent=read("initial").reshape(16, 64, 64), caption=read("conditioning"),
                time=torch.zeros(1))
    shards = sorted(args.transformer.glob("diffusion_pytorch_model-*-of-00003.safetensors"))
    if len(shards) != 3:
        raise ValueError("expected three verified Z shards")
    mode = "predict" if args.predict else "first"
    expected = read("prediction-00" if args.predict else "first-block")
    compare(mode, run(args.binary, mode, data, shards), expected, 1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--transformer", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--predict", action="store_true")
    options = parser.parse_args()
    with torch.inference_mode():
        if options.transformer and options.reference:
            checkpoint(options)
        elif options.transformer or options.reference or options.predict:
            parser.error("both --transformer and --reference are required")
        else:
            tiny(options.binary)
