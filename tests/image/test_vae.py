"""Compare the CPU decoder to a deterministic miniature Diffusers network.

Run with a standalone executable compiled from tests/image/vae.cpp.
Uses no checkpoint files, tokenizer, accelerator, network or model cache.
"""
from pathlib import Path
import subprocess
import sys
import tempfile


def main(executable):
    import diffusers
    import torch
    from diffusers.models.autoencoders.vae import Decoder
    from safetensors.torch import save_file

    if diffusers.__version__ != "0.37.0":
        raise RuntimeError("expected Diffusers 0.37.0")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = Decoder(in_channels=16, out_channels=3, block_out_channels=(4, 8, 16, 16),
                    up_block_types=("UpDecoderBlock2D",) * 4, layers_per_block=2,
                    norm_num_groups=2, mid_block_add_attention=True).eval()
    latent = torch.randn(1, 16, 2, 2)
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        path = Path(tmp) / "fixture.safetensors"
        for dtype in (torch.float32, torch.bfloat16):
            model.to(dtype=dtype)
            tensors = {"decoder." + k: v for k, v in model.state_dict().items()}
            tensors["latent"] = latent
            tensors["expected"] = model.float()(latent).contiguous()
            if tensors["expected"].shape != (1, 3, 16, 16):
                raise ValueError("unexpected decoded dimensions")
            print(dtype, flush=True)
            save_file(tensors, path)
            subprocess.run([executable, str(path)], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
