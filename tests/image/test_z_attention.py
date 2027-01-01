"""Optional CPU parity probe with the pinned Diffusers reference."""
import subprocess
import sys


def main(binary):
    import torch
    from diffusers.models.transformers.transformer_z_image import RopeEmbedder, TimestepEmbedder

    raw = subprocess.check_output([binary, "dump"])
    got = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    time = TimestepEmbedder.timestep_embedding(torch.tensor([375.]), 256)
    torch.testing.assert_close(got[:256], time.flatten(), rtol=0, atol=4e-5)
    pos = torch.tensor([[33, 0, 0], [33, 7, 3], [33, 31, 31], [1, 0, 0], [32, 0, 0]])
    freqs = RopeEmbedder(theta=256., axes_dims=[32, 48, 48], axes_lens=[1536, 512, 512])(pos)
    i = torch.arange(5)[:, None]
    d = torch.arange(256)

    def rotate(x):
        pairs = torch.view_as_complex(x.reshape(5, 2, 64, 2))
        return torch.view_as_real(pairs * freqs[:, None]).flatten(2).transpose(0, 1)

    q = rotate(((i * 37 + d * 11) % 31 - 15) / 16.)
    k = rotate(((i * 19 + d * 7) % 29 - 14) / 16.)
    v = (((i * 13 + d * 5) % 23 - 11) / 16.).reshape(5, 2, 128).transpose(0, 1)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1).flatten()
    torch.testing.assert_close(got[256:], expected, rtol=0, atol=2e-6)
    print("max time and attention errors", (got[:256] - time).abs().max().item(),
          (got[256:] - expected).abs().max().item())


if __name__ == "__main__":
    main(sys.argv[1])
