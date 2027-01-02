"""Offline FP32 allocation worksheet. No device queries or admission decisions."""
import json
import sys

from placement import GIB, read_headers, split_z


def allocations(pixels, active, weights):
    if pixels not in (512, 1024) or type(active) is not int or not 1 <= active <= 512:
        raise ValueError("unsupported image or caption")
    if type(weights) is not int or weights <= 0:
        raise ValueError("weight bytes")
    n = (pixels // 16) ** 2 + ((active + 31) // 32) * 32
    # Sum even disjoint lifetimes. Assume one streamed layer at a time for
    # scratch, preloaded weights, one head per 64-query attention tile.
    sizes = dict(weights=weights, residual_input_output=2*n*3840*4,
                 normalized_and_projected=2*n*3840*4, qkv_and_attended=4*n*3840*4,
                 ffn_gate_and_hidden=2*n*10240*4, positions=n*3*4,
                 rotary_pairs=n*128*4, modulation=(256+4*3840)*4,
                 attention_tile=64*n*4, upload_panel=4*2**22,
                 reserve=GIB)
    return dict(rows=n, bytes=sizes, remaining_for_unmeasured_bytes=16*GIB-sum(sizes.values()),
                untiled_scores_bytes=30*n*n*4)


def worksheet(sizes):
    a, b, cut = split_z(sizes)
    block = [size for name, size in sizes.items() if name.startswith("layers.0.")]
    if len(block) != 15 or sum(block) != 723641344:
        raise ValueError("unexpected first layer inventory")
    result = {"first_layer_on_b": cut}
    for pixels in (512, 1024):
        for active in (17, 512):
            result[f"{pixels}px-{active}tokens"] = {
                label: allocations(pixels, active, weight)
                for label, weight in (("one_block", sum(block)), ("A", a), ("B", b))}
    return result


if __name__ == "__main__":
    print(json.dumps(worksheet(read_headers(sys.stdin.buffer, "z")), indent=2))
