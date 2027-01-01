"""Run the standalone CPU encoder on the valid prefix of a pinned Z reference."""
import argparse
import json
from pathlib import Path
import subprocess

import torch
from safetensors.torch import load_file

from capture import CASES, validate_schedule

REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def active_tokens(ids, mask):
    require(ids.dtype == torch.int64 and mask.dtype == torch.bool and
            ids.shape == mask.shape == (1, 512), "expected one padded Z prompt")
    count = int(mask.sum())
    require(count and mask[0, :count].all(), "expected nonempty right-padded mask")
    require(((ids >= 0) & (ids < 151936)).all(), "out-of-range Qwen3 token")
    return {"input_ids": ids[0, :count].tolist(),
            "attention_mask": mask[0, :count].long().tolist()}


def compare(reference, candidate, count):
    require(reference.dtype == candidate.dtype == torch.float32 and
            reference.shape == candidate.shape == (count, 2560), "conditioning layout")
    a, b = reference.double(), candidate.double()
    for value in (a, b):
        require(torch.isfinite(value).all() and (value.norm(dim=1) > 0).all(),
                "invalid conditioning row")
    error = a - b
    peak = error.abs().max().item()
    ref_peak = a.abs().max().item()
    relative = (error.norm() / a.norm()).item()
    cosine = torch.cosine_similarity(a, b, dim=1, eps=1e-100).min().item()
    passed = relative <= 1e-5 and peak / ref_peak <= 1e-5 and cosine >= 1 - 1e-8
    return dict(shape=list(a.shape), max_abs=peak, reference_max=ref_peak,
                peak_ratio=peak / ref_peak, relative_l2=relative,
                min_row_cosine=cosine, passed=passed)


def run(reference, executable, index, output):
    meta = json.loads((reference / "complete.json").read_text())
    validate_schedule(meta)
    case = meta["case"]
    require(meta["family"] == "z" and meta["revision"] == REVISION and
            type(case) is int and 0 <= case < len(CASES) and
            (meta["prompt"], meta["seed"]) == CASES[case][1:], "unexpected fixture")
    ids, mask, conditioning = [
        load_file(reference / (key + ".safetensors"))["value"]
        for key in ("input_ids", "attention_mask", "conditioning")
    ]
    tokens = active_tokens(ids, mask)
    expected = {"input_ids": ids[0].tolist(), "attention_mask": mask[0].long().tolist()}
    require(json.loads((reference / "tokens.json").read_text()) == expected, "token mismatch")
    output.mkdir(mode=0o700, exist_ok=False)
    with (output / "conditioning.safetensors").open("xb") as stream:
        subprocess.run([executable.resolve(strict=True), "encode", "z", index],
                       input=json.dumps(tokens).encode(), stdout=stream, check=True)
    candidate = load_file(output / "conditioning.safetensors")["value"]
    report = compare(conditioning, candidate, len(tokens["input_ids"]))
    report.update(case=case, revision=meta["revision"])
    result = json.dumps(report, indent=2, allow_nan=False)
    (output / "encoder-comparison.json").write_text(result)
    print(result)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "executable", "index", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(**vars(args)) else 1)
