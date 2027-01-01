"""Independent six-case trace gate. Run on the weight host under the pinned venv.

The initial noise and final zero-length step must be exact. Keep the existing
encoder limits. Budget one order of magnitude of accumulated FP32 error for
the first joint block, and one further order for repeated denoising. The
peak guard allows ten times the global relative limit for isolated outliers.
For decoded RGB require RMS at most one 8-bit code and no excursion above
eight codes. These provisional end-to-end limits precede the first native
comparison. The PNG must reproduce the native tensor exactly after quantizing.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from safetensors.numpy import load_file


REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
SHAPES = {"conditioning": (17, 2560), "initial": (16, 1, 64, 64),
          "first-block": (1, 1056, 3840)}
for step in range(9):
    SHAPES[f"prediction-{step:02d}"] = (16, 1, 64, 64)
    SHAPES[f"latent-{step:02d}"] = (1, 16, 64, 64)
SHAPES["pixels"] = (1, 3, 512, 512)


def require(valid, why):
    if not valid:
        raise ValueError(why)


def read(root, name, flat=False, *, case=0):
    data = load_file(root / (name + ".safetensors"))
    require(set(data) == {"value"}, f"{name} tensor keys")
    value = data["value"]
    shape = ((17, 24, 21)[case // 2], 2560) if name == "conditioning" else SHAPES[name]
    require(value.dtype == np.float32, f"{name} dtype")
    require(value.shape == shape or (flat and value.shape == (int(np.prod(shape)),)),
            f"{name} shape {value.shape}")
    require(np.isfinite(value).all(), f"{name} nonfinite")
    if name == "pixels":
        require(value.min() >= 0 and value.max() <= 1, "pixels outside [0,1]")
    return value.reshape(shape)


def measure(name, ref, native):
    a, b = ref.astype(np.float64), native.astype(np.float64)
    error = a - b
    norm = np.linalg.norm(a)
    require(norm > 0, f"{name} zero reference")
    peak = float(np.abs(error).max())
    rms = float(np.sqrt(np.mean(np.square(error))))
    relative = float(np.linalg.norm(error) / norm)
    ratio = float(peak / np.abs(a).max())
    result = dict(max_abs=peak, rmse=rms, relative_l2=relative, peak_ratio=ratio)
    if name == "initial":
        passed = np.array_equal(ref, native)
    elif name == "conditioning":
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        require((denom > 0).all(), "empty conditioning row")
        cosine = float(np.min(np.sum(a * b, axis=1) / denom))
        result["min_row_cosine"] = cosine
        passed = relative <= 1e-5 and ratio <= 1e-5 and cosine >= 1 - 1e-8
    elif name == "pixels":
        passed = rms <= 1 / 255 and peak <= 8 / 255
    else:
        limit = 1e-4 if name == "first-block" else 1e-3
        passed = relative <= limit and ratio <= 10 * limit
    result["passed"] = bool(passed)
    return result


def quantize(pixels):
    # Multiply in float32, then round positive half ties up like std::lround.
    scaled = pixels[0].transpose(1, 2, 0) * np.float32(255)
    return np.floor(scaled.astype(np.float64) + 0.5).astype(np.uint8)


def check_png(path, ref, native):
    with Image.open(path, formats=["PNG"]) as image:
        require(image.size == (512, 512) and image.mode == "RGB" and image.n_frames == 1,
                "expected one 512-square RGB image")
        image.verify()
    with Image.open(path, formats=["PNG"]) as image:
        rgb = np.asarray(image)
    mismatch = int(np.count_nonzero(rgb != quantize(native)))
    delta = np.abs(rgb.astype(np.int16) - quantize(ref))
    return dict(channels_mismatched_to_native=mismatch,
                channels_changed_from_reference=int(np.count_nonzero(delta)),
                max_code_error_from_reference=int(delta.max()), passed=mismatch == 0)


def compare(reference, native, png, *, case=0):
    meta = json.loads((reference / "complete.json").read_text())
    require(meta["family"] == "z" and case in range(6) and meta["case"] == case
            and meta["seed"] == (42 if case % 2 else 17)
            and meta["revision"] == REVISION and meta["forwards"] == meta["steps"] == 9
            and meta["sigmas"][-2:] == [0, 0], "expected pinned case and seed")
    report = {}
    generated = json.loads((native / "complete.json").read_text())
    require(generated["family"] == "z" and generated["size"] == 512 and
            all(generated[key] == meta[key] for key in ("seed", "forwards", "timesteps", "sigmas")),
            "wrong native seed or schedule")
    require(json.loads((reference / "tokens.json").read_text()) ==
            json.loads((native / "tokens.json").read_text()), "prompt IDs or mask differ")
    for name in SHAPES:
        ref, candidate = read(reference, name, case=case), read(native, name, flat=True, case=case)
        report[name] = measure(name, ref, candidate)
        if name == "latent-07":
            previous = candidate
        if name == "latent-08":
            report["terminal_noop"] = {"passed": bool(np.array_equal(previous, candidate))}
        if name == "pixels":
            report["png"] = check_png(png, ref, candidate)
    failures = [name for name, stats in report.items() if not stats["passed"]]
    return dict(revision=REVISION, case=case, checks=report, failures=failures, passed=not failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "native", "png"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--case", type=int, choices=range(6), default=0)
    args = parser.parse_args()
    result = compare(args.reference, args.native, args.png, case=args.case)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        with args.report.open("x") as stream:
            stream.write(text + "\n")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
