"""Check the Euler arithmetic independently of the model on saved Z traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_render import read, REVISION


def transition(latent, prediction, sigmas, i):
    scale = np.float32(sigmas[i]) - np.float32(sigmas[i + 1])
    return latent + prediction * scale


def diagnose(reference, native):
    meta, saved = [json.loads((root / "complete.json").read_text()) for root in (reference, native)]
    if (meta["revision"] != REVISION or meta["case"] != 0 or meta["family"] != "z" or
            meta["seed"] != 17 or meta["forwards"] != 9 or len(meta["sigmas"]) != 10 or
            any(meta[k] != saved[k] for k in ("seed", "family", "timesteps", "sigmas", "forwards"))):
        raise ValueError("expected matching case 0 traces")
    roots = (reference, native)
    previous = [read(root, "initial").reshape(-1) for root in roots]
    if not np.array_equal(*previous):
        raise ValueError("initial noise differs")
    result = []
    for i in range(9):
        predictions = [read(root, f"prediction-{i:02}").reshape(-1) for root in roots]
        states = [read(root, f"latent-{i:02}").reshape(-1) for root in roots]
        for root, x, p, y in zip(roots, previous, predictions, states):
            if not np.array_equal(transition(x, p, meta["sigmas"], i), y):
                raise ValueError(f"{root.name} step {i}: Euler replay mismatch")
        before = previous[1].astype(np.float64) - previous[0]
        after = states[1].astype(np.float64) - states[0]
        scale = np.linalg.norm(before)
        result.append(dict(step=i, error_norm=float(np.linalg.norm(after)),
                           increment_norm=float(np.linalg.norm(after - before)),
                           amplification=float(np.linalg.norm(after) / scale) if scale else None))
        previous = states
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.reference, args.native), indent=2, allow_nan=False))
