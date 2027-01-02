"""Check raw Z prompts end to end. Failed tolerances are never treated as expected passes."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from safetensors.torch import load_file

from check_encoder import CASES, REVISION, active_tokens, compare, require, validate_schedule


def check_failures(binary, model):
    with TemporaryDirectory() as tmp:
        empty = Path(tmp)
        for root, raw in ((empty, b"synthetic-marker"), (model, b""), (model, b"\xff"),
                          (model, b"synthetic-marker" + b"1" * 513), (model, b"1" * 4097)):
            result = subprocess.run([binary, root], input=raw, capture_output=True, timeout=30)
            require(result.returncode == 1 and not result.stdout and
                    b"synthetic-marker" not in result.stderr, "incorrect failure handling")


def run(binary, model, references, output, previous=None):
    binary = binary.resolve(strict=True)
    check_failures(binary, model)
    output.mkdir(mode=0o700, exist_ok=False)
    results = []
    candidates = {}
    for case, (index, prompt, seed) in enumerate(CASES):
        directory = references / f"z-case-{case}"
        meta = json.loads((directory / "complete.json").read_text())
        validate_schedule(meta)
        require(meta["revision"] == REVISION and meta["family"] == "z" and
                (meta["case"], meta["prompt"], meta["seed"]) == (case, prompt, seed),
                "unexpected reference fixture")
        ids, mask, reference = [
            load_file(directory / (key + ".safetensors"))["value"]
            for key in ("input_ids", "attention_mask", "conditioning")
        ]
        count = len(active_tokens(ids, mask)["input_ids"])
        # The native encoder has no seed input. Reuse each prompt across its seed pair.
        if prompt not in candidates:
            path = output / f"prompt-{index}.safetensors"
            with path.open("xb") as stream:
                subprocess.run([binary, model], input=prompt.encode("utf-8"), stdout=stream,
                               check=True, timeout=1200)
            candidates[prompt] = path
        path = candidates[prompt]
        row = compare(reference, load_file(path)["value"], count)
        row.update(case=case, seed=seed, prompt_index=index, revision=REVISION)
        if previous:
            row["matches_saved_native"] = path.read_bytes() == previous[case].read_bytes()
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return all(row["passed"] and row.get("matches_saved_native", True) for row in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "references", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--previous", type=Path, nargs=len(CASES), metavar="NATIVE_FILE",
                        help="previous native conditioning files in case order")
    raise SystemExit(0 if run(**vars(parser.parse_args())) else 1)
