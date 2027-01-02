"""Diagnose CPU Z conditioning, stopping before the transformer executes."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import diffusers
from safetensors.torch import load_file, save_file
import torch
import transformers

from check_encoder import CASES, REVISION, compare, require


class Captured(Exception):
    pass


def inspect_case(pipe, root, case, output):
    directory = root / f"z-case-{case}"
    meta = json.loads((directory / "complete.json").read_text())
    _, prompt, seed = CASES[case]
    require(meta["revision"] == REVISION and meta["family"] == "z" and
            meta["case"] == case and meta["seed"] == seed and meta["prompt"] == prompt,
            "wrong reference")
    tensors = {}

    def check_encoder(module, args, kw, result):
        mask = kw["attention_mask"]
        ids = kw["input_ids"]
        for name, actual in (("input_ids", ids), ("attention_mask", mask)):
            expected = load_file(directory / f"{name}.safetensors")["value"]
            require(torch.equal(actual, expected) and actual.dtype == expected.dtype,
                    f"mismatched {name}")
        states = result.hidden_states
        require(len(states) == 37, "unexpected Qwen3 depth")
        tensors["valid"] = states[-2][0, mask[0]].clone()
        tensors["prefix"] = torch.stack([layer[0, :4] for layer in states])

    def stop(module, args, kw):
        prompt_states = args[2] if len(args) > 2 else kw["encoder_hidden_states"]
        tensors["received"] = prompt_states[0].clone()
        raise Captured

    hook = pipe.text_encoder.register_forward_hook(check_encoder, with_kwargs=True)
    before = pipe.transformer.register_forward_pre_hook(stop, with_kwargs=True)
    try:
        with torch.inference_mode():
            pipe(prompt=prompt, width=512, height=512, num_inference_steps=9,
                 guidance_scale=0.0, generator=torch.Generator().manual_seed(seed),
                 output_type="pt")
    except Captured:
        pass
    else:
        raise ValueError("missing transformer hook")
    finally:
        hook.remove()
        before.remove()
    save_file(tensors, output)
    valid = tensors["valid"]
    require(torch.equal(valid, tensors["received"]), "pipeline changed conditioning")
    metrics = {}
    for other in (case & ~1, case | 1):
        ref = load_file(root / f"z-case-{other}" / "conditioning.safetensors")["value"]
        metrics[str(other)] = compare(ref, valid, len(valid))["relative_l2"]
    return dict(case=case, seed=seed, matches_transformer=True, relative_l2=metrics)


def run(model, root, output, cases):
    require(diffusers.__version__ == "0.37.0", "unexpected Diffusers")
    output.mkdir(mode=0o700, exist_ok=False)
    from diffusers.pipelines import pipeline_utils
    order = []
    original = pipeline_utils.load_sub_model

    def load_component(*args, **kwargs):
        order.append(kwargs["name"])
        return original(*args, **kwargs)

    with patch.object(pipeline_utils, "load_sub_model", load_component):
        pipe = diffusers.ZImagePipeline.from_pretrained(
            str(model.resolve(strict=True)), local_files_only=True, torch_dtype=torch.float32,
            use_safetensors=True)
    print(order, flush=True)
    pipe.set_progress_bar_config(disable=True)
    encoder = pipe.text_encoder
    require(not encoder.training and encoder.device.type == "cpu" and
            encoder.dtype == torch.float32, "expected CPU eval FP32")
    report = dict(torch=torch.__version__, diffusers=diffusers.__version__,
                  transformers=transformers.__version__, threads=torch.get_num_threads(),
                  attention=encoder.config._attn_implementation, training=encoder.training,
                  dtype=str(encoder.dtype), order=order, hash_seed=os.getenv("PYTHONHASHSEED"),
                  inv_freq=encoder.rotary_emb.inv_freq.tolist(), runs=[])
    for i, case in enumerate(cases):
        path = output / f"{i}.safetensors"
        row = inspect_case(pipe, root, case, path)
        if i:
            a, b = [load_file(f)["prefix"] for f in (output / "0.safetensors", path)]
            mismatch = (a != b).flatten(1).any(1).nonzero().flatten().tolist()
            row["first_different_prefix_state"] = mismatch[0] if mismatch else None
        report["runs"].append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=int, choices=range(len(CASES)))
    run(**vars(parser.parse_args()))
