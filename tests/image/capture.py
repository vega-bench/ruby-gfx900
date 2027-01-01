"""Development-only Diffusers reference capture. Requires local files and explicit execution."""
import argparse
import json
import os
import math
from pathlib import Path

PROMPTS = (
    "A red ceramic mug on a pale wooden table",
    "A blue cube to the left of a yellow sphere, both on a white shelf",
    "A square green sign reading OPEN in white letters on a brick wall",
)
CASES = [(i, prompt, seed) for i, prompt in enumerate(PROMPTS) for seed in (17, 42)]


def validate_schedule(meta):
    times, sigmas = meta['timesteps'], meta['sigmas']
    if (not times or len(times) != meta['steps'] or len(sigmas) != len(times) + 1
            or sigmas[-1] != 0 or not all(math.isfinite(x) for x in times + sigmas)
            or any(abs(t - 1000*s) > 1e-4 for t, s in zip(times, sigmas))):
        raise ValueError('invalid scheduler trace')
    active = len(times) - int(sigmas[-2] == 0)
    if (not active or any(sigmas[i] <= sigmas[i+1] for i in range(active))
            or meta['forwards'] not in (active, len(times))):
        raise ValueError('invalid forward count or intervals')


def capture(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import diffusers
    import transformers
    from safetensors.torch import save_file

    if diffusers.__version__ != "0.37.0":
        raise ValueError("expected diffusers 0.37.0")
    z = args.family == "z"
    pipeline = diffusers.ZImagePipeline if z else diffusers.Flux2KleinPipeline
    pipe = pipeline.from_pretrained(str(args.model.resolve(strict=True)), local_files_only=True,
                                    torch_dtype=torch.float32, use_safetensors=True)
    pipe.set_progress_bar_config(disable=True)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    step = 0

    def save(name, tensor):
        if isinstance(tensor, (list, tuple)):
            tensor = tensor[0]
        value = tensor.detach().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(name)
        save_file({"value": value}, str(args.output / (name + ".safetensors")))

    def encoder(module, inputs, kw):
        ids = kw["input_ids"] if "input_ids" in kw else inputs[0]
        prompt_tokens = dict(input_ids=ids[0].tolist(), attention_mask=kw["attention_mask"][0].long().tolist())
        (args.output / "tokens.json").write_text(json.dumps(prompt_tokens))
        for key in ("input_ids", "attention_mask"):
            if kw.get(key) is not None:
                save(key, kw[key])
        if "input_ids" not in kw and inputs:
            save("input_ids", inputs[0])

    def before(module, inputs, kw):
        if step == 0:
            save("initial", inputs[0] if inputs else kw["hidden_states"])
            save("conditioning", inputs[2] if len(inputs)>2 else kw["encoder_hidden_states"])

    def after(module, inputs, output):
        nonlocal step
        save("prediction-%02d" % step, output[0])
        step += 1

    def callback(pipeline, i, t, kw):
        save("latent-%02d" % i, kw["latents"])
        return kw

    pipe.text_encoder.register_forward_pre_hook(encoder, with_kwargs=True)
    pipe.transformer.register_forward_pre_hook(before, with_kwargs=True)
    pipe.transformer.register_forward_hook(after)
    blocks = pipe.transformer.layers if z else pipe.transformer.transformer_blocks

    def block(module, inputs, output):
        if step == 0:
            save("first-block", output if z else output[1])

    blocks[0].register_forward_hook(block)
    i, prompt, seed = CASES[args.case]
    steps = 9 if z else 4
    with torch.inference_mode():
        result = pipe(prompt=prompt, width=512, height=512, num_inference_steps=steps,
                      guidance_scale=0.0 if z else 1.0, generator=torch.Generator().manual_seed(seed),
                      callback_on_step_end=callback, output_type="pt")
    save("pixels", result.images)
    missing = [k for k in ("initial", "conditioning", "input_ids", "attention_mask", "first-block")
               if not (args.output / (k+".safetensors")).exists()]
    if missing:
        raise RuntimeError("missing trace fields " + str(missing))
    meta = dict(family=args.family, case=args.case, prompt=prompt, seed=seed,
                revision=args.revision, steps=steps, forwards=step, torch=torch.__version__,
                diffusers=diffusers.__version__, transformers=transformers.__version__,
                sigmas=pipe.scheduler.sigmas.tolist(), timesteps=pipe.scheduler.timesteps.tolist())
    validate_schedule(meta)
    for index in range(step):
        for kind in ('prediction', 'latent'):
            name = '%s-%02d.safetensors' % (kind, index)
            if not (args.output / name).is_file():
                raise RuntimeError('missing trace field ' + name)
    (args.output / "complete.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--family", choices=["z", "klein"])
    parser.add_argument("--case", type=int, choices=range(len(CASES)))
    parser.add_argument("--revision")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.list:
        print(json.dumps(CASES))
    elif None in vars(args).values():
        parser.error("pass every capture option or --list")
    else:
        capture(args)
