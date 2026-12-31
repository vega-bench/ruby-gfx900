# LoRA adapters

A LoRA adapter is a small file that changes how a model answers, for example one trained for a coding agent. Ruby can add one while it loads the
model, so you don't need a second copy of the weights. It works on Qwen4-35B-A3B and Qwen3.8-27B. No adapter is used unless you name one.

There are two ways. Use one or the other, not both:

| | `--adapter` | `--lora` |
|---|---|---|
| Files | one LoRA GGUF | PEFT folders, `.safetensors` files or LoRA GGUFs |
| How many | 1 | up to 8, added together |
| Cards | one card, a copy on each (`--cards`) or a layer split; Qwen3.8-27B also with the tensor split | one card, without DFlash2 |
| Docker | `-e ADAPTER=file.gguf` | `-e G9_LORA=/models/folder` |

`--lora` is based on [@glock2how](https://github.com/glock2how)'s work in [#96](https://github.com/G0ldd1/ruby-gfx906/pull/96).

## One adapter: `--adapter`

Put the adapter in your models folder, next to the model. Add this to your usual `docker run`:

```bash
-e ADAPTER=my-adapter.gguf
```

Without Docker:

```bash
g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --adapter my-adapter.gguf
```

The log then says which adapter was loaded, with its number of matrices and its rank:

```
adapter: NAME (PATH): N matrices, rank R, ...
```

- `ADAPTER` takes a file name in `/models` or a full path.
- `--adapter-scale 0.5` (Docker: `-e G9_ADAPTER_SCALE=0.5`) adds half of it. The default is 1.
- `--adapter off` loads none, also when `G9_ADAPTER` is set.

### Convert a PEFT adapter

Most adapters on Hugging Face are PEFT folders with an `adapter_config.json`. This makes one GGUF from such a folder. It needs Python with numpy, and runs from a checkout:

```bash
python3 tools/adapter/peft_to_gguf.py ADAPTER_DIR my-adapter.gguf --arch qwen35 --name "My adapter"
```

Use `--arch qwen35` for Qwen3.8-27B and `--arch qwen4exp` for Qwen4-35B-A3B. It takes plain LoRA on the attention and dense feed-forward layers. It
refuses DoRA, rsLoRA, `modules_to_save`, trained biases, and ranks or alphas that differ by layer. If ranks or alphas differ by layer, use `--lora` with the folder itself.

## Several adapters: `--lora`

```bash
g9-server MODEL.gguf --lora ~/adapters/style --lora ~/adapters/tools:0.5
```

- Add `:SCALE` to a path, or write `--lora-scaled PATH SCALE`. Repeat either for more adapters.
- A `.safetensors` file needs its `adapter_config.json` beside it.
- Ranks and alphas that differ by layer work. Trained biases don't.
- In Docker, list them with commas: `-e G9_LORA=/models/style,/models/tools:0.5`. `--lora` on the command line replaces that list.

## With `ruby serve`

Give the adapter to a model as one of its settings. The same file can be recorded twice, with and without it:

```bash
ruby add qwen27b Qwen3.8-27B-UD-IQ3_XXS.gguf
ruby add qwen27b-tools Qwen3.8-27B-UD-IQ3_XXS.gguf --env G9_ADAPTER=/models/my-adapter.gguf
```

Requests then choose with the `model` field. Each entry is a server of its own, so switching between them loads the model again unless both fit.

## Memory and speed

What happens to a weight matrix depends on its type:

| Matrix | With an adapter |
|---|---|
| 8 bits and up (Q8_0, F16, BF16, F32) | The adapter is added into the weights at load. Same size, and no extra work for each token |
| Below 8 bits, Qwen3.8-27B | The matrix stays as it is and the adapter runs beside it, which is extra work for each token |
| Below 8 bits, elsewhere | The matrix becomes Q8_0 and takes more VRAM |

Ruby refuses an adapter that would make the model more than 1 GiB larger. In that case, merge it into the model and make a new GGUF.

## If it doesn't load

| Message | What to do |
|---|---|
| `is for X, the model is Y` | The adapter was made for another architecture |
| `has another shape than the model's` | It was trained for a model of another size |
| `is not a LoRA adapter` | `--adapter` wants a LoRA GGUF. [Convert](#convert-a-peft-adapter) a PEFT folder first, or use `--lora` |
| `would make the model N MB larger` | Use a model file with the adapter merged in |
| `cannot combine --adapter/G9_ADAPTER with --lora/G9_LORA` | Use one of the two |
| `stacked adapters currently require one card without DFlash` | Use `--adapter`, or run on one card without the drafter |

An adapter changes the replies, so the quality figures in the README don't apply with one loaded. A [plugged-in engine](engine-slot.md) isn't used
together with an adapter.
