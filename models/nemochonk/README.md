# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/634c17653d11eaedd88b314d/9OgyfKstSZtbmsmuG8MbU.png" alt="Mistral AI" width="20" height="20" align="absmiddle"> NemoChonk Nano 95B-A7B

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-IQ2_XXS** | 26.76 GB | **67.1 (1.2×)** | **79.1 (1.4×)** ¹ | **616 (1.2×)** | 0.002725 |

Ruby 2.2.5, one MI50 at 150 W. ¹ With the separate MTP head file (3.53 GB), average of six tasks of up to 400 tokens. Brackets compare with upstream llama.cpp (80d05b1) on the same card and file: 55.1 tok/s decode without MTP and 501 prefill.

Thanks to @akashskypatel for the [engine](https://github.com/G0ldd1/ruby-gfx906/pull/112).

## Run it

Download `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` and `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` from
[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) into one folder. Check the model's licence there first.

```bash
build/bin/g9-server ./NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf --host 127.0.0.1 --port 8080 --ctx 32768 --mtp auto
```

`--mtp auto` finds the head beside the model. `--mtp-file none` leaves it out, which frees about 4 GB for a longer context. The model's authors suggest `temperature` 1.0 and `min_p` 0.005.

## What works

- Chat, thinking, tool calls and JSON schemas, through every API Ruby has.
- The next turn of a chat reads only what is new.
- One request runs at a time. Others wait their turn.

## Limits

- One 32 GB card. A 16 GB card is too small, and it can't be split over two cards.
- Text only: a picture is refused with an error.
- Long prompts take a while: 5,115 tokens took 9.4 s to read (20.1 s in 2.2.4). The next turn reads only what is new.
- F16 KV cache and one slot. `--kv` and `--slots` have no other choice here.
- A reply can be worded differently when the chat goes on from the kept state than when the whole chat is read again. Large and small prompt batches round differently on this file.
- It always thinks: the model has no setting without it. `reasoning_effort: "low"` keeps it shorter.
- Only UD-IQ2_XXS is tested. The larger files don't fit on one card.

[`ruby plan`](../../docs/planning.md) and `g9-info MODEL.gguf --fit` show the context that fits before you load it.
