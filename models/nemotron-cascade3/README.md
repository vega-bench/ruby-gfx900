# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/65df9200dc3292a8983e5017/Vs5FPVCH-VZBipV3qKTuy.png" alt="NVIDIA" width="20" height="20" align="absmiddle"> Nemotron-Labs-Cascade-3 30B-A3B

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_NL** | 18.49 GB | **130 (1.2×)** | No head | **612 (0.6×)** | 0.007783 |

Ruby 2.2.4, one MI50 at 150 W. Brackets compare with upstream llama.cpp (15dd330) on the same card and file: 111 tok/s decode and 1,075 prefill.

Thanks to @akashskypatel for the [engine](https://github.com/G0ldd1/ruby-gfx906/pull/111).

## Run it

Download `Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf` from
[Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF). Check the model's licence there first.

```bash
build/bin/g9-server ./Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL.gguf --host 127.0.0.1 --port 8080 --ctx 32768
```

## What works

- Chat, thinking, tool calls and JSON schemas, through every API Ruby has.
- The next turn of a chat reads only what is new.
- One request runs at a time. Others wait their turn.

## Limits

- One 32 GB card. A 16 GB card is too small, and it can't be split over two cards.
- Text only: a picture is refused with an error.
- llama.cpp reads prompts faster: 1,075 tok/s against 612 on 512 tokens.
- Long prompts take a while: 5,500 tokens took 11 s to read, 16,400 took 46 s and 32,750 took 152 s. The next turn reads only what is new.
- F16 KV cache and one slot. `--kv` and `--slots` have no other choice here.
- **Leave thinking on for tools.** With thinking on, all 113 single tool requests worked. With it off, 84 of 131 answered in text instead of calling the tool. In 10 of 15 longer tasks with thinking on, the model was still calling tools after ten turns.
- Only IQ4_NL is tested. Ruby also reads Q4_0, Q4_1, IQ4_XS, Q2_K, Q3_K, IQ2 and IQ3 weights in this model.
- It has no MTP head.

[`ruby plan`](../../docs/planning.md) and `g9-info MODEL.gguf --fit` show the context that fits before you load it.
