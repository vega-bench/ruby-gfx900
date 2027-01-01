# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/65df9200dc3292a8983e5017/Vs5FPVCH-VZBipV3qKTuy.png" alt="NVIDIA" width="20" height="20" align="absmiddle"> Nemotron-Labs-Cascade-3 30B-A3B

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **IQ4_NL** | 18.49 GB | **129 (1.2×)** | No head | **1,039 (1.0×)** | 0.008871 |

Ruby 2.2.5, one MI50 at 150 W. Brackets compare with upstream llama.cpp (15dd330) on the same card and file: 111 tok/s decode and 1,075 prefill.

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
- Long prompts: 4,700 tokens took 3.7 s to read, 13,800 took 12 s and 29,500 took 30 s, and the model then wrote at 128, 123 and 115 tok/s. Measured by slvragon for [#147](https://github.com/G0ldd1/ruby-gfx906/pull/147), on 2.2.4 with that change. The next turn reads only what is new.
- A reply can be worded differently when a chat goes on from the kept state than when all of it is read again. [`G9_CASCADE_GEMM=0`](../../docs/env.md#nemochonk-and-nemotron-cascade-3) reads every prompt bit for bit as the model writes, but slower.
- F16 KV cache and one slot. `--kv` and `--slots` have no other choice here.
- **Leave thinking on for tools.** With thinking on, all 113 single tool requests worked. With it off, 84 of 131 answered in text instead of calling the tool. llama.cpp does the same: on ten kinds of request with thinking off it called the tool 40 of 140 times, Ruby 38. In 10 of 15 longer tasks with thinking on, the model was still calling tools after ten turns.
- Only IQ4_NL is tested. Ruby also reads Q4_0, Q4_1, IQ4_XS, Q2_K, Q3_K, IQ2 and IQ3 weights in this model.
- It has no MTP head. Where a reply repeats a stretch of the chat (a file being edited, a tool result), Ruby drafts from that text and checks
  up to 8 tokens a pass: the rewrite prompt of `bench/bench6.py` goes from 128 to 306 tok/s, measured by slvragon for [#148](https://github.com/G0ldd1/ruby-gfx906/pull/148). Replies made of new text gain nothing.

[`ruby plan`](../../docs/planning.md) and `g9-info MODEL.gguf --fit` show the context that fits before you load it.
