# Qwen4-35B-A3B long context (QSA selection and host-RAM KV)

Qwen4's attention layers use QSA. An indexer scores every 4-token block of the past, and each query attends only to its top 2048 tokens (512 blocks) plus its own unfinished block. Up to 2051 tokens this covers the whole past, so the result is the same as dense attention.

Ruby implements the same selection. Two paths share it and the attention kernel:

- **In VRAM** (default): K/V for every token are in VRAM. Fits up to about 405K tokens with f16 KV on 32 GB.
- **Host KV** (`G9_KV_HOST=1`):
  - Pinned host RAM holds the full K/V and the raw indexer keys.
  - VRAM keeps the indexer, a ring of the newest rows, and a cache of selected blocks (8192 blocks per layer).
  - Missing blocks are read from host RAM zero-copy.
  - Output is identical to the in-VRAM path because the attention kernel reads the same rows in the same order.

## Gates (GPU 0, MI50 32 GB, 190 W cap, Qwen4-35B-A3B UD-Q4_K_XL)

- **Greedy text:** host == VRAM, measured on:
  - the short prompt;
  - a 7069-token needle prompt;
  - a 30836-token prompt;
  - the 32K, 64K, 128K and 262K runs below, for both MTP 0 and MTP 1.

  MTP 1 text == MTP 0 text in every case.
- **Needle recall:** the needle in a 7069-token prompt was found by the VRAM, host and dense paths.
- **`g9-gen --check-n --mtp 1`:** 0 columns differ. Checked on a short prompt (0/131) and on a 3916-column prompt (both VRAM and host).
- **KLD:** 16 chunks against `kld/qwen4-ud-q4kxl-long16.kldbase`, the same as main:
  - decode: 0.016548, top-p same 94.804 %;
  - prefill: 0.016260, top-p same 94.804 %.
- **v1.0 models:** greedy text is identical to main on all 7 v1.0 model files. The v1.0 UD check-n --mtp 1 passes (0/2113).
- **Short-context cost:** past 2051 tokens of context the indexer now runs every token.
  - At ctx 4096 (interleaved ×3, median):
    - MTP 0: 126.8 → 125.5 tok/s;
    - MTP 1: 160.8 → 159.1 tok/s.
  - At ctx 2048 (QSA off) both builds are the same speed.

## Speed (measured, single runs, 128 greedy tokens after the prompt)

| Prompt tokens | Path | Prefill (tok/s) | Prefill time | Decode MTP 0 (tok/s) | Decode MTP 1 (tok/s) |
|---|---|---|---|---|---|
| 32,768 | VRAM | 1205 | 27 s | 115.1 | 149.2 |
| 32,768 | host | 1254 | 26 s | 110.2 (−4.3 %) | 143.2 (−4.0 %) |
| 65,536 | VRAM | 943 | 70 s | 109.6 | 120.5 |
| 65,536 | host | 1130 | 58 s | 104.0 (−5.1 %) | 116.5 (−3.3 %) |
| 131,072 | VRAM | 957 | 137 s | 99.9 | 132.9 |
| 131,072 | host | 1031 | 127 s | 96.4 (−3.5 %) | 126.7 (−4.7 %) |
| 262,144 | VRAM | 980 | 268 s | 90.6 | 119.6 |
| 262,144 | host | 917 | 286 s | 88.5 (−2.3 %) | 113.8 (−4.8 %) |
| 1,048,000 | host | 590 | 29.6 min | 57.8 | – |

Notes:
- The prefill column uses the MTP 0 run, except the 32K VRAM row, which uses the MTP 1 run because the first MTP 0 run included a cold load (719 tok/s).
- Single-run prefill varies by about ±5 %.
- Host RAM used: 0.8 GB at 32K, 6.0 GB at 262K, 24.2 GB at 1M (MTP 0). VRAM use with host KV stays at about 26 GB at any length. On top of that, the per-layer embeddings use 11.5 GB of system RAM in both modes (15.4 GB for UD-Q5_K_XL), so 1M needs about 36 GB of system RAM in all.
- The VRAM path cannot fit 1M. Main could not load `--ctx 1048576`.

**Profile** (rocprofv3, 32K prompt, 96 decoded tokens): the host path adds two kernels a layer.
- `k_kvh_fill`: 94 µs a token.
- `k_kvh_prep`: 71 µs a token.
- Together they are 1.7 % of decode kernel time (8.8 ms a token). Wall time in the profile was −2.7 %.

For reference, the Reddit post's numbers on an RTX 3090:
- 32K: −3 %;
- 64K: −4 %;
- 262K: 272 s prefill, then 86 tok/s;
- 983K: 31.6 min prefill, then 55 tok/s.

## Use

```
G9_ENV="-e G9_KV_HOST=1" scripts/run.sh build/bin/g9-gen MODEL.gguf -f prompt.txt --ctx 1048576
```

Through the server (Docker), set the context and `G9_KV_HOST`:

```bash
docker run ... --ulimit memlock=-1 -e G9_RSPLIT=0,1 -e MODEL=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -e CTX=196608 -e G9_KV_HOST=1 ghcr.io/vega-bench/ruby-gfx900:latest
```

Checked on the server (UD-Q4_K_XL, MTP 1, one MI50 32 GB): a code at the start of an 86K-token prompt is found
with the KV cache in VRAM and in host RAM (the same reply), and with host KV at 482K and 796K tokens (prompts take
12 and 25 minutes). In a chat, a follow-up turn reuses everything before it: at 482K tokens it began answering in
1 s, against 12 minutes for the same conversation sent to a fresh server.

**Pinned memory:** the host KV is pinned, and all cards and programs share one pool of pinned memory, about half of the RAM.
What does not fit is pinned by the server itself, which Docker only allows with `--ulimit memlock=-1`: add it to `docker run`.
Without it that part stays movable (the log says how much): when Linux moves such pages the driver stops the GPU and replies can
pause for seconds. A smaller context or fewer slots keeps it all in the pool.

Variables: `G9_KV_HOST`, `G9_KV_SLOTS`, `G9_QSA`, `G9_QSA_QG` (see [env.md](env.md)).
