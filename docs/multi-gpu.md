# Several GPUs

Ruby can split one model over 2 to 8 cards in three ways, put a whole copy on each card
([`--cards 0,1`](#the-whole-model-on-each-card---cards-opt-in)), or do both: a split copy on each group of cards
([`--cards '0,1;2,3'`](#a-split-model-on-each-group-of-cards---cards-0123)).
All are switched on with an environment variable; with Docker, pass it with `-e` (the container sees every card by default).

- Two cards: the table and the sections below. Every measured figure on this page is from one or two cards.
- [3 to 8 cards](#3-to-8-cards): which mode to use, with commands, and [what the machine needs](#hardware-for-3-to-8-cards).

| | Layer split (`G9_SPLIT`) | Row split (`G9_RSPLIT`) | Tensor split (`G9_TSPLIT`) |
|---|---|---|---|
| How | Card A holds the first layers, card B the rest and head | Both cards split routed experts, heads, KV, and output projections | Every layer is cut in half across both cards |
| Models | Qwen3.8-27B, Qwen4-35B-A3B | **Qwen4-35B-A3B** (primary dual-MI25 mode) | **Muse Glimmer 1.5 30B**, **Qwen3.8-27B** |
| Replies | Byte-identical to one card | Bit-identical to solo across 1–4 slots (`G9_RS_KO=0` matches 1-card) | KLD within release bound; graphs bit-identical |
| Two 16 GB cards | Works (`G9_SPLIT=1,0`) | **Recommended for Qwen4** (`G9_RSPLIT=0,1 G9_KV_HOST=1`, 196K ctx) | **Recommended for Glimmer 1.5 & Qwen3.8-27B** (`G9_TSPLIT=0,1`) |
| Separate drafter | `--mtp-file` | `--mtp-file` and `--dflash` | `--dflash-file` (Muse Glimmer 1.5); built-in MTP (Qwen3.8-27B) |
| Check fit first | `G9_SPLIT=1,0 g9-info MODEL --fit gpu` | `G9_RSPLIT=0,1 G9_KV_HOST=1 g9-info MODEL --fit gpu` | `G9_TSPLIT=0,1 g9-info MODEL --fit gpu` |

## Layer split

```
docker run ... -e G9_SPLIT=1,0 ...          # card 1 holds the first layers, card 0 the rest; Ruby picks where to cut
docker run ... -e G9_SPLIT=1,0:22 ...       # or say where: layers 0-21 on card 1
```

- `G9_SPLIT=far,home[:K]`: `home` holds the output head and the layers from `K` on. Without `K`, Ruby fits the cut to
  the free memory of both cards. More cards: `G9_SPLIT=0,1,2[:c1,c2]`, see [3 to 8 cards](#3-to-8-cards).
- `G9_VRAM_LIMIT_GB=16` caps every card at 16 GB (to plan for, or test, 16 GB cards on bigger ones).
- With two or more requests at once, both cards work at the same time (two groups of requests in flight);
  `G9_SPLIT_PIPE=0` turns that off. Prefill of long prompts also keeps both cards busy.
- No peer-to-peer copies between the cards: state goes through host memory, so it works on boards where one card has a
  small (16 GB) BAR.

Measured on two MI50 32 GB, 2026-12-09, same session, cool cards, current power cap. Qwen4-35B-A3B UD-Q4_K_XL:

| | One card | Layer split |
|---|---|---|
| Prefill, 4,096 tokens | 1,574 tok/s | 2,320 tok/s |
| Decode, one chat, MTP 1 | 151.6 tok/s | 144.2 tok/s |
| Server, 8 requests at once (total) | 276 tok/s | 423 tok/s |

Qwen3.8-27B UD-IQ3_XXS:

| | One card | Layer split | Tensor split |
|---|---|---|---|
| Prefill, 4,096 tokens | 347 tok/s | 504 tok/s | 446 tok/s |
| Decode, one chat, MTP 1 | 55.7 tok/s | 57.2 tok/s | 74.7 tok/s |
| Decode, one chat, no MTP | 39.7 tok/s | 39.0 tok/s | 57.1 tok/s |
| Server, 4 requests at once (total) | 91.7 tok/s | 101.6 tok/s | 105.7 tok/s |

A single chat does not get faster: each token still passes every layer one after the other. The split pays off for
long prompts, for several chats at once and for models or contexts that do not fit one card.

## The whole model on each card (`--cards`, opt-in)

```
docker run ... -e G9_CARDS=0,1 ...          # or --cards 0,1 on g9-server
```

Each card holds the whole model and half of the slots (`--slots 8`: 4 a card), so requests on different cards do not slow
each other down. A request runs on one card from start to end, and its reply is that card's reply. The server sends it
where it is expected to finish first: a chat stays on the card that still holds its last turn, unless that card is busy
enough that reading the prompt again on the other one is faster (`G9_CARDS_SHARE`).

- The model and the context have to fit one card: for two 16 GB cards, or a model over 32 GB, use the layer split.
- One chat alone runs at one card's speed, and so does reading one long prompt (the layer split reads it faster).
- Qwen3.8-27B and Qwen4-35B-A3B; only Qwen4 has been tested. Not together with `G9_SPLIT`, `G9_TSPLIT` or `G9_RSPLIT`: the
  server refuses to start.

## A split model on each group of cards (`--cards '0,1;2,3'`)

```bash
g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --cards '0,1;2,3' --slots 4      # two dual-card replicas, 2 slots each
docker run ... -e 'G9_CARDS=0,1;2,3' -e SLOTS=4 ...                                      # the same
```

A semicolon separates the replicas, a comma the cards of one. Quote the list: an unquoted `;` ends a shell command. Each group
runs the model split over its cards, and the server shares requests out over the groups as it does over single cards.

| Model | Split in a group | Slots a replica |
|---|---|---|
| Qwen4-35B-A3B | row split (`G9_RSPLIT`) | `--slots` / replicas, rounded up |
| NemoChonk-Nano-95B | `G9_RSPLIT` | 1 |
| Muse Glimmer 1.5 30B | tensor split (`G9_TSPLIT`) | `--slots` / replicas, rounded up |
| Qwen3.8-27B | tensor split (`G9_TSPLIT`) | `--slots` / replicas, rounded up, at most 4 |

- The server sets the split variable for each group itself. One you set too is not used, and the log says so. Everything
  else (`G9_KV_HOST`, `G9_RS_P2P`, ...) applies to every replica.
- Replicas load one after the other, and all get the context that the tightest group has room for.
- **Host RAM adds up:** each replica pins its own host KV (`G9_KV_HOST=1`), its own experts outside VRAM (NemoChonk,
  `G9_EXP_CACHE`) and its own checkpoints (`G9_CKPT_HOST_MB`, 4 GiB).
- A group of one card is a whole model on that card (`'0,1;2'`), except for Muse Glimmer, which needs two or more in every group.
  For the others a group's size follows the rules under [3 to 8 cards](#3-to-8-cards).
- Muse Glimmer's `--mmproj`: one vision encoder for all replicas, on the first group.
- Inkling and Flint run on the first card of the list only.
- The log at start names each replica's cards and the VRAM in use on every card. `GET /v1/models` lists the replicas in
  `data[0].meta.replicas` (`{"id": 1, "cards": [2, 3], "split": "row split", "slots": 2}`), and each entry of `GET /slots` has
  its `replica` and `cards`.

One replica over all cards or several smaller ones? One wide split is for a model or context that does not fit fewer cards.
Replicas are for several chats at once: they exchange nothing with each other.

## 3 to 8 cards

**These modes have not been measured on 3 or more cards yet.** Check the fit first (`... g9-info MODEL.gguf --fit gpu`
prints a line a card), then compare speed with two cards on your own rig: every added card also adds exchanges.

| Split | Cards | Models |
|---|---|---|
| Layer split `G9_SPLIT=0,1,2` | 2 to 8, any count, uneven sizes | Qwen3.8-27B, Qwen4-35B-A3B |
| Tensor split `G9_TSPLIT=0,1,2,3` | 2, 4 or 8 (the heads and widths must divide) | Muse Glimmer 1.5, Qwen3.8-27B |
| Row split `G9_RSPLIT=0,1,2,3` | 2, 4 or 8 (the head counts must divide) | Qwen4-35B-A3B |
| `G9_RSPLIT=0,1,2,3` | 1, 2, 4 or 8 | NemoChonk-Nano-95B |
| Replicas `--cards '0,1;2,3'` | up to 8 in all | all of the above |

In the row and tensor split every card holds an equal share, so the card with the least free memory decides the context. Only
the layer split fits uneven cards.

### 4 × MI25 (64 GiB HBM2)

```bash
# NemoChonk-Nano-95B with every expert in HBM2 and none read over PCIe
G9_RSPLIT=0,1,2,3 G9_KV=rotor4 g9-server NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --ctx 65536 \
  --mtp-file mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

# Muse Glimmer 1.5 30B, a quarter of every layer a card
G9_TSPLIT=0,1,2,3 g9-server Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --dflash-file dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf

# Qwen3.8-27B (built-in MTP, at most 4 slots)
G9_TSPLIT=0,1,2,3 g9-server Qwen3.8-27B-UD-Q6_K.gguf --mtp auto

# Qwen4-35B-A3B for several chats or agents: two dual-MI25 replicas
G9_KV_HOST=1 g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --cards '0,1;2,3' --slots 8
```

- **NemoChonk:** the file is 53.4 GB, so on two cards part of the experts stay in pinned host RAM (GTT). Four cards have the
  room for all of them, if the context leaves it. The `fit: experts at --ctx N` line says so before the load: you want
  `100.0%` and `0.00 GiB pinned host memory (GTT)`. If it shows less, lower `--ctx` or use `G9_KV=rotor4` (the smallest KV cache).
- **Qwen4:** two cards already hold UD-Q4_K_XL, so two replicas are the first thing to try for many requests at once.

### 3 × MI25, or 16 GB and 8 GB cards together

```bash
G9_SPLIT=0,1,2 g9-server Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf          # Ruby picks the cuts
G9_SPLIT=0,1,2:15,30 g9-server ...                                             # layers 0-14, 15-29, 30 to the last
G9_SPLIT=0,1,2 g9-info MODEL.gguf --fit gpu                                    # what each card would hold
```

- Without cuts, Ruby places them by the free memory of each card, so an 8 GB card gets fewer layers than a 16 GB one. The log
  prints the choice (`fit: layer split: cuts = ...`).
- The **last** card of the list is home: it also holds the output head and the MTP block. Put a 16 GB card there.
- Three cards need the layer split: the other two take 2, 4 or 8.
- Replies are those of one card, and only the activations at each cut cross the bus: the mode for x1 / x4 risers.
- With 16 + 16 + 8 GB, a row or tensor split over the two 16 GB cards alone is worth comparing.

### 8 × MI25 (128 GiB HBM2)

```bash
G9_RSPLIT=0,1,2,3,4,5,6,7 g9-server NemoChonk-Nano-95B-....gguf --ctx 131072                 # one model over all cards
G9_SPLIT=0,1,2,3,4,5,6,7 g9-server Qwen4-35B-A3B-....gguf --slots 8                          # layer split over all cards
G9_KV_HOST=1 g9-server Qwen4-35B-A3B-....gguf --cards '0,1;2,3;4,5;6,7' --slots 16           # four dual-card replicas
g9-server NemoChonk-Nano-95B-....gguf --cards '0,1,2,3;4,5,6,7'                              # two four-card replicas
```

For serving, start with the replicas. An eight-way row or tensor split does three exchanges for each cross-card sum where two
cards do one, so expect less from it than from eight times the memory bandwidth.

### Hardware for 3 to 8 cards

- **BIOS:** turn on *Above 4G Decoding* (and *Resizable BAR* where there is one). Each 16 GiB card with a full BAR needs 16 GiB of
  MMIO address space: 64 GiB for four, 128 GiB for eight, and boards align the window, so give it more where the BIOS has an
  MMIO size setting. Cards missing from `lspci`, or `BAR ...: no space` in `dmesg`, mean that the window is too small.
  `lspci -vv -s <BDF> | grep 'size='` shows the BAR each card got. The [MI25 kit](../mi25-kit/README.md) covers the 16 GiB BAR.
- **PCIe paths:** with more than two cards each pair is checked on its own (`CommN`). A pair whose cards reach each other's VRAM
  exchanges over P2P; a pair that cannot (across CPU sockets, behind some bridges, a small BAR) goes through pinned host memory
  while the others keep P2P. The log counts them: `CommN: 4 ranks, ... N of M mailboxes in the reader's VRAM`.
- **Slow or marginal links are not detected.** A pair on an OCuLink or x4 riser link that reports P2P gets P2P. If that is slow or unstable,
  set `G9_RS_P2P=0` (host memory for every pair), or use the layer split; see
  [troubleshooting](troubleshooting.md#smu-mailbox-failure--ring-timeout-on-multi-gpu-prefill-oculink-risers-x4-links).
- **Two sockets:** keep each replica's cards on one socket (`rocm-smi --showtopo`), as in `--cards '0,1;2,3'` with 0 and 1 on the first.
- **Power:** cap each card at 150 to 200 W. Four cards at 250 W are 1 kW before the CPU, and in a split all of them peak
  together; check the PSU and each power cable for the total. MI25s are passive: each needs its own ducted airflow.
- **Host RAM:** see the replicas' pinned memory above, and leave the page cache room for the model file.
- **Testing without the cards:** `G9_ALLOW_DUP_DEVS=1` lets a list name a card more than once ([env.md](env.md#two-gpus)). It
  shows that a split works, not how fast it is.

## Row split (`G9_RSPLIT`, recommended for Qwen4-35B-A3B on dual 16 GiB `gfx900`)

```bash
docker run ... -e G9_RSPLIT=0,1 -e G9_KV_HOST=1 ...   # Qwen4-35B-A3B: both cards work on every token
```

Both cards run every layer together. Each card holds half the attention and GDN heads (and half the KV rows, host-KV ring/cache, and GDN state), half of each routed expert, and half of `attn_output` / `ssm_out` (`G9_RS_KO`, default on for MoE). On dual 16 GiB MI25s with 16 GiB ReBAR, symmetric P2P (`G9_RS_P2P=2`, default) writes partial sums directly into the peer's uncached VRAM; on OCuLink/x4 links or asymmetric BAR setups, pass `G9_RS_P2P=0` to route through pinned host memory.

- Works with the separate 12-07 MTP head (`--mtp-file`), `--dflash`, `G9_KV_HOST=1` (196K+ ctx), and 1–4 concurrent slots (`238–239 tok/s` aggregate with host-KV, `220–228 tok/s` with `q8_0` KV + MTP, bit-identical to solo replies).
- Check exact per-card room with `G9_RSPLIT=0,1 G9_KV_HOST=1 g9-info MODEL.gguf --fit gpu --mtp-file MTP.gguf --slots N`.
- Not together with `G9_SPLIT`, `G9_TSPLIT` or a `--cards` list of single cards. Several row-split copies: [`--cards '0,1;2,3'`](#a-split-model-on-each-group-of-cards---cards-0123).

## Tensor split (`G9_TSPLIT`, Muse Glimmer 1.5 30B & Qwen3.8-27B)

```bash
docker run ... -e G9_TSPLIT=0,1 ...                   # Muse Glimmer 1.5 30B (+ --dflash-file / --mmproj) or Qwen3.8-27B
```

Each card holds half of every layer (`glimmer_ts_slice` / `ts_slice`) and exchanges partial outputs via symmetric P2P (`G9_RS_P2P=2` default; `G9_RS_P2P=0` for host-memory fallback):

- **Muse Glimmer 1.5 30B (`UD-Q4_K_XL`):** fits comfortably on dual 16 GiB cards (`~7.5 GiB` weights/card, up to 1M training context checked by `G9_TSPLIT=0,1 g9-info MODEL.gguf --fit gpu --dflash-file DFLASH.gguf`), with tensor-split **DFlash-2** (`--dflash-file`), default-on HIP decode & draft graphs (`G9_GL_GRAPH=1`, `G9_DFL_GRAPH=1`), sliding-window ring + server checkpoints (`--sys-checkpoint`, `--edit-checkpoint`, `--chat-resume`), and **GPU ViT-G/14 vision** (`--mmproj`, `G9_VISION_GPU=1`).
- **Qwen3.8-27B (`UD-Q6_K`):** fits dual 16 GiB cards with up to `~103K` f16 KV or `~194K` `q8_0` KV (`G9_TSPLIT=0,1 g9-info MODEL.gguf --fit gpu`). Wave 12 adds grouped FP16 prefill (`G9_GEMM_KCG=1`, `315–324 tok/s` `pp2048`), auto-on packed FP16 MTP matvecs (`G9_MV_PK16`, `41–42 tok/s` `--mtp auto`), symmetric P2P (`+1.4%`), opt-in FlashAttention-2 prefill (`G9_PF_FA2=1`), and opt-in decode graphs (`G9_27B_GRAPH=1`).

**Not on Qwen4 in 2.0.** Ruby refuses `G9_TSPLIT` with Qwen4-35B-A3B. With two or more slots its replies differed from
solo replies (and with eight, requests failed), and with one slot it was slower than one card (MTP 1: 146.5 vs
151.6 tok/s), since Qwen4 reads only about 3 B parameters a token and the extra synchronisation outweighs the halved
reads. Use the layer split for Qwen4; what's planned is in [known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24).

**16 GB cards:** use the layer split. It is the mode the release gate checks on two cards capped at 16 GB, its replies
match one card, and it fits Qwen4 UD-Q4_K_XL on two 16 GB cards. The tensor split is not available for Qwen4 and
has not been tested with 16 GB limits.

**PCIe link:** the layer split passes only a small activation between the cards at the cut, so a slower link barely
matters. A user report on 2 × Radeon Pro VII 16 GB at PCIe 3.0 x8 each (150 W) measured Qwen4-35B-A3B prefill at
2,116–2,141 tok/s on a 21k-token prompt, in the same range as PCIe 4.0 x16. Measure prefill with a warm page cache:
the first prompt after the model files were pushed out of RAM is slower (1,348 tok/s in that report).
