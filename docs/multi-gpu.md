# Two GPUs

Ruby can run one model across two cards in two ways, or put a whole copy on each ([`--cards`](#the-whole-model-on-each-card---cards-opt-in)).
All are switched on with an environment variable; with Docker, pass it with `-e` (the container sees every card by default).

| | Layer split (`G9_SPLIT`) | Tensor split (`G9_TSPLIT`), opt-in |
|---|---|---|
| How | Card A holds the first layers, card B the rest and the output head | Every layer is cut in half: each card holds half of every matrix |
| Models | Qwen3.8-27B, Qwen4-35B-A3B | Qwen3.8-27B only (not Qwen4 in 2.0, see below) |
| Replies | The same as one card, byte for byte (checked by the release gate) | Not byte-identical to one card (KLD within the release bound) |
| Two 16 GB cards | **Yes: the recommended mode** (Qwen4 UD-Q4_K_XL needs both) | Works, but not recommended (below) |
| Best for | Long prompts and several requests at once | Faster single-chat decode on Qwen3.8-27B |
| Separate MTP head file (`--mtp-file`) | Yes | No (the built-in head works) |
| Slots (`SLOTS`) | As on one card | At most 4 |

## Layer split

```
docker run ... -e G9_SPLIT=1,0 ...          # card 1 holds the first layers, card 0 the rest; Ruby picks where to cut
docker run ... -e G9_SPLIT=1,0:22 ...       # or say where: layers 0-21 on card 1
```

- `G9_SPLIT=far,home[:K]`: `home` holds the output head and the layers from `K` on. Without `K`, Ruby fits the cut to
  the free memory of both cards.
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
- Qwen3.8-27B and Qwen4-35B-A3B; only Qwen4 has been tested. Not together with `G9_SPLIT` or `G9_TSPLIT`.

## Row split (`G9_RSPLIT`, opt-in, Qwen4)

```
docker run ... -e G9_RSPLIT=0,1 ...         # Qwen4-35B-A3B: both cards work on every token
```

Both cards run every layer together. Each matrix is cut by its output rows and each card keeps half of the attention and
GDN heads, so every number is computed on one card with the one-card arithmetic and the halves are exchanged whole. The
two matrices that read whole rows of heads (`attn_output`, `ssm_out`) are cut by columns instead: each card multiplies
its own heads' half and the two partial outputs are summed (`G9_RS_KO`, default for Qwen4: decode +5-6 % on two MI25s,
KLD unchanged within the noise). That is another sum order, so the replies are byte-identical to one card only with
`G9_RS_KO=0`. The small hyper-connection mixers, the router, the shared experts and the MTP block's experts run on both
cards. The exchange goes through host memory, no peer-to-peer copies.

- Qwen4-35B-A3B only; works with the separate MTP head file and with several slots.
- Works with the DFlash2 drafter (`--dflash`) too.
- Not together with `G9_SPLIT`, `G9_TSPLIT` or `--cards`.

## Tensor split (opt-in)

```
docker run ... -e G9_TSPLIT=0,1 ...         # Qwen3.8-27B: half of every layer on card 0, half on card 1
```

Each card reads half of every weight matrix, so a single chat decodes faster on the dense Qwen3.8-27B (UD-IQ3_XXS,
MTP 1: 55.7 tok/s on one card, 74.7 with the tensor split, 1.34x; same session, 2026-12-09). The two halves are added
after every layer, so the replies are not byte-identical to one card; the release checks hold it to the same KLD bound
as one card, MTP equal to plain decode, and concurrent replies equal to solo ones.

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
