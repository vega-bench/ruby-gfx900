# Qwen4-35B-A3B: the separate MTP head

On 2026-12-07 Qwen updated the MTP weights of Qwen4-35B-A3B. GGUF files made before that date carry the old MTP head.
unsloth has since uploaded its UD quants again with the new one. `ruby pull` still fetches the earlier upload, the one Ruby is
measured on. Ruby ships the new head as a separate small file. Put it next to the model and Ruby
drafts with it; the model file itself stays as it is.

| | |
|---|---|
| File | `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` |
| Size | 915,170,816 bytes (873 MiB) |
| sha256 | `da9dd83a653cb3cc92aa60e8dee2feacc6ac3ea6204912f5480c2b093f8ae265` |
| Contents | the MTP block only (`blk.40.*`, 30 tensors): Q8_0 matrices, F32 norms and router, BF16 indexer projections |
| Source | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), commit `e45bb9529f2e` ("Update MTP weights"), the `mtp.*` tensors |
| Licence | Apache-2.0, as the Qwen model |
| Download | [Goldd1/Qwen4-35B-A3B-MTP-GGUF](https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF) |

Every tensor is byte-identical to `blk.40` of ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf`, which llama.cpp's
`convert_hf_to_gguf.py --mtp --outtype q8_0` made from the same commit. That file also carries the 1 GB token
embedding and output matrix, which Ruby takes from the model instead. `scripts/mtp-head.py build` (below) makes the same file, byte
for byte, from Qwen's own safetensors. Check the download with
`sha256sum mtp-Qwen4-35B-A3B-1207-Q8_0.gguf`.

## Use

```bash
cd ~/models    # the folder with Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf and -00002-of-00002.gguf
curl -L -O https://huggingface.co/Goldd1/Qwen4-35B-A3B-MTP-GGUF/resolve/main/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf
```

Nothing else changes: start the container (or `g9-server`) as before. The load log says which head is in use, and
with which settings:

```
g9-server: MTP head: /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf (found next to the model) | depth 4 (auto: the head file's 3, raised), gap 4 (the head file's), draft vocab 65536 (the head file's)
```

- **Auto-pickup.** g9-server and g9-gen look for `mtp-*.gguf` in the model's folder. A file is used when its
  architecture and `n_embd` match the model and it holds the model's MTP block. A file that doesn't match is skipped
  and the log says why. When two files match, neither is loaded: pass `--mtp-file` to choose.
- **`--mtp-file F`** uses F, and wins over auto-pickup. A file that doesn't match the model is refused with an error
  rather than loaded.
- **`--mtp-file none`** turns auto-pickup off; a head built into the model is then used, as before.
- With a separate head in use, the model's built-in head is not loaded.
- The [faster Qwen4 kernels](env.md#faster-qwen4-kernels) stay on with this exact file. With any other separate head they turn off, and the
  log says so.
- Tensor split (`G9_TSPLIT`) doesn't support a separate head yet. Auto-pickup is off there and the log says so.

### Settings the head brings

The file records the settings measured best with it on an MI50 (`ruby.mtp.*` in its metadata). They apply only when
this head is in use; each one can be overridden:

| Setting | From the head | Override |
|---|---|---|
| Draft depth | 3, raised to 4 by Ruby since 2.1.1 (`G9_MV_NC6=0` keeps 3) | `--mtp D` (`MTP=D` in docker), `--mtp 0` turns MTP off |
| Adaptive depth gap | 4: draft k+1 only while draft k's top-1 logit leads its top-2 by at least 4 | `--mtp-gap G`, `G9_MTP_GAP` (0 = always draft to depth D) |
| Draft vocab | 65536: the draft scores the first 65536 token ids only | `--draft-vocab N`, `G9_MTP_VOCAB` (0 = full) |

The docker image passes `--mtp auto`: the head file's depth, else 1 (Qwen4: 2, see below; Qwen3.8-27B: 3, with gap 2). A model's
built-in head keeps the same defaults (depth 1 in docker, Qwen4 2, Qwen3.8-27B 3; `--mtp` off in g9-server and g9-gen unless given). In g9-gen the head's depth
applies to greedy runs (`--temp 0`), since its MTP path is greedy only. g9-server drafts with MTP for sampled
requests too; the gap applies to greedy requests.

MTP stays lossless with the new head: the verify step checks every draft, so the output is what the model picks
without MTP.

## Measured

One MI50, Qwen4-35B-A3B UD-Q4_K_XL. g9-gen with 5 prompts (two chats, code, maths, a long context), 384 greedy tokens
each, 3 rounds; every arm ran in the same job. The card was at a 190 W power cap here, so compare the rows with each
other, not with numbers taken at another cap. They were taken before Ruby raised the depth to 4.

| MTP | tok/s (median of 3) | vs the built-in head | chat / chat / code / maths / long ctx | tokens a cycle |
|---|---|---|---|---|
| off | 124.1 | | 125.5 / 125.5 / 125.9 / 125.8 / 117.9 | 1 |
| built-in (old) head, depth 1 | 156.0 | | 152.0 / 146.6 / 167.3 / 158.0 / 158.0 | 1.85 |
| this head, its defaults (depth 3, gap 4, vocab 65536) | 177.8 | +14.0 % | 163.1 / 153.0 / 214.1 / 183.7 / 186.4 | 2.42 |

- The greedy text was identical to MTP off in all 45 runs with MTP, and `g9-gen --check-n --mtp 1` passes with this
  head.
- g9-server, 384 greedy tokens, median of 2 rounds: code 214.8, chat 151.8, maths 186.2 tok/s with this head, against
  167.9 / 145.9 / 159.1 with the built-in head at depth 1 and 125.7 / 125.9 / 126.0 without MTP. The text was
  identical to MTP off.
- unsloth's own quant of the same new head (Q5_K / Q6_K with an imatrix, 605 MB) measured 173.8 in the same job, with
  the same settings: Q8_0 is at least as fast here, and its bytes can be rebuilt from Qwen's release.
- Most of the gain is on code, maths and long contexts (+16 to +28 %); on chat it is +4 to +7 %.

## Build it yourself

`scripts/mtp-head.py` makes the file from Qwen's weights. It needs Python 3 and numpy, and any Qwen4-35B-A3B GGUF for
the architecture metadata:

```bash
scripts/mtp-head.py build mtp-Qwen4-35B-A3B-1207-Q8_0.gguf --like ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

It downloads only the 31 `mtp.*` tensors (1.6 GiB of BF16: HTTP byte ranges of shards 31 to 33 of 33, at the pinned
commit) into `mtp-head-work/`. Then it converts them as llama.cpp's converter does: the two input projections are
joined into `eh_proj`, the indexer's q/k projection is split, `gate_up_proj` is split into gate and up, each
hyper-connection's down and inject weights are joined, and the norms get +1. Last it quantizes the matrices to Q8_0
with llama.cpp's reference rounding. `scripts/mtp-head.py compare A.gguf B.gguf` compares two heads tensor by tensor,
and `scripts/mtp-head.py strip IN.gguf OUT.gguf` makes a head file from any GGUF that has the MTP block (e.g. a
llama.cpp `--mtp` export).

## Speculation controller (Qwen4)

On Qwen4 at `--mtp 2` (what `--mtp auto` gives there), `src/core/spec_ctl.h` picks the drafts each cycle:

- **Depth.** It starts at 1 and goes to 2 while the running acceptance of the head's first draft is at least 0.85.
  It drops back to 1 below 0.75.
- **Prompt lookup.** When the last 3 or 4 tokens occurred earlier in the prompt or the reply, the tokens that
  followed them are the drafts (up to 4), provided their first token is also the head's draft. While lookup drafts
  are accepted less than 70 % of the time, at most 2 are taken. Under 40 % they are skipped, except one cycle in 8.

The verify step and the accept rule are the same as with fixed MTP. Greedy output is plain decode's, byte for byte.
Sampled output keeps the model's distribution, because every draft is a fixed token.

| Workload (greedy, B=1, 512 tokens) | Depth 1 | Controller |
|---|---|---|
| chat | 140.3 | 140.8 |
| chat, thinking | 144.0 | 143.5 |
| code | 165.2 | 166.7 |
| file edit (returns the file) | 170.1 | 203.4 |
| tool calls | 171.1 | 183.6 |
| proofreading | 170.3 | 216.4 |

Speeds are in tok/s, measured on MI50 Qwen4-35B-A3B UD-Q4_K_XL, same session. `G9_SPEC_ADAPT=0` turns the
controller off. The `G9_NGRAM*` and `G9_SPEC_*` variables in docs/env.md tune it.

A head file that records a depth (`ruby.mtp.depth`, as `scripts/mtp-head.py` writes) turns the controller off: `--mtp auto`
then runs the file's depth, gap and draft vocab as in 2.0. For the 12-07 Qwen4 head (depth 3, gap 4, vocab 65536) those
settings, measured before Ruby raised the depth to 4, beat the controller on code, edits and tool calls. To run the controller with a head file anyway, pass
`--mtp 2 --mtp-gap 0 --draft-vocab 0`.

With no draft vocab fixed (by `--draft-vocab`, `G9_MTP_VOCAB` or a head file), the controller also chooses the
draft vocab. The draft scores token ids below 98304 while fewer than 5 % of the recent tokens are at or above that
id, and the full vocab otherwise; CJK text falls back to the full vocab. Against the full vocab this gives +2 to
+4 % on English chat, code, edits and tool calls, and leaves Chinese unchanged.
