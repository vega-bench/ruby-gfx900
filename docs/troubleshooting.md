# Troubleshooting

Each entry gives the symptom (usually the exact message), the cause and the fix. Messages starting with `ruby:` come
from the Docker entrypoint; the others come from `g9-server`, `g9-gen` or `g9-info`.

Not here? Read the [FAQ](faq.md), then ask in [Discussions](https://github.com/vega-bench/ruby-gfx900/discussions)
with the full log and the output of `g9-info` on your model file.

- [The GPU is not found](#the-gpu-is-not-found)
- [Out of memory, or "does not fit"](#out-of-memory-or-does-not-fit)
- [16 GB and 32 GB cards](#16-gb-and-32-gb-cards)
- [Unsupported model, architecture or quant type](#unsupported-model-architecture-or-quant-type)
- [Model file not found: NAS, symlinks, spaces](#model-file-not-found-nas-symlinks-spaces)
- [The server can't be reached](#the-server-cant-be-reached)
- [It is slower than expected](#it-is-slower-than-expected)
- [MTP head files](#mtp-head-files)
- [Garbled output, then an illegal instruction (MI25 / WX 9100)](#garbled-output-then-an-illegal-instruction-mi25--wx-9100)
- [SMU mailbox failure / ring timeout on multi-GPU prefill (OCuLink, risers, x4 links)](#smu-mailbox-failure--ring-timeout-on-multi-gpu-prefill-oculink-risers-x4-links)
- [Request errors](#request-errors)

## The GPU is not found

**`ruby: no /dev/kfd in the container; add --device=/dev/kfd --device=/dev/dri`**

- Cause: `docker run` is missing the device flags, or the host has no `amdgpu` driver loaded (then `/dev/kfd`
  doesn't exist on the host either).
- Fix: add `--device=/dev/kfd --device=/dev/dri`. On the host, `ls /dev/kfd` must succeed. If it doesn't, load the
  driver (`sudo modprobe amdgpu`) or check that your kernel has it.

**A line starting with `HIP error`, for example `hipErrorNoBinaryForGpu`, or no device found**

- Cause, one of:
  - the process can't open the GPU: in Docker the `--group-add` flags are missing; natively your user is not in
    the `video` and `render` groups;
  - the card is not gfx900. `ruby-gfx900`'s GPU code is built for gfx900 (Instinct MI25, Radeon Pro WX 9100, Radeon Vega Frontier Edition, RX Vega 56 / 64);
  - natively: a ROCm version without gfx900 support. Official ROCm 6.4+ dropped gfx900; use ROCm 6.3.4 or the prebuilt GHCR Docker image.
- Fix:
  - Docker: use the full flags from the [README quickstart](../README.md#quickstart-prebuilt-docker--rocm-634):
    `--group-add video --group-add $(getent group render | cut -d: -f3)`. The render group is passed by number
    because its number differs between distributions.
  - Native: `sudo usermod -aG video,render $USER`, then log out and back in. `groups` should list both.
  - Check the card: `rocminfo | grep gfx` (in Docker: `docker run --rm --device=/dev/kfd --device=/dev/dri
    --group-add video --group-add $(getent group render | cut -d: -f3) ghcr.io/vega-bench/ruby-gfx900:latest rocminfo`) should show `gfx900`.
  - Native ROCm without gfx900: use the prebuilt GHCR Docker image (`ghcr.io/vega-bench/ruby-gfx900:latest`), which bundles ROCm 6.3.4 with full gfx900 support.
  - Another AMD GPU in the machine (a display Radeon, or a Ryzen APU's graphics): Ruby runs on GPU 0, which may be that
    one. `rocminfo | grep gfx` lists the GPUs in order; pick the gfx900 card(s) with `-e HIP_VISIBLE_DEVICES=1` (or
    `1,2` for two). Use `G9_RSPLIT=0,1 g9-info MODEL.gguf --fit gpu` (or `G9_TSPLIT=0,1` / `G9_SPLIT=1,0`) to check exact per-card fit before starting `g9-server`.

## Out of memory, or "does not fit"

Ruby checks the model fits before it loads anything (you can also preview single- or two-card fit anytime with `g9-info MODEL.gguf --fit gpu`, passing `G9_RSPLIT=0,1`, `G9_TSPLIT=0,1`, `G9_SPLIT=1,0`, `G9_KV_HOST=1`, `--mtp-file`, `--dflash-file`, or `--slots`), and prints one line with the result:

```
fit: weights 11.9 GB + buffers 3.8 GB + KV 36 KiB a token x 32768 tokens: 16.9 of 17.2 GB free (most that fits: --ctx 38912)
```

**`fit: --ctx N does not fit in X GB free; using --ctx M (the most that fits)`**

- Not an error. You didn't set a context, the default (32768) didn't fit, so Ruby uses the most that fits.

**`--ctx N does not fit: it needs X GB and Y GB is free (of Z GB). The most that fits is --ctx M.`**

- Cause: you asked for more context than fits.
- Fix: use `--ctx M` or less (Docker: `CTX`). For Qwen3.8-27B, `--kv q8_0` (Docker: `KV=q8_0`) halves the KV cache,
  so about twice the context fits. With `--slots`, fewer slots need less.

**`MODEL.gguf does not fit on this card: it needs X GB with a minimal context (weights Y GB) and Z GB is free`**

- Cause: the weights alone, plus a 4096-token context, are larger than the free VRAM.
- Fix: a smaller quant (the message suggests one), `--mtp 0` to leave the MTP head off (Qwen), or close other
  programs using the GPU. If "free" is much lower than your card's size, something else holds VRAM: see
  [another process on the GPU](#another-process-on-the-gpu).

**`G9_CKPT_VRAM=0 keeps the server's prompt checkpoints in host RAM instead (X GB of VRAM ...): then --ctx M fits.`**

- `g9-server` keeps a few copies of each slot's recurrent state in VRAM (4 for one slot; about 160 MB each for
  Qwen3.8-27B, 80 MB for Qwen4-35B-A3B) so it can restore a prompt prefix in 0.4 ms. `g9-gen` keeps none, so a shape can run in `g9-gen` and be
  refused by `g9-server` when the card is this close.
- Fix: `-e G9_CKPT_VRAM=0` (or a smaller number) puts them in pinned host RAM; a restore then takes ~11 ms. With
  two cards split, they are in host RAM already and the fit check doesn't count them.

**`out of GPU memory: needed N MB more, M MB free of T GB.`** (the process exits)

- Cause: an allocation after the fit check failed, usually because another program took VRAM while Ruby was
  loading, or the fit check's estimate was short for this file.
- Fix: as the message says: a smaller `--ctx`, `--kv q8_0`, fewer `--slots`, `--mtp 0`, or a smaller quant. If it
  happens with nothing else on the GPU and the fit line said it fits, it's a bug: please report it with the `fit:`
  line.

**`context full`**

- During a request, this means the conversation outgrew `--ctx`. Start the server with a larger context,
  or start a new chat.

Ruby has no CPU or system RAM offload: the weights, the KV cache and the work buffers all live on the GPU.

## 16 GB and 32 GB cards

| Card | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|
| 16 GB | UD-IQ3_XXS (11 GB) with `--kv q8_0`: about 38K of context (20K with the default f16 cache). UD-IQ2_S (8.4 GB): about 100K. Q4_K_M (16.6 GB) does not fit. | UD-Q4_K_XL (17.6 GB) does not fit. |
| 32 GB | Any of the above, up to the full 262K | UD-Q4_K_XL |

- The 16 GB figures were measured on a 32 GB MI50 limited to 16 GB with `G9_VRAM_LIMIT_GB=16`, not on a real
  16 GB card. To see what fits on a 32 GB card as if it were a 16 GB one, set the same variable.
- The desktop uses VRAM too. On a card that also drives a display, expect less context than the table says.
- On a 16 GB card, set `KV=q8_0` (Docker) or `--kv q8_0` (native).

## Two GPUs

- **"tensor split (G9_TSPLIT) is not supported on Qwen4"**: use the layer split, `-e G9_SPLIT=1,0`. It is the
  mode for Qwen4 and for two 16 GB cards ([multi-gpu.md](multi-gpu.md)).
- **"G9_TSPLIT and G9_SPLIT exclude each other"**: set one of them.
- **Only one card is used**: the container sees every card by default; check that `HIP_VISIBLE_DEVICES` or
  `ROCR_VISIBLE_DEVICES` is not set to one card, and that `rocm-smi` on the host lists both.
- **A card with a small (16 GB) BAR**: fine; Ruby copies between the cards through host memory, not peer to peer.
- **Planning for 16 GB cards on 32 GB ones**: `-e G9_VRAM_LIMIT_GB=16` caps every card at 16 GB.
- **A single chat is not faster with the layer split**: expected. Each token still passes every layer in turn; the
  split speeds up long prompts and several chats at once.

## Unsupported model, architecture or quant type

**`config: unsupported architecture X`** or **`g9-server: unsupported architecture`**

- Cause: the file is not one of the architectures Ruby runs: Qwen3.8-27B and Qwen3.5 (`qwen35`), Qwen4-35B-A3B, Inkling 2
  Mini (`inkling2`), [Muse Glimmer](muse-glimmer.md), [NemoChonk](../models/nemochonk/README.md), [Nemotron Cascade-3](../models/nemotron-cascade3/README.md), [Gemma 4 26B-A4B](../models/gemma4/README.md) (`gemma4`) and Flint, with their fine-tunes. Clef-2 starts with `--clef`, and embedding or reranker models with
  `--embed` / `--rerank`.
- Fix: check with `g9-info MODEL.gguf`; its second line names the architecture. For other models, use llama.cpp.
  You can ask for a model with a model request issue.

**`v4: unsupported type X`**, **`mv_q8: no kernel for X`**, **`dq8: type X`** or **`dq_f16: type X`**

- Cause: the file stores a weight matrix in a quant type Ruby has no kernel for.
- Fix: run `g9-info MODEL.gguf`. It lists every matrix without a supported layout and ends with
  `matrices without a v4 layout: N GB`; anything above 0 means the file won't load. The next line,
  `matrices without a decode or prefill kernel: N GB`, counts matrices that would load but have no kernel for prompts
  (a dense Q2_0 or MXFP4 matrix, say); Ruby stops the load on them with the tensor's name. Use another quant of the same
  model. The files listed in [bench/README.md](../bench/README.md) are the tested ones.

**`config: ...`, `gguf: missing key ...`, `gguf: missing tensor ...` or `weights: missing matrix ...`**

- Cause: the file has the right architecture name but not the layout Ruby expects (a different model under the same
  name, a conversion from an older llama.cpp, or a broken file).
- Fix: compare with a known-good file using `g9-info --tensors`. If the same file works in llama.cpp, please open a
  bug with the `g9-info` output.

**`gguf: tensor past end of file` or `gguf: cannot read ...`**

- Cause: the download is incomplete or the file is damaged.
- Fix: download it again and compare the size (or the SHA256 on the Hugging Face page).

**Inkling slot count and projector**

- Inkling 2 Mini takes up to 8 slots since 2.1 (`--slots N` / `SLOTS=N`; more are capped at 8). For still images, set
  `--mmproj` / `MMPROJ` to its matching `inkling2v` projector.

## Model file not found: NAS, symlinks, spaces

**`ruby: /models/X not found (is the folder mounted with -v ~/models:/models?)`**

- Cause: the container only sees the folder you mount. Common reasons:
  - the file is in another folder than the one mounted at `/models`;
  - the file in `~/models` is a **symlink** to a NAS or another disk. The link is copied into the container, but
    its target isn't there.
- Fix: mount the folder that really holds the file, for example `-v /mnt/nas/models:/models`, or mount the target
  folder too, at the same path the link points to (`-v /mnt/nas:/mnt/nas`).

**`ruby: set MODEL to a GGUF file in /models`**

- The `MODEL` variable is missing. The message lists the `.gguf` files it can see in `/models`.

**`gguf: cannot open PATH` or `gguf: mmap failed PATH`** (native)

- Cause: wrong path, or no read permission.
- Fix: check the path and permissions with `ls -l`. If the path is right and the file is on a NAS, copy it to a
  local disk and try again.

**Paths with spaces**

- Quote them: `g9-server "/data/my models/Qwen3.8-27B-UD-IQ3_XXS.gguf"`, and in Docker
  `-v "$HOME/my models:/models"`. `MODEL` may contain spaces.
- `ARGS` is split on spaces, so a path inside `ARGS` (such as `--mtp-file`) must not contain any. Rename the file or
  its folder.

**Loading is slow from a NAS**

- The whole file is read once at load, so loading runs at network speed. Copy the model to a local disk for faster
  starts.

## The server can't be reached

**`g9-server: cannot listen on HOST:PORT`**

- Cause: another program already uses the port, or the address isn't one of this machine's.
- Fix: pick another port (`--port 8081`; Docker: `-p 127.0.0.1:8081:8080`). `ss -ltnp | grep 8080` shows what holds
  the port.

**Works on this machine, not from another one**

- Native: `g9-server` listens on `127.0.0.1` by default. Add `--host 0.0.0.0` and `--api-key KEY`.
- Docker: `-p 127.0.0.1:8080:8080` publishes the port on this machine only. Use `-p 8080:8080` and set `API_KEY`.
- A firewall on the host can still block the port.
- Read [SECURITY.md](../SECURITY.md) before you expose the server.

**`invalid or missing API key`** (HTTP 401)

- Cause: the server was started with `--api-key` / `--api-key-file` (Docker: `API_KEY`), and the request doesn't
  send `Authorization: Bearer KEY`.
- Fix: put the same key in your app's API key field. `/health` never needs the key, so
  `curl http://127.0.0.1:8080/health` tells you whether the server is up at all.

**`g9-server: warning: listening on 0.0.0.0 with no --api-key`** in Docker

- Inside the container the server always listens on all interfaces. Who can reach it depends on `-p`: with
  `-p 127.0.0.1:8080:8080` only this machine can.

**No answer for about a minute after start**

- The model is still loading. The server is ready when it prints `g9-server: ... on http://...`.

## It is slower than expected

Compare like with like: the published numbers in [bench/README.md](../bench/README.md) come from an idle, cool
MI50 32 GB; [bench/results.csv](../bench/results.csv) records the power cap of each run (`power_w`).

**MTP is off**

- Native `g9-server` starts with MTP off unless an MTP head file is next to the model; add `--mtp auto` (or `--mtp 1`).
  Docker turns it on by default (`MTP=auto`: the head file's depth, else 1; Qwen4-35B-A3B: 2).
- Files without an MTP head run without it. The log says `g9-server: no MTP head: --mtp off`. See
  [MTP head files](#mtp-head-files).

**Heat**

- A warm card clocks down. In the repo's 30-minute sustained run, Qwen3.8-27B UD-IQ3_XXS decode went from 38.8 to
  30.0 tok/s (22.5 % lower), with the junction at up to 86 C and the shader clock down to 923 MHz. Inkling 2 Mini
  UD-Q4_K_XL lost 4.2 % in the same test ([bench/results.csv](../bench/results.csv), 2026-12-03 `server_decode`
  rows).
- Check the junction temperature while it runs: `cat /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input`
  (millidegrees C). MI50 and MI60 are passive cards: they need strong airflow through the heatsink.

**Power cap**

- Long prefill on gfx906 is power-bound, so a lower cap means slower prefill.
  `cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap` shows the cap in microwatts. Compare it with the cap
  in the `power_w` column of `bench/results.csv`.

<a id="another-process-on-the-gpu"></a>
**Another process on the GPU**

- Another job on the same card shares its compute and VRAM.
  `cat /sys/class/drm/card*/device/gpu_busy_percent` should be near 0 when Ruby is idle. `sudo fuser -v /dev/kfd`
  lists the processes using the GPU.
- At start `g9-server` prints `VRAM X of Y GB in use`. If "free" in the `fit:` line is far below the card's size
  before Ruby loads, another program holds VRAM.

**Short pauses at a regular interval**

- If replies stop for up to a second every half a minute or so, Linux may be compacting memory, which makes the driver stop
  the GPU queues while it moves pages. 2.1.3 fixed the uploads we found that were hit by this, so update first.
- Still there? A user on two MI50s stopped the pauses (seen with llama.cpp) by turning off the periodic compaction:
  `sudo sysctl vm.compaction_proactiveness=0`. It lasts until the next reboot, and the default is 20. The counter `evicted_ms` in
  `/sys/class/kfd/kfd/proc/PID/stats_*/` goes up at each pause if this is the cause
  ([#38](https://github.com/G0ldd1/ruby-gfx906/pull/38)).

**Unexpected reasoning in a JSON reply**

With Qwen4 35B and a `q8_0` KV cache, a plain request for JSON can include reasoning even with thinking
disabled. This also occurs on 2.1.3. For the default cache precision, omit `--kv q8_0` and unset `G9_KV`.
If the caller requires JSON, use [structured output](api.md#structured-output) instead of relying on the prompt alone.

**Long context**

- Decode gets slower as the conversation grows. For long chats, `--kv q8_0` is the faster cache.

## MTP head files

MTP (multi-token prediction) makes decoding faster without changing the output. It needs the model's MTP head: an
extra block in the GGUF (`blk.64.nextn.*` for Qwen3.8-27B).

- Check a file: `g9-info MODEL.gguf` prints `mtp present` or `mtp absent` on its `qwen35:` line.
- Unsloth's UD-IQ3_XXS includes it. Some other quants leave it out, for example the GSQ-RCO files listed in
  [docs/tensors](tensors).
- A file without the head runs with MTP off. If you have the head as a separate GGUF, load it with
  `--mtp-file F` (Docker: `ARGS="--mtp-file /models/F.gguf"`). It must hold the `blk.64.nextn` block, or Ruby stops
  with `qwen35: F has no blk.64.nextn block`.
- Inkling 2 Mini has no MTP in v1.0.
- If the MTP head makes the model just miss a 16 GB card, `--mtp 0` leaves it unloaded.

## Garbled output, then an illegal instruction (MI25 / WX 9100)

**Replies turn into repeated punctuation, then `HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION`**

- Cause: the card's top HBM2 clock state is above stock (1100 MHz has been reported; stock is 945 MHz at 1000 mV),
  usually from a modified power table.
- Fix: check the table and set state 3 back to stock: see
  [Check the HBM2 clock table](../mi25-kit/README.md#check-the-hbm2-clock-table).

## SMU mailbox failure / ring timeout on multi-GPU prefill (OCuLink, risers, x4 links)

**Kernel log prints `Failed to send message 0x39` / `0x63` / `0x3a` (`response 0x0`), followed by `ring gfx timeout` or `GPU Recovery Failed` during large fresh prefills in `G9_RSPLIT` or `G9_TSPLIT`**

- Cause: sustained bidirectional PCIe bursts during multi-GPU prefill can expose a marginal PCIe link (pinched/damaged
  OCuLink ribbon, loose M.2 adapter, riser cable, or power transient) or untested P2P over narrow x4 links.
- Diagnose the PCIe link first (before spending another reboot):
  ```bash
  sudo lspci -vv -s <BDF> | grep -E 'LnkSta:|CESta:|UESta:|LaneErrStat'
  ```
  Look for `BadDLLP+`, `BadTLP+`, `Timeout+`, or non-zero `LaneErrStat` on either the GPU or its upstream bridge/adapter.
  If those counters are set, inspect and reseat/replace the riser or OCuLink cable before testing further.
- Safe fallbacks while isolating the link:
  - **`G9_RS_P2P=0`**: force cross-card exchanges through host RAM instead of direct PCIe P2P (recommended on OCuLink/x4
    links or topologies without full P2P support).
  - **`G9_PCHUNK=0`**: read prompts through the decode path instead of large batched prefill bursts (slower prefill,
    keeps full row-split decode speed).
  - **`G9_SPLIT=1,0`**: layer split across cards sends minimal traffic between GPUs while keeping batched prefill.

## Request errors

| Message | Cause and fix |
|---|---|
| `prompt longer than the context (N)` | The prompt doesn't fit `--ctx`. Start with a larger context, or send less. |
| `image input needs the server started with --mmproj` | Start with `--mmproj F` (Docker: `MMPROJ`). |
| `this model takes no images` | Images are supported with Qwen3.8-27B only. |
| `image_url: only base64 data: URLs are supported` | Send the image inline as `data:image/png;base64,...`, not as a web link. |
| `could not decode an image (supported: jpg, png, bmp, gif)` | Convert the image to one of these. |
| `audio input is not supported` | Ruby takes text and images only. |
