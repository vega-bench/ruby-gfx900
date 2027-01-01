# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle"> Qwen3.5 9B and 4B on one MI50

| Model <img width="1000" height="0"> | Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| 9B | IQ4_XS | 5.17 GB | 104.5 | 930.6 | 0.000662 |
| 4B | IQ4_XS | 2.48 GB | 162.5 | 1704.3 | 0.001308 |

One 32 GB MI50 at 150 W, tok/s, plain decode. Sizes exclude the vision projector.

Use the 9B for the stronger tool result or the 4B for faster plain decode. On the same 286 tool requests,
9B had 4 failures and 4B had 12. The tested IQ4_XS files have no MTP head.

## Run eight slots

Download the IQ4_XS file and, for images and video, `mmproj-BF16.gguf` from
[unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) or
[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). Put each model in its own folder, for example
`~/models/qwen35-9b`, and set `MODEL` to the name of the file. You can also pass a GGUF path directly to `g9-server`.

```bash
docker run --rm -it --name ruby \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v "$HOME/models/qwen35-9b:/models:ro" \
  -e MODEL=Qwen3.5-9B-IQ4_XS.gguf -e CTX=8192 -e SLOTS=8 -e MTP=0 \
  ghcr.io/g0ldd1/ruby-gfx906:2.2.5
```

For 4B change the folder and set `MODEL=Qwen3.5-4B-IQ4_XS.gguf`. Neither size needs a separate server per agent.
If memory is tight, reduce `CTX` or `SLOTS`.

For images and video, put the matching BF16 projector in the same folder as its model. Add
`-e MMPROJ=mmproj-BF16.gguf -e G9_VISION_GPU=1` before the image name. The two projectors can have the
same filename. Keep them in separate folders. Check `/v1/models` for video support and see [video input](../../docs/video.md).

## What was checked

On a 32 GB MI50 limited to 16 GiB in software, each model served 48 requests from eight workers at 8,192 tokens
per slot. Every reply matched the single-worker reference. Image and video checks ran separately.
The 4B reserves room for an answer by default when thinking and [structured JSON](../../docs/api.md#structured-output)
are both on. Set `G9_THINK_ROOM=0` to turn that off.

[Speed, quality and tool results](../../bench/2.2.0.md) · [Quickstart](../../docs/quickstart.md)
