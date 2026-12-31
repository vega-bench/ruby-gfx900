# Third-party code

## llama.cpp

`third_party/llama.cpp` is [llama.cpp](https://github.com/ggml-org/llama.cpp) at upstream commit `33a10e2`,
MIT licence ([LICENSE](llama.cpp/LICENSE), "The ggml authors"). Only the parts Ruby builds are kept: ggml (CPU),
the GGUF reader, the tokenizer, chat templates, the sampler, mtmd (image encoder, CPU) and the ggml-cuda sources,
whose headers Ruby's kernels include (`common.cuh`, `vecdotq.cuh`). The CUDA backend is not built. The HIP one is off in
`CMakeLists.txt`; the Docker image turns it on (`-DGGML_HIP=ON`) for the GPU image encoder (`G9_VISION_GPU=1`).

Local changes:

- `common/parsers/qwen3-coder.cpp`: tool-call parameters are accepted in any order (upstream wants optional ones after
  the required ones, and the whole call fails otherwise). It also reads Python `True` / `False`, values that hold a
  `</parameter>` line and a `<tool_call>` named in the thinking, and its grammar takes each argument once. Test: `tools/g9-q4fuzz`.
- `common/chat-auto-parser-generator.cpp`: a space before `</tool_call>` is accepted.
- `common/chat.cpp`, `common/parsers/parsers.h`, `common/parsers/qwen3-coder.cpp`, `common/chat-auto-parser-generator.cpp`:
  `common_chat_template_generation_prompt_given` reuses the prompt just rendered as the render with the generation
  prompt, so a request renders the conversation twice, not three times (same generation prompt).
- `common/json-schema-to-grammar.cpp`: exponents and long integers are kept, and the work spent on a `pattern` is limited.
- `tools/mtmd/mtmd-helper.cpp`, `mtmd-helper.h`, `mtmd-helper-video-ffmpeg.cpp`: the media decoder opens only the supported
  formats, and a still image never goes to the video decoder (2.2.1).
- `ggml/src/ggml-cuda/fattn-common.cuh`, `fattn-tile.cu`, `fattn-tile.cuh`, `fattn-tile-gfx906-vision72.inc`: a faster attention
  tile for the image encoder on gfx906.
- `common/jinja/value.cpp`, `common/jinja/value.h`: `tojson` takes `sort_keys` (the Inkling chat template calls
  `tojson(sort_keys=true)` for tools). The default keeps insertion order, as upstream.
- `src/llama-vocab.cpp`: the `qwen4` pre-tokenizer (Qwen4-35B-A3B), mapped as upstream 15dd330 maps it: the
  `qwen35` regex with `ignore_merges`.

## quartz

`src/models/qwen4-35b-a3b/dflash2.hip` and `qwen4_mixn.inc` follow kernels of
[gfx906-quartz](https://github.com/iacopPBK/gfx906-quartz), MIT licence ([LICENSE](quartz/LICENSE)).

## Libraries vendored by llama.cpp

Each keeps its own licence:

| Library | Path | Licence |
|---|---|---|
| cpp-httplib | `llama.cpp/vendor/cpp-httplib` | MIT ([LICENSE](llama.cpp/vendor/cpp-httplib/LICENSE)) |
| nlohmann/json | `llama.cpp/vendor/nlohmann` | MIT ([LICENSE-jsonhpp](llama.cpp/licenses/LICENSE-jsonhpp)) |
| stb_image | `llama.cpp/vendor/stb` | MIT or public domain (in the file) |
| miniaudio | `llama.cpp/vendor/miniaudio` | MIT-0 or public domain (in the file) |
| subprocess.h | `llama.cpp/vendor/sheredom` | Unlicense (in the file) |
| xxHash | `llama.cpp/vendor/hash/xxhash` | BSD-2-Clause ([LICENSE](llama.cpp/vendor/hash/xxhash/LICENSE)) |
| sha256 | `llama.cpp/vendor/hash/sha256` | public domain ([LICENSE](llama.cpp/vendor/hash/sha256/LICENSE)) |
| sha1 | `llama.cpp/vendor/hash/sha1` | public domain (in the file) |
| rotate-bits | `llama.cpp/vendor/hash/rotate-bits` | [LICENSE.md](llama.cpp/vendor/hash/rotate-bits/LICENSE.md) |

## Ported code in `src/`

`src/kernels/mv_row.inc` is the gfx906 decode matvec of the llama.cpp patch in
[G0ldd1/mi50-playground](https://github.com/G0ldd1/mi50-playground) (`llama.cpp/gfx906-kernels.patch`), ported to
Ruby's ROW layout. It keeps the ggml MIT notice.

`src/kernels/mmq_kq.inc` (`k_mmq_kq`, the K-quant MoE prefill tiles selected by the tune key `mmq_k`) ports the dp4a
MMQ tile formats, dot products and thread layout for Q4_K / Q5_K / Q6_K from llama.cpp's ggml-cuda (`mmq-load-tiles.cuh`,
`mmq-vec-dot.cuh`, `vecdotq.cuh`, upstream `15dd330`), with the weight tiles read from Ruby's v4 layout. It keeps the
ggml MIT notice.
