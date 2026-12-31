# <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6a7166893cf1b834b1a7dfff/B8aWcllku8aYdub8_vi2A.png" alt="RecursiveSI" width="20" height="20" align="absmiddle"> Flint 40B (experimental)

| Quant <img width="1000" height="0"> | Size <img width="1000" height="0"> | Decode <img width="1000" height="0"> | Decode with MTP <img width="1000" height="0"> | Prefill (512) <img width="1000" height="0"> | Quality (KLD) <img width="1000" height="0"> |
|---|--:|--:|--:|--:|--:|
| **UD-Q4_K_XL** | 25.05 GB | 123.8¹ | No head | Unmeasured | 0.252635 |

¹ Median tok/s across 523 logged generations in the single-slot agent and tool run with `G9_FLINT_SPEC=7`, including failed tasks. The prompts and generation lengths varied. This is a different workload from Qwen plain decode. Flint missed the quality target and can repeat tool calls.

Thanks to @aberthondeleo for the [gfx906 forward pass and server](https://github.com/G0ldd1/ruby-gfx906/pull/45).

Download `flint-UD-Q4_K_XL.gguf` from [unsloth/flint-GGUF](https://huggingface.co/unsloth/flint-GGUF). It needs one 32 GB card. From a source build with the model in the current directory, run

```bash
G9_FLINT_SPEC=7 build/bin/g9-server ./flint-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 8080 --ctx 32768 --slots 1
```

Flint supports one chat, F16 KV and text input. It can copy draft tokens from the context. Set `G9_FLINT_SPEC=0` to disable that. It has no MTP head.

## Limits

Use Qwen for unattended agents. On the development build the short tool round trip passed, but 20 of 30 loop tasks were still making calls after ten turns. There were 26 failures in 288 requests and 67 other calls with wrong values.

| Reference check | Mean KLD | Top token agreement |
|---|---:|---:|
| Target | ≤0.01 | ≥95% |
| Ruby decode | 0.252635 | 91.078% |
| Ruby prefill | 0.209230 | 91.471% |
| llama.cpp against itself, microbatch 1 vs 512 | 0.206924 | 90.098% |

The reference also varies with batching. The cause is unresolved. [Known issues](https://github.com/G0ldd1/ruby-gfx906/issues/24)
