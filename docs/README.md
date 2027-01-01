# Ruby's docs

New here? Start with the [quickstart](quickstart.md). If something doesn't work, run [`ruby doctor`](utilities.md#doctor), then look in
[troubleshooting](troubleshooting.md).

## Set up and run

| Page | What's in it |
|---|---|
| [Quickstart](quickstart.md) | Your first model with Docker or a native build, and the main settings |
| [Models](models.md) | `ruby pull`, `list`, `add` and `serve`: download models and serve several from one address |
| [The `ruby` commands](utilities.md) | `catalog`, `inspect`, `configure`, `doctor`, `client`, `bench`, `top`, `transcript`, `profile`, `library`, `compare`, `update` |
| [Web console](console.md) | See and control your models in a browser |
| [Planning](planning.md) | Check your model files, see what fits before you load it, compare settings |
| [Queue, switching and recovery](router.md) | What `ruby serve` does when it is busy, switches models or a model crashes |
| [Two GPUs](multi-gpu.md) | Row, tensor and layer split, or a copy on each card |
| [All settings](env.md) | Every environment variable worth knowing |
| [Troubleshooting](troubleshooting.md) · [FAQ](faq.md) | Messages, causes and fixes |

## Connect your apps

| Page | What's in it |
|---|---|
| [App setup](clients.md) | Open WebUI, SillyTavern, pi, opencode, Codex, Claude Code, Gemini CLI, Hermes, Continue and the SDKs |
| [Server API](api.md) | OpenAI chat and Responses, Ollama, Anthropic and Gemini: fields, limits and errors |
| [Gemini API](gemini.md) | Google's SDKs and clients |
| [Autocomplete](fim.md) | Code completion in an editor |
| [Agent benchmark](agent-benchmark.md) | Measure several agents at once |

## Make it yours

| Page | What's in it |
|---|---|
| [LoRA adapters](adapters.md) | Add one or more to a Qwen model while it loads |
| [Chat templates](chat-templates.md) | Replace the template in the model file, or set its options |
| [Fine-tunes](fine-tunes.md) | Tested ones, and how to try your own |
| [MTP head files](mtp-head.md) | Faster writing on Qwen |
| [Plugging in an engine](engine-slot.md) | Run your own engine behind Ruby's server |

## Optional API features

Off, or without effect, until you use them.

| Page | What's in it |
|---|---|
| [Several tool calls](tool-batches.md) · [Strict arguments](strict-tools.md) | Safer tool calls for agents |
| [Base prompts](base-prompts.md) | For agents that open many chats: the long system prompt is read once |
| [Prompt cache by session](prompt-cache.md) | For a server that several people share |
| [Responses history](responses-state.md) · [WebSocket](responses-websocket.md) · [Compaction](responses-compaction.md) | Extras for the Responses API |
| [Runtime snapshots](native-runtime.md) · [Model management](model-management-api.md) | JSON for dashboards and tools |

## Models and features

[Images on Qwen4](qwen4-vision.md) · [Video](video.md) · [Long context on Qwen4](qwen4-long-context.md) · [Muse Glimmer](muse-glimmer.md) ·
[each model's page](../models/README.md)

## How it works

[How Ruby runs a model](architecture.md) · [Notes on the 27B work](qwen27b-reuse.md) · [Benchmarks](../bench/README.md) · [Changelog](../CHANGELOG.md) · [Contributing](../CONTRIBUTING.md)
