# Local models, placement and profiles

See what you have on disk, work out what fits on your cards before you load it, and compare settings before you change them. None of these commands needs a GPU or a running server. In a hurry? `ruby configure MODEL` picks the settings for you.

## Model library

```sh
ruby library register ./model-00001-of-00002.gguf --name my-model --mmproj ./mmproj.gguf
ruby library list my-model
ruby library install-preview qwen4 --vram 16,16 --no-vision
```

Supply the first GGUF shard. The inventory checks numbered siblings, file lengths, projector type and available output dimensions, MTP head architecture and shapes, and Qwen4 lookup table shape. An absent catalog projector or head is shown separately from required weights. Use `--lookup` or `--mtp-head` to nominate a local companion. File totals count each underlying path once per model. The install preview reports the expected bytes and the existing verified `ruby pull` command. Pass any custom models directory and registry options when you run that command yourself.

## Workload and hardware settings

```sh
ruby configure my-model --vram 16,16 --preset coding --layout layer --json
ruby configure my-model --vram 32 --preset long --kv q8_0 --kv-host --host-gib 64
ruby configure my-model --vram 16 --preset agents --slots 1 --save agents-small
ruby configure my-model --vram 32,32 --layout row --preset chat --write launch.sh
```

Each preset supplies a per-slot context and slot count. Explicit flags override preset values. The planner reports weights, work buffers, cache, draft, projector and adapter allocations, the limiting card and known host allocations. The GGUF path uses the metadata fit model for single-card, layer and Qwen4 row placement. The Qwen3.8-27B tensor preview counts each card on its own: half of every split matrix, half the KV cache, and the output matrix on the first card. Other tensor configurations need a backend fit check. Host KV estimates require Qwen4 with indexed attention on one card and a context above its attention window (2,051 tokens on Qwen4-35B-A3B). Below that the cache stays on the card. TQ4 needs supported Qwen attention dimensions and can change output. The LoRA GGUF preview checks target tensor pairs and estimates retained or merged weights. Stacked/PEFT LoRA returns unknown fit until validated by the backend.

Row, tensor and adapter plans use standalone launch previews. Saving those plans to the router needs matching admission and reservation accounting. The router reserves the larger per-card estimate on both layer-split cards and selects the actual cut at startup. An asymmetric standalone layer plan may fit where router admission refuses it.

A plain `--save` entry can use the protected cold-load endpoint with both configured API keys when its local files are available and spare capacity exists. The saved registry omits redundant environment settings. It uses the normal server flags for Q8 and TQ4, the default CPU projector for Qwen, the default layer order where it matches the plan, and automatic discovery for a matching MTP head.

Protected cold load refuses entries with custom launch arguments or environment settings. A required override such as host KV, an explicit lookup file, reversed layer order, or a head the backend cannot discover is kept in the saved entry. `--save` names the required settings and points to the standalone launch preview. An explicit override needed to counter the current shell's environment is also preserved. If deployment uses a different environment, compare the effective settings there before loading.

Planning uses clean backend defaults and the settings shown in the preview. Compare custom arguments and inherited overrides before running a saved configuration. Allocation estimates and documented feature compatibility require actual startup and peak-memory checks on representative deployments.

## JSON contract

`ruby_kit.plan224.plan(payload)` performs no I/O. Use the same function from the UI or pass a JSON object to the CLI.

```sh
printf '%s\n' '{"model":"qwen4","cards":[16,16],"weights_gib":22,"ctx":32768,"slots":1,"preset":"coding","layout":"auto","kv":"q8_0","mtp":0}' | ruby plan
```

`model` is the registered ID supplied by the caller. Resolve aliases, registration permissions and model facts in the host layer. The planner recognizes baseline facts for the manifest IDs `qwen4`, `qwen3.8-27b`, and `inkling`. Supply `model_facts` for other IDs or quant-specific data. `cards` is a list of GiB capacities in display order. `weights_gib` is the total device weight budget, including draft weights when applicable. The supported workloads are `chat`, `coding`, `agents`, `long`, and `throughput`. Layout can be `auto`, `single`, `layer`, `row`, or `tensor`. MTP accepts `"auto"`, depths 0–7, or booleans.

Optional `model_facts` keys include `arch` (GGUF architecture), `slots_max`, `ctx_max`, `work_gib`, `kv_kib` (f16 KiB per slot-token), `draft` (`"built-in"`, `"external"`, `"none"`, or `"unknown"`), `draft_gib` (the part of total weights attributable to the draft), `projector_gib`, `projector_host_gib`, `host_base_gib`, and `adapter_gib`. A host-KV estimate also takes `host_kv_kib` (raw host KiB per slot-token at the selected KV type) and `host_kv_work_gib` (GPU ring and buffer GiB for the requested slot count). The request expresses host KV with `kv_host: true` and adapters with `adapter: "gguf"` or `adapter: "lora"`. Supply zero explicitly when a known host or draft allocation is zero.

For quantised Qwen4 cache, include the original `kv_kib` per slot-token and its unquantised `kv_indexer_kib` portion. Give `kv_shared_kib` separately per context token, shared across slots. Host KV also needs `host_kv_device_kib` for the remaining device rows. Without the required facts the planner reports unknown fit. The console's registered GGUF mode and `ruby configure` can calculate the allocation from a local model instead.

The result contains `fits`, `cards`, `settings`, `warnings`, `host_gib`, `active_cards`, `limiting_card`, and `confidence`. `fits: null` means a decision is unavailable. A card can have a negative `free_gib` when over budget. The pure planner's row and tensor breakdowns are partial, because total weights cannot establish replicated or per-rank allocations. The GGUF CLI estimates those layouts separately. JSON values carry numeric data and fixed labels. Registry and companion paths stay outside the pure contract.

## Compare before applying

```sh
ruby compare defaults my-model --client-window 32768 --json
ruby profile export my-model --out proposed.json
ruby compare my-model --profile proposed.json --client-window 32768
ruby compare my-model --profile proposed.json --vram 16 --apply
```

Comparison shows changes in allowlisted settings and their sources. It recognizes the supported launch flags, common renamed options, inherited environment overrides and an oversized client context. A profile apply requires an existing matching GGUF, a supplied capacity and successful fit validation. It previews the changes, asks for confirmation, and keeps the previous registry as a backup. The comparison omits raw arguments, paths, author comments, keys and arbitrary environment values.

## Moving existing profiles

Use `ruby configure --kv tq4` for a supported Qwen model. The basic `pull` and `add` commands retain their existing KV choices. Portable TQ4 profiles require a supported single-card or layer layout. The importer checks the local GGUF before calculating the fit. Host KV, extra launch arguments and custom head or adapter paths require a local configuration.

Docker command previews include the MTP head selected at registration. Keep the head inside the mounted models directory. If the head lives elsewhere, use the native command or change the deployment's mounts yourself.
