# Responses compaction

Set `G9_RESPONSES_COMPACT=1` on an authenticated Qwen text server built with OpenSSL Crypto. Compaction is off by default: `context_management` is then ignored, compaction items are refused, and `POST /v1/responses/compact` returns `501`. The server prints a line at start if the switch is set and something it needs is missing.

**Should you use it?** It costs no GPU time and no slot, but it is not a summary: older assistant and tool items longer than 384 bytes keep their first 240 and last 96 bytes, and the middle is gone. A client that can summarise with the model keeps more. Codex CLI does this by itself with a custom provider; leave its `remote_compaction` capability unset. Use this feature for clients that ask for compaction and have no way of their own. Behind `ruby serve`, start the router with `RUBY_BACKEND_KEY=1` (see [router.md](router.md)). The model name in standalone requests must match the server alias from `GET /v1/models`.

Ruby carries forward exact excerpts from older assistant and tool records. An excerpt marks any omitted bytes. The service keeps user, system and developer input items and the latest two user turns intact. Open tool calls and call/result pairs that cross a compaction boundary stay intact too. Keep request-level instructions and tool definitions in each request that needs them.

## Automatic compaction

Pass a positive `compact_threshold`. One above the loaded context means "when the context is full". Ruby measures the rendered prompt with the loaded tokenizer before each generation. When the prompt would cross the threshold or the available space after reply headroom, Ruby tries compaction before queueing that generation. The result is used only if it fits under the effective threshold and is smaller than the original. Otherwise the turn runs with the prompt it has, or gets the usual context error if that does not fit.

```python
request = dict(
    model="ruby-local",
    input=history,  # previous Responses items followed by the latest user turn
    context_management=[{"type": "compaction", "compact_threshold": 24000}],
    store=False,
)
response = client.responses.create(**request)

# Append these items in their original order before the next user/tool item.
history = [*history, *response.output]
```

When automatic compaction runs, the first output item is a `compaction` record. In SSE it has one `response.output_item.added` and one `response.output_item.done` event before normal generation output. For smaller replay requests, start the next input array at the newest automatic compaction item and retain everything after it. If you retain the original prefix, replay it in its original item order and contents. The server verifies that it is the same prefix before replacing it.

To run a compaction-only turn, append `{"type":"compaction_trigger"}` as the final input item on `POST /v1/responses`. Replay from its output item. The trigger is a one-turn control item.

## Standalone compaction

```python
compacted = client.responses.compact(model="ruby-local", input=history)

response = client.responses.create(
    model="ruby-local",
    instructions=current_instructions,
    tools=current_tools,
    input=[*compacted.output, {"role": "user", "content": "Continue with the next step."}],
    store=False,
)
```

`POST /v1/responses/compact` returns a `response.compaction` envelope with `id`, `created_at`, `output` and `usage`. Keep the entire output window in order. Usage reports the original rendered input and zero generated tokens because extraction runs on the CPU without a model pass. The original rendered standalone input must fit the model context. `POST /v1/responses/input_tokens` can count a returned window without performing a compaction pass.

Compaction that was asked for by itself (the trigger or the standalone route) can fail when protected history alone exceeds the budget or when the older history has no useful size reduction. These cases return `400 context_length_exceeded`. Invalid replay and unsupported request options return `400`, and images return `501`. Ruby applies automatic compaction at request boundaries. Hosted tools, configuration updates, foreign opaque content and image compaction are unsupported.

Compaction itself writes no transcript or response state. The client carries authenticated encrypted items. A server restart invalidates its items. Send the same `X-Ruby-Session` header on replay if the item was produced with one. When omitting that header, treat the opaque item as a bearer capability and keep it private. Plain retained items in a standalone compacted window are still conversation data. The independent `store` policy on Responses generation continues to apply.

The API shapes follow the [Responses compact reference](https://developers.openai.com/api/reference/resources/responses/methods/compact) and the [compaction guide](https://developers.openai.com/api/docs/guides/compaction).

## Regression coverage

The model-free checks run in the regular `g9-api-test` binary. The independent CPU fixture `tests/api81_compact_cpu.cpp` can also run against the vendored JSON headers. Define `G9_COMPACTION_OPENSSL` and link Crypto to run the encrypted replay checks.

The combined API smoke client can opt into feature `compact` on an authenticated Qwen server. Use a context of at least 4,096 tokens. The suite checks standalone and automatic turns, preserved input, measured token reduction, cross-session replay errors, a mismatched replay prefix, and the default Responses path.
