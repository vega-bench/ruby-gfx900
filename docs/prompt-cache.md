# Session-scoped prompt reuse

Ruby reuses the longest matching prompt on its own, for every client; you need nothing on this page for that. This is for a server that several people share: requests with a session header never reuse, or reveal by their timing, another session's prompt. It costs reuse between sessions, so leave it off for a single user. No switch: it applies to requests that send the header. Behind `ruby serve`, start the router with `RUBY_BACKEND_KEY=1` so the model servers get a key and the router forwards it.

On a server with API authentication, send the same secret session header and public routing key on each Chat Completions or Responses request. Generate a fresh random 32-byte secret per tenant/session, protect it like a bearer credential, and use TLS or a trusted local transport. A gateway must strip untrusted session headers before supplying its own. Sharing both credentials grants the same scope. A session is a capability, not a verified account id.

Example using an existing authenticated loopback server and the Python standard library

```python
import json, os, secrets, urllib.request
session = secrets.token_hex(32)
headers = {"Authorization": "Bearer " + os.environ["RUBY_API_KEY"],
           "Content-Type": "application/json", "X-Ruby-Session": session}
def ask(history, reset=False):
    body = dict(model="ruby", input=history, prompt_cache_key="issue-81",
                prompt_cache_reset=reset, temperature=0, max_output_tokens=16)
    req = urllib.request.Request("http://127.0.0.1:8080/v1/responses",
                                 json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req) as response:
        result = json.load(response)
    print(result["usage"]["input_tokens_details"]["cached_tokens"])
    return result

history = [{"role": "user", "content": "Reply with seven."}]
ask(history)
ask(history)
ask(history, reset=True)
```

For /v1/chat/completions use messages and max_tokens instead. Read usage.prompt_tokens_details.cached_tokens in the response or final usage chunk. Responses uses usage.input_tokens_details.cached_tokens. Total input includes reused tokens. The counts come from actual retained rows or successful checkpoint restore, never a key match. For tool turns keep the same header and key and resend history, including calls and matching results and the same tool definitions. Only the rendered token prefix starting at position zero is eligible. Changing an earlier tool definition, role or token can shorten the match to zero. No conversation history is synthesized by this feature.

## Scope and limits

- Works on `/v1/chat/completions`, `/v1/completions` and `/v1/responses` (HTTP and WebSocket). The other APIs ignore the header and use the shared cache.
- Every model, images included. Inkling with several slots, and the engines that hold one conversation, clear their state when a request of another session arrives.
- The scoped cache is on only for requests with an X-Ruby-Session header (one, 64 lowercase hexadecimal characters). Without it prompt_cache_key and prompt_cache_retention change nothing, as before: Codex and other OpenAI clients send a key with every request. prompt_cache_reset without a session is refused. Keys are 1–128 UTF-8 bytes without ASCII control characters. Responses echoes the public key. Never use a secret as the key. A session without a key gets a distinct session-only scope. Calls without a session use the unchanged shared cache. For tenant isolation require sessions at the gateway on every call and restrict other endpoints. The legacy cache is appropriate only inside one trust boundary.
- Only the immutable loaded model, tokenizer, KV layout and engine configuration of this server can supply state. With full model replicas each generation stays on one card. Text-only prefill starts at zero. The reader checks exact token positions, live length and MTP readiness or restores a valid checkpoint before continuing. The last prompt row is evaluated for logits on repeats. No new cuts, arithmetic paths or synthetic reuse counts. No claim of universal cold/warm bit identity across existing prefill shapes.
- One routing registry holds at most 128 session/key pairs, evicted least recently used first. Slots, configured checkpoint capacity in VRAM/host RAM, cancellation, concurrent work and slot replacement can cause an earlier miss. No extra KV allocation. Scoped prompts bypass the unscoped conversation archive and replica history. Only prompt_cache_retention="in_memory" is supported. Restart ends reuse. No disk persistence or guaranteed retention time.
- Send prompt_cache_reset=true with the same key on a generation to start a fresh namespace, even with the same prompt. Reset takes effect when the validated request binds, before queuing. Already bound work may finish in its old namespace. Reset fences future requests and does not securely erase buffers. Token counting never binds or resets. Saved response history has separate lifecycle controls. Rotate the session secret to abandon all of a client's keys.
- Native counters aggregate completed generation calls with the same accounting as /metrics. Namespace counts include session-only entries. Keyed hits count positive actual reuse on explicitly keyed calls. Namespace eviction counts routing removals, independent of slot churn.

## Checks

The g9-api-test CPU suite includes the cache checks. For the isolated CPU entry point from the repository root with an existing build directory:

```sh
d=third_party/llama.cpp
g++ -std=c++17 -I$d/vendor -I$d/common -I$d/include -I$d/ggml/include -I$d/src -ffunction-sections -fdata-sections -Wl,--gc-sections tests/api81_cache_cpu.cpp -o build/cache-cpu
build/cache-cpu
```

For the combined warm-server validation use tests/api81_smoke.py PORT --features cache with RUBY_API_KEY set and an idle authenticated Qwen server with checkpoints. Check distinct sessions, reset, actual token counts, exact deterministic reply and log probabilities, count-only calls, and a continued tool history. This opt-in test needs a working checkpoint store.
