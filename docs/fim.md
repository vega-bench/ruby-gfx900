# Fill-in-the-middle autocomplete

Send the source before the cursor as `prompt` and the source after it as `suffix`. Ruby returns the generated insertion for the editor to place between those two strings. Source whitespace and newlines are significant. On `/v1/completions` an explicit empty string is a valid suffix; leaving `suffix` out or passing `null` selects ordinary completion. On `/api/generate` an empty, missing or null suffix is an ordinary request, as in Ollama, whose own clients always send an empty one.

## Which editors, and how many slots

- **Continue** with its Ollama provider (`provider: ollama`, `apiBase: http://HOST:8080`): `/api/show` tells it that the model takes a suffix. Any editor plugin that sends `suffix` to `/v1/completions` or Ollama's `/api/generate` works too. The 2.2.4 router adds [editor aliases](router.md#inference-errors-and-editor-aliases) for llama.vim (`/infill`) and Continue (`/fim/completions` and `/v1/fim/completions`). Point these clients at `ruby serve`. Direct native servers still use the original endpoints.
- An editor sends a completion at every pause in typing. **Give it a slot of its own:** start the server with one slot more than the chats you run (`--slots 2` for one chat). Completions then reuse their own slot and your chat keeps its place. With a single slot every completion pushes the chat out, and the next chat message reads its whole prompt again. If you cannot spare the memory for a second slot (16 GB cards), add `--chat-resume MB` to keep the chat in system RAM, or use a second small server.
- Send `max_tokens` (`num_predict`): without one a completion may run to 8192 tokens.

## How the prompt is built

Ruby inserts the loaded tokenizer's exact control IDs in this order, with a leading BOS only when the tokenizer requires one.

```text
FIM_PREFIX  tokens(prompt)  FIM_SUFFIX  tokens(suffix)  FIM_MIDDLE
```

Each source span is tokenized separately with control parsing disabled. The request takes the raw text path, including when Ollama sends `"raw": false`. Nonempty system prompts, template overrides, images, context, structured output and thinking are incompatible with Ollama FIM. A tokenizer must have three distinct special IDs for a recognized prefix-suffix-middle format. Unsupported models return HTTP 400 before generation. OpenAI clients receive `error.code: "unsupported_fim"` and `error.param: "suffix"`. Ollama clients receive a descriptive `error` string. Markers in a shared vocabulary establish the prompt format. Evaluate insertion quality for the specific weights you serve.

## OpenAI compatible

```sh
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ruby","prompt":"def add(a, b):\n    return ","suffix":"\n\nassert add(2,3)==5\n","max_tokens":24,"temperature":0,"stop":["\n\n"],"stream":true,"stream_options":{"include_usage":true}}'
```

Read `choices[0].text` in each SSE event, then `finish_reason` and `[DONE]`. With `include_usage`, an extra event with empty choices carries final token counts. Omit `stream` or set it to false for one JSON response with usage. Ruby accepts a single string prompt and produces one completion. Echo, logprobs, logit bias, and multiple candidates are unsupported.

## Ollama compatible

```sh
curl -N http://127.0.0.1:8080/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"ruby","prompt":"def add(a, b):\n    return ","suffix":"\n\nassert add(2,3)==5\n","options":{"num_predict":24,"temperature":0,"stop":["\n\n"]}}'
```

Read `response` from each newline-delimited JSON object. The final object has `done: true`, a reason and token counts. Set `"stream":false` for one JSON response. On both endpoints generation stops on a model end token, a FIM boundary token, a client stop string or the generation limit. Client stop matches and generated boundary tokens are excluded from the insertion. If the server requires a key, use its usual `Authorization: Bearer` or `x-api-key` header.

## Validation

The CPU `g9-api-test` suite checks exact ID order, control-token handling, option validation and the existing Ollama chat conversion. Run `python3 tests/api81_smoke.py PORT --features fim` against an already warm compatible server through the combined Ruby workflow. Set `RUBY_FIM_EXPECT_UNSUPPORTED=1` for a separate contract check on a warm unsupported model. Set `RUBY_FIM_EXTENDED=1` to also exercise empty-side insertions on a compatible model.
