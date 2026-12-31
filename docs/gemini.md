# Gemini API

For clients that only speak Google's Gemini API. Nothing to switch on. Google's SDKs need the base URL and any model your server has:

```python
from google import genai
client = genai.Client(api_key="RUBY_KEY", http_options={"base_url": "http://127.0.0.1:8080"})
print(client.models.generate_content(model="ruby", contents="What is 2+2?").text)
```

It works through `ruby serve` too: the model name in the path picks the model. The three calls (`:generateContent`,
`:streamGenerateContent`, `:countTokens`) also answer under `/v1/models/NAME`, where the Python SDK goes with the settings above.
The model list is only under `/v1beta`, because `/v1/models` is OpenAI's: for `client.models.list()` add `"api_version": "v1beta"`.

Use a single URL-safe server alias such as `ruby`. Discovery returns one loaded
model. Input and output share the advertised context window. Ruby uses its
own tokenizer, chat template, sampling defaults and model weights. No Google
account, cloud API or external media lookup is involved.

When Ruby authentication is enabled, supply the **Ruby server key** through
`x-goog-api-key` on these routes. Ruby Bearer and `x-api-key` headers also work.
Query parameters never authenticate. Keep keys out of URLs. The example uses
a local server and sends the key through curl's standard input.

```sh
base=http://127.0.0.1:8080/v1beta/models
gem() {
    printf 'x-goog-api-key: %s\n' "$RUBY_API_KEY" |
        curl -sS -N -H @- -H 'Content-Type: application/json' "$@"
}
gem "$base"
gem "$base/ruby"
body='{"systemInstruction":{"parts":[{"text":"Be brief."}]},
       "contents":[{"role":"user","parts":[{"text":"What is 2+2?"}]}],
       "generationConfig":{"temperature":0,"maxOutputTokens":64}}'
gem "$base/ruby:countTokens" -d "{\"generateContentRequest\":$body}"
gem "$base/ruby:generateContent" -d "$body"
gem "$base/ruby:streamGenerateContent?alt=sse" -d "$body"
```

Send the complete history each time. No conversation ID is stored. A
`countTokens` request accepts plain `contents` or a nested
`generateContentRequest` with system instructions and tools. It prepares the
same prompt and returns `totalTokens` without decoding. Images can still
require vision processing. Use user parts like
`{"inlineData":{"mimeType":"image/png","data":"<base64>"}}` with a compatible
projector. PNG, JPEG and WebP inputs require a working backend decoder.
Never supply a URL or filesystem path. Ruby rejects `fileData`.

## Calling a function

```sh
gem "$base/ruby:generateContent" -d '{
  "contents":[{"role":"user","parts":[{"text":"Look up Paris weather."}]}],
  "tools":[{"functionDeclarations":[{"name":"weather","parameters":{
    "type":"OBJECT","properties":{"city":{"type":"STRING"}},"required":["city"]}}]}],
  "toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}
}'
```

Validate the returned `functionCall.args` in the client before deciding whether
to execute a function. Ruby never executes it. Append the returned model
content, then a user turn like
`{"role":"user","parts":[{"functionResponse":{"name":"weather","response":{"tempC":18}}}]}`.
Echo the call's `id` inside `functionResponse` when supplied. Without IDs,
reply in call order for repeated names. Supply every result. AUTO, NONE and
ANY are supported with compatible templates. ANY can restrict
`allowedFunctionNames` and needs an enforced tool grammar. No partial or
budget-interrupted calls are emitted as executable objects. VALIDATED counts as AUTO.

## Boundaries

- One text candidate. Sampling supports temperature, topP, topK, seed,
  maxOutputTokens, stopSequences, presencePenalty and frequencyPenalty.
  thinkingBudget 0 turns thinking off, a positive one limits it as on the
  [other APIs](clients.md#thinking-budgets), and thinkingLevel is the `reasoning_effort`. JSON output
  uses Ruby's JSON grammar. `parametersJsonSchema` and `responseJsonSchema` pass as they are.
- Fields that cannot change the answer are ignored: safetySettings, labels,
  includeThoughts, thought parts and signatures, propertyOrdering, mediaResolution.
- SSE uses JSON `data:` events separated by blank lines. Ignore keepalive
  comments. Append text deltas. The final event carries complete function
  calls, STOP or MAX_TOKENS and usageMetadata. EOF ends the stream.
  candidatesTokenCount counts Ruby generation tokens including any hidden
  reasoning. No thought text or signatures are supplied.
- HTTP errors use `error.code`, `error.status` and `error.message`. Check for
  an error object in the stream after HTTP headers have been sent. Unsupported
  features (a 400) include hosted tools such as Google Search, cachedContent, audio, video,
  image output, persistent sessions and multiple candidates.
- Model-free cases run with g9-api-test. For an already running text server
  with the combined test runner, opt in with
  `python3 tests/api81_smoke.py PORT --features gemini`. Set RUBY_API_KEY
  in the environment for checks of authenticated access and header isolation.

Google wire references for [generation and SSE](https://ai.google.dev/api/generate-content),
[token counts](https://ai.google.dev/api/tokens), [discovery](https://ai.google.dev/api/models),
[functions](https://ai.google.dev/gemini-api/docs/function-calling) and
[API keys](https://ai.google.dev/gemini-api/docs/api-key).
