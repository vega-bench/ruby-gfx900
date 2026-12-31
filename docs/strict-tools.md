# Strict tool arguments: `G9_STRICT_TOOLS=1`

Off by default: `strict` on a tool is then ignored, as before. With the switch, a call to a tool with `strict: true` is only sent
if its arguments match the tool's schema exactly. It works on `/v1/chat/completions` and `/v1/responses`.

```sh
docker run ... -e G9_STRICT_TOOLS=1 ghcr.io/g0ldd1/ruby-gfx906 ...
```

```json
{
  "model": "ruby",
  "messages": [{"role": "user", "content": "Look up parcel 24"}],
  "tools": [{"type": "function", "function": {"name": "lookup", "strict": true,
    "parameters": {"type": "object",
      "properties": {"parcel": {"type": "integer"}, "unit": {"type": ["string", "null"]}},
      "required": ["parcel", "unit"], "additionalProperties": false}}}]
}
```

On Responses, `strict` belongs on the tool itself (`{"type": "function", "name": "lookup", "strict": true, ...}`).

## What is enforced

- Objects need `properties`, `additionalProperties: false`, and `required` naming every property. Also: arrays with one `items`
  schema, strings, booleans, numbers, integers, `null`, a type with `null`, `anyOf` below the root, and `enum`. At most ten
  levels and 512 schema nodes in a request.
- Any other schema (`$ref`, `pattern`, `format`, number limits, `default` and so on), and any model without a tool grammar
  for the request (Inkling with `tool_choice: "auto"`; `G9_TOOL_GRAMMAR=0`), runs as an ordinary tool. The server log says so
  once a tool: `strict is not enforced for tool NAME`.
- Calls are held until the reply has ended, as with [`G9_TOOL_BATCH`](tool-batches.md). A call that does not match gives an error and
  no call at all: HTTP 500, or an error event in a stream. A reply cut by the token limit has no calls.
