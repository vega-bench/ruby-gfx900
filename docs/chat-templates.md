# Your own chat template

A chat template turns messages, tools and earlier reasoning into the text the model reads. Every GGUF brings its own, and Ruby uses that by default.
You can replace it, for example for a fine-tune whose file has the wrong one. Thanks to [@glock2how](https://github.com/glock2how) for
[#95](https://github.com/G0ldd1/ruby-gfx906/pull/95).

## Use a file

Put the template in your models folder and add this to your usual `docker run`:

```bash
-e CHAT_TEMPLATE_FILE=my-template.jinja
```

Without Docker:

```bash
g9-server my-model.gguf --chat-template-file my-template.jinja
```

The log confirms it:

```
g9: chat template override active: my-template.jinja (4312 bytes)
```

The server doesn't start if the file is missing or empty.

## All the settings

| `g9-server` | Docker | What it takes |
|---|---|---|
| `--chat-template-file FILE` | `CHAT_TEMPLATE_FILE` | A Jinja file. In Docker: a name in `/models`, or a full path |
| `--chat-template VALUE` | `CHAT_TEMPLATE` | The Jinja text itself, a path, or `chatml`. Any other name is refused (2.2.3 sent the name to the model as the whole prompt) |
| `--chat-template-kwargs JSON` | `CHAT_TEMPLATE_KWARGS` | Default values for the template's own options |

In Docker, `CHAT_TEMPLATE_FILE` wins when both are set.

## Default template options

Many templates have options, such as whether to think. This sets them for every request:

```bash
g9-server MODEL.gguf --chat-template-kwargs '{"enable_thinking": false}'
```

A request can still send its own `chat_template_kwargs`, and those win. A `null` counts as not sent. The value has to be a JSON object, and
`enable_thinking` has to be `true` or `false`.

## Before you rely on it

- **Tool calls.** Try one first. A template that asks for another tool format than the model was trained on can break them.
- **Thinking.** If reasoning shows up in the answer, the template and the model don't match.
- **Prompt reuse.** A template that changes earlier turns, or writes the time into the prompt, makes Ruby read the chat again on every turn.
  [`ruby top`](utilities.md#top) then shows a low `REUSED` number.

To go back to the model's own template, leave the setting out and restart the server.
