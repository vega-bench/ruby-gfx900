# Several tool calls at once

`parallel_tool_calls` works on `/v1/chat/completions` and `/v1/responses`: `true` allows several calls in one reply, `false` at
most one, and leaving it out follows the model's chat template. Ruby never runs a tool.

Two things are always on:

- Results sent back in another order than the calls are put in call order for the model, because the chat template shows
  them without their ids.
- On `/v1/responses`, a reply that breaks after a whole call was sent ends as `completed` with the whole calls. Codex runs
  each call as it is done, and would run it again after a failed reply.

## All calls or none: `G9_TOOL_BATCH=1`

By default the calls of a streamed reply go out while the model writes them. With this switch they are held until the reply
has ended, checked, and sent together. If one of them is broken, cut by the token limit or names a tool you did not offer, none
is sent and the reply is an error (cut by the limit: a reply without calls).

```sh
docker run ... -e G9_TOOL_BATCH=1 ghcr.io/g0ldd1/ruby-gfx906 ...
```

Use it when your client starts tools before the reply has ended and half a batch would do harm. The price: the arguments
of a long call (writing a whole file) are not shown while they are written. Text and reasoning still stream, and keep-alives
are sent. It applies to `/v1/chat/completions` and `/v1/responses`. The history you send is never checked or refused.
