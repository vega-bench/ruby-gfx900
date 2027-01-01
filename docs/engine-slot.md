# Plugging an engine into Ruby

An engine written for one model file on one kind of card can run behind Ruby's server. Ruby keeps the APIs, chat templates, tool
calls, stop strings, slots, queue and streaming. Ruby picks each token, or the engine keeps [its own generation loop](#an-engine-with-its-own-generation-loop).

Ruby comes with no such engine. The plug-in point has been tested on a card with a private one for Qwen4. The other models, and an engine's
own loop, have only been tested on the CPU with a made-up engine that writes each model's real format.

## What the server does

At the start it looks at the file and the card and asks each registered engine whether it takes them. The first that does and loads
runs. If none does, or loading fails, Ruby's own engine runs as always, and the log says why.

| Option | Meaning |
|---|---|
| `--engine auto` | The default: engines that are on by default (rank above 0), the highest rank first |
| `--engine NAME` | This engine, also when it is not on by default |
| `--engine off` | Ruby's own |
| `--engine-check` | Test the engine's rules, print the result and end |

`G9_ENGINE` sets the same as `--engine`.

A plugged-in engine is not used with `--mmproj`, `--adapter`, `--lora`, `--kv tq4`, `--dflash`, `--chat-resume`, `--sys-checkpoint`, `--edit-checkpoint`, two
or more cards, or `G9_KV_HOST`. Text only, so no images either.

It works for every chat model Ruby runs: Qwen4, Qwen3.8, Qwen3.5, Muse Glimmer, NemoChonk, Nemotron Cascade-3, Inkling, Gemma 4 and Flint. Each of
them writes its thinking, tool calls and message ends in its own way. Ruby handles that, so an engine only returns the model's tokens. A model
Ruby cannot read at all needs its configuration added first. Clef and the embedding models don't write replies, so they have no slot.

## What an engine writes

A folder `engines/NAME/` with its code, assembly and licence as they are, and an `engine.cmake`:

```cmake
target_sources(g9-server PRIVATE ${CMAKE_CURRENT_LIST_DIR}/plug.cpp)
```

`plug.cpp` implements `g9plug::Engine` from [`src/engine/engine.h`](../src/engine/engine.h) and registers it:

```cpp
#include "../../src/engine/engine.h"
static g9plug::Offer check(const g9plug::Want & w) {
    if (w.print != "0123456789abcdef") return {"another file"};
    if (w.card.isa != "gfx906" || w.card.vram_free < NEEDED) return {"another card, or too little room on it"};
    if (w.slots > 1) return {"one chat at a time"};
    return {"", w.ctx_given ? w.n_ctx : std::min(w.n_ctx, 32768)};
}
static std::unique_ptr<g9plug::Engine> load(const g9plug::Want & w, const g9plug::Offer & o) { return std::make_unique<Mine>(w, o); }
static g9plug::Register r({"mine", g9plug::API, 0, check, load});
```

Build Ruby as usual (`docker build -t ruby .`, [quick start](quickstart.md)); every folder in `engines/` with an `engine.cmake` is
included. It is ordinary CMake: C++ and HIP files need nothing more, assembly needs `enable_language(ASM)`, and extra flags go there too.

`Want::print` identifies the file's layout: architecture, sizes and every tensor's name, type, shape and place. Fine-tunes saved the
same way share it. The log prints it whenever an engine was asked.

| Call | What it does |
|---|---|
| `read` | Reads the next chunk of a prompt |
| `step`, `commit` | Runs the next token with drafts after it, for one or more chats; keeps the ones that were right |
| `logits`, `top` | Whole rows, or their largest values. Sampling is the server's |
| `draft` | Guesses the next tokens, by whatever means the engine has |
| `can_go_back`, `go_back` | Keeps the start of a chat when the next prompt shares it |
| `save`, `load` | A chat's state to host memory and back, for models that cannot go back |

`--mtp N` holds in every case: Ruby never asks for more than N drafts, whatever `Info::drafts` says.

Only `read`, `step`, `commit`, `logits`, `go_back` and `info` are required.

An engine without HIP sets `Info::own_gpu`: the server then makes no HIP call in that process, neither before the choice nor later.
The server and the engine share one process, so a crash in one ends both.

## An engine with its own generation loop

By default Ruby asks for every step: it samples a token, asks for drafts, checks them and says which to keep. An engine that already
does all that can keep its whole loop, with token selection, drafting, verification and rollback on the card. Ruby still does the
APIs, chat templates, streaming, stop strings, cancelling and the queue.

It is off by default. To use it, name the engine on the command line and set the switch:

```sh
G9_ENGINE_LOOP=1 g9-server MODEL.gguf --engine NAME --slots 1
```

The aim is at least 99 % of the engine's speed on its own. That has not been measured: no real engine has run through this loop yet,
only the made-up one in the CPU tests.

### When Ruby calls it

All of these must hold. Otherwise the same engine runs with Ruby's ordinary loop, so `step` and `commit` must work too.

| | Needed |
|---|---|
| Start | `--engine NAME` (not `auto` or `G9_ENGINE`), `--slots 1`, `G9_ENGINE_LOOP=1` |
| Engine | implements `g9plug::NativeLoop` |
| Request | temperature 0, no penalties, no log probabilities, no grammar (tool calls and JSON output can use one), no fill-in-the-middle, no thinking budget |

A thinking reply without a budget is fine; `G9_THINK_ROOM=1` sets one. The log says at the start when the switch is set but cannot be
used, and `native loop completed` after each reply that used it.

### What it must do

Ruby reads the prompt through `read`, including what it can reuse of the last one, then calls
`generate_native(request, sink, result)` once, on the engine thread.

1. **Pick** the largest logit; of equal ones, the lowest token ID. The first token comes from the row of the last `read`.
2. **Limits.** Make at most `request.drafts` guesses a round, 0 for none, even if `Info::drafts` is higher. Stay inside the context:
   the tokens held, the pending one and its drafts must fit in `Info::n_ctx`. `request.max_new` is the longest reply.
3. **Push** verified tokens only, in order, one `sink.push(token)` each, the end token too. `true`: keep it and go on. `false`: the
   reply ends here. Push nothing more.
4. **Check `sink.cancelled()`** before each round, and return soon when it is true.
5. **Leave the state** holding the prompt and exactly the tokens `push` returned true for. The last one, for which it returned false,
   is not in it, nor is any draft after it. That includes the draft model's own state. The next message continues from there.
6. **Report** in `result`: `committed`, the tokens kept; `cycles`, the rounds that made at least one guess; `proposed`, all guesses;
   `accepted`, the guesses that were right and kept. Then return true.

Return false to turn a request down, only before any change of state, `push` or count: the ordinary loop then takes it. Throw
`std::runtime_error` on a fault. Ruby then ends that request with an error, empties the slot and does not retry.
Ruby also ends a request whose counts break these rules. The sink is valid only during the call.

### Example

`pick`, `guess`, `run`, `right` and `keep` stand for the engine's own code.

```cpp
class Mine final : public g9plug::Engine, public g9plug::NativeLoop {
    // info(), read(), step(), commit(), logits(), go_back() ... as above

    bool generate_native(const g9plug::NativeRequest & q, g9plug::NativeSink & sink, g9plug::NativeResult & out) override {
        int32_t next = pick(q.slot);                        // from the row of the last read()
        if (!sink.push(next)) return true;                  // a reply of one token: nothing was kept
        while (!sink.cancelled()) {
            const int room = info().n_ctx - held(q.slot) - 1;
            const int n = guess(q.slot, next, std::min(q.drafts, room));   // 0 .. that many
            run(q.slot, next, n);                           // `next` and its drafts, one pass
            const int ok = right(q.slot);                   // drafts that match the model's own choice
            if (n > 0) { ++out.cycles; out.proposed += n; }

            keep(q.slot, 1);                                // `next` was pushed with true: it stays
            ++out.committed;
            for (int i = 0; i <= ok; ++i) {                 // the right drafts, then the model's token after them
                next = choice(q.slot, i);
                if (!sink.push(next)) { drop_rest(q.slot); return true; }
                if (i < ok) { keep(q.slot, 1); ++out.committed; ++out.accepted; }
            }
            drop_rest(q.slot);                              // wrong drafts, also from the draft model
        }
        return true;                                        // cancelled: Ruby empties the slot
    }
};
```

[`tests/testbed/fake_plug.h`](../tests/testbed/fake_plug.h) is a complete engine with such a loop.

### Test it

```sh
# your engine, with the model and draft head it will serve, on the card
G9_ENGINE_LOOP=1 g9-server MODEL.gguf --engine NAME --slots 1 --engine-check

# Ruby's side, without a card: needs CMake, Ninja, a C++ compiler and Python 3
bash tests/testbed/build.sh
python3 tests/testbed/plug.py --model MODEL.gguf   # the file your engine is for
```

`--engine-check` compares the loop with plain greedy steps, without drafts and with as many as `--mtp` allows. It ends replies at several
lengths, cancels some, checks the counts and compares the next row of logits bit for bit. The CPU tests read only the tokenizer and
chat template from the file; they say nothing about speed.

Log probabilities switch to the ordinary loop, so `tests/engine_match.py` does not test this one. Compare plain greedy replies with
the switch on and off, and look for `native loop completed` in the log.

## Before it is on by default

1. `g9-server MODEL.gguf --engine NAME --engine-check --slots N` passes. It tests bit for bit that drafts, going back, saved states and
   other chats never change a reply.
2. `tests/engine_match.py` passes against `--engine off` on the same file and card. It compares the replies with Ruby's own.
3. The release gate passes with the engine on: tools, agents, long chats, several slots.
4. It is faster in the same test, on the same card at the same power.

Then its rank goes above 0. Of two engines for one file, the faster one gets the higher rank. `--engine off` stays.

`tests/testbed/plug.py` tests the server's side on the CPU; `tests/testbed/fake_plug.h` is a complete small example.
