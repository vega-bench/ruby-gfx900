# Card tests

Correctness tests for work that comes after 2.2.2. They need one graphics card and run through gpuq; none of them submits a job, and only
`lookup_copy.py` reports a speed. **None has run on a card yet.** Each has `--dry-run`, writes `SUMMARY.txt` and `result.json`, and exits 0 PASS, 1 FAIL,
3 INCOMPLETE.

| Script | What it answers | Tree it needs |
|---|---|---|
| `qualify.py FEATURE --quant Q` | one kernel switch off against on: logits, replies with MTP, two chats, tools, memory, and which kernels really ran | a build with that switch: r27 (PR 66), r25 (PR 69), penalty (PR 64), q6exact (PR 76), fast (`G9_FAST`), or all of them (combined). `quant` runs the 2.2.2 switches on the other five files: a short check, the full one only on UD-IQ3_XXS |
| `api_tools_live.py` | the four APIs, cancelling, cache isolation, tool calls, the ruby tools and Codex on a live server | this branch or later |
| `spec_observe.py` | tokens drafted, accepted, rejected and emitted per MTP cycle | any |
| `tool_prefix.py --model 4b` | Qwen3.5: the turn after a tool call reads only what is new, and the first turn keeps every bit | this branch or later |
| `glimmer_two_cards.sh OUT` | Muse Glimmer on two cards: the split head and drafter give the plain split's replies | this branch or later, two cards |
| `memory_live.py leave\|memory\|split` | a client that leaves an unstreamed reply; the memory check before loading against what the cards held, with adapters, KV in RAM and two cards; an embedding request without room; gate matrices of two types | 2.2.4 or later; `split` needs two cards |
| `share_live.py --model GGUF [--split]` | Muse Glimmer chats that take a prompt start from each other (`G9_GL_PREFIX_SHARE=session`) answer as each does alone; nothing crosses private sessions | 2.2.4 or later; `--split` needs two cards |
| `split_cancel.py` | Qwen3.8-27B on two cards (`G9_TSPLIT`): how long the cards work for a client that left mid-prompt, and that the next replies equal a fresh server's | this branch or later; two cards |
| `lookup_copy.py --quant Q` | copying after an edit (`G9_LOOKUP_TRAIL`) off against on: the same text for an edit, a rename, `grep -n`, a patch, a picture and two chats, then the speed of the four files | this branch or later |
| `launch_args_safety.py --lib FILE` | whether launch arguments in card memory change text, leak or hang | any, plus the library |

`qualify.py --part soak` runs `do/soak.py` with the switch on. One soak per quant on the combined build stands for all features only when
`qualify.py combined` has passed there: a feature whose kernels did not run in it gets its own soak. `observe.so` (`build.sh`, CPU only) counts the kernels a program launches.

Tests of the tests, without a card: `selftest.py [ANY_FILE]` (a stand-in engine; planted mistakes must be found) and
`api_tools_live.py --testbed build-testbed/g9-testbed` (the CPU test server).

The model files and the MTP head are pinned by sha256 (`card.py`). The separate head is the default; `--head none` tests the built-in one, and every server run checks from the log that this is the head it loaded.
