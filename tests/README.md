# Release gate

`tests/release.sh IMAGE [--prev IMAGE] [--quick]` decides whether an image can ship. Run it through gpuq (on both GPUs: the split layer needs two):

    gpuq add -n gate --gpus 0,1 -- tests/release.sh ghcr.io/g0ldd1/ruby-gfx906:1.1.9-rc --prev ghcr.io/g0ldd1/ruby-gfx906:1.1.8

It writes `tests/out/<image>-<time>/SUMMARY.txt` (one PASS / FAIL / WAIVED line a check) and `results.jsonl`, and exits
non-zero if anything failed. No tag without a green SUMMARY in the release notes.

| Layer | What |
|---|---|
| A | the CPU test programs (`g9-*-test`, `g9-q4fuzz`), built from this tree; `harness_unit.py` (Ruby-Harness, built as a `.pyz`, against stub servers: every `/v1/models` shape, Ollama-like and Anthropic servers, modules and hooks, config and trust, redaction of `/issue` reports) |
| B | what is in the image: binaries, every `tune/*.tune` of the tree, entrypoint, `ruby-harness` and `chat`, labels |
| C | per model (`tests/models.conf`): golden replies at temperature 0, streamed = non-streamed, no special tokens or tool markup, finish reason, usage, thinking on, `/`, `/health`, `/v1/models`, `/metrics`, error format, keep-alive, a client hanging up mid-stream; `api.py`: the Ollama and Anthropic APIs (reply equal to the OpenAI one, streamed = non-streamed, a tool round trip, their error formats), `response_format` JSON schema (the reply must validate), `stop`, `tool_choice` by name, `/tokenize` + `/detokenize`; `sampler.py`: penalties change a repeating greedy reply and neutral ones do not, bad values are a 400, `reasoning_effort` maps every OpenAI level on the Qwen templates (conflicts and unknown values a 400) |
| R | embeddings and reranking: an `EMBED` + `RERANK` server (Qwen3-Embedding / Qwen3-Reranker 0.6B Q8_0 under `rag/models`) against llama-server on the same GGUFs (`tests/golden/rag-*.json`, `rag_check.py bless`): cosine >= min(0.999, llama.cpp CPU-vs-GPU noise), rerank order and scores, request formats; and in C, each chat server answers `/v1/embeddings` and `/v1/rerank` with 501 "not enabled" |
| SO | the models with one chat (`solo.sh`, `solo.conf`: NemoChonk, Nemotron Cascade-3): `solo_server.py`, tool calls at temperature 0 with thinking on, a short KLD against llama.cpp |
| F | the server log: the tune table loaded when the tree has one, no errors or warnings |
| D | per model, image and `--prev` one after the other: `tools.py` (287 tool-call requests: schemas, values, agent loops; no more failures than the last release), `agent.py` (answer, streamed call, answer after the tool result), `sdk.mjs` (the OpenAI JS SDK pi uses), `sdk-anthropic.mjs` (the Anthropic JS SDK with the server as its base URL), `chatdemo.py` (Ruby-Harness end to end: a read-only tool then the answer, write / run refused, the speed line, `n_ctx` on `/v1/models`, `/v1/diag`, `edit_file`, `AGENTS.md`, a tool from a module, a prompt file, `--continue`, `/model`, `--root`, `/issue`; its image check runs in E) |
| E | per model with a projector (`tests/gate.conf`): one image, two images, image after and before a long text; replies equal to the last release; Qwen: `video.py` (video input, exact checks of its own: no previous release has video) |
| G | greedy text equal to the last release, `--check-n` (passes of every width from 2 to 8 tokens equal one token at a time), short KLD under the bound in `gate.conf`; Qwen: prompts under 26 tokens equal to the last release; Qwen4: a prompt read between two parts of another (`nested_read.py`); Qwen: `--mtp 3` greedy text equal to `--mtp 0` |
| H | pp512 and decode at MTP 0 and 1 on a cool GPU, best of two each; 5 % or more below the last release fails; Qwen3.8 also at MTP 3 (adaptive depth) |
| I | Qwen4: a ~200K-token streamed prompt with host KV (keep-alives, no silence over 25 s), a 4-slot soak (concurrent replies equal to solo ones), an 8-slot soak, a main chat beside three subagents, and beside one with host KV (`bench/agent_slots.py`: replies equal to solo ones, no pause over 1.5 s), and prompt checkpoints spilling to host RAM under `docker --memory=8g` (the server stays up, a repeated chat gives the same reply); a regression check only: a failing pinned allocation (PR 16) could not be forced here (a memory limit does not fail it, a memlock limit stops the server loading); `resume_image.py`: with 2 slots, a projector and chat resume, text chats kept in host RAM come back on slots that have read an image, not read again and with the replies of their first read |

| P | every server of the gate: its own "slow step" lines (Qwen engines); a step of the writing chats over 1.5 s fails (not under I's memory limit) |
| M | model management (`models_test.py`): `ruby pull --dry-run` picks on 1x16, 1x32, 2x16, 2x32; downloads from a fake hub (resume, sha256, token not redirected, registry); `ruby serve` with fake backends (two models together, least-recently-used unloading, streaming, busy model kept, errors); full gate: the router with real g9-servers, two models on one card and switching |
| S | layer split (`G9_SPLIT=1,0`) with both cards capped at 16 GB (`G9_VRAM_LIMIT_GB=16`): C's golden replies for Qwen3.8 and Qwen4 (Qwen4 Q4_K_XL needs both cards at 16 GB); Qwen4 split with 4 slots (the pipelined decode): concurrent replies equal to solo ones. The row split (`G9_RSPLIT=0,1`) and `G9_CARDS=0,1`: the golden replies and the same 4-slot check |

`--quick` runs A, B, C, F and M without its GPU part (about 25 min). The full gate needs `--prev` and runs everything (a few hours). D and I
need node and the OpenAI and Anthropic JS SDKs (`G9_TEST_NODE`, `G9_TEST_OPENAI`, `G9_TEST_ANTHROPIC`).

Rules:

1. **Exact, not "contains".** Golden replies (`tests/golden/<model>.json`) are compared byte for byte. When an engine
   change moves the numerics, re-bless with `--bless`, read the diff, and commit the new goldens with the change.
2. **Every check has been seen to fail.** The gate is proven on old images with known bugs (`tests/README.md`, below).
3. **Can't run = FAIL.** A missing model, a server that does not come up, a request that errors: all FAIL.
4. **Clean GPU in and out.** Before and after every server: no test containers, VRAM under 1 GB.
5. **Known failures go in `tests/waivers.txt`** with a reason and an expiry; they show as WAIVED.

## Proven on

| Image | Known bug | Gate result |
|---|---|---|
| 1.1.8 | none known | PASS |
| 1.1.7 | Qwen4 tune tables missing from the image | FAIL: B.tune-tables, F.qwen4.tune-loaded |
| 1.1.6 | same, plus Inkling leaks `<\|end_message\|>` | FAIL: the two above + 12 Inkling golden/no-markers checks |
| 1.1.5 | same as 1.1.6 | FAIL: same 14 checks |

Run 2026-12-08 with `tests/out-proof.sh` (quick gate, all three models).

## Both GPUs at once

The gate can run as three jobs to finish in about half the time: one a GPU, each with its own models, port, output
folder and container label, then the split layer on both cards.

    O=tests/out/2.0-rc-$(date +%m%d-%H%M)
    a=$(gpuq add -n gate-q4 --gpu 0 -e G9_GATE_LABEL=g0 -e G9_TEST_PORT=18190 -e G9_GATE_NO_S=1 --           tests/release.sh IMG --prev PREV --models qwen4 --out $O/gpu0)
    b=$(gpuq add -n gate-rest --gpu 1 -e G9_GATE_LABEL=g1 -e G9_TEST_PORT=18191 -e G9_GATE_NO_S=1 -e G9_GATE_COMMON=0 --           tests/release.sh IMG --prev PREV --models qwen38,inkling --out $O/gpu1)
    gpuq add -n gate-split --gpus 0,1 --after $a -e G9_GATE_LABEL=s -e G9_GATE_ONLY_S=1 --           tests/release.sh IMG --prev PREV --out $O/split

The release passes when all three SUMMARY.txt files end in GATE PASS (the third job starts only if the first passed:
check the second's SUMMARY too).

## Against recorded figures

A patch release can leave out what its diff does not touch: `G9_GATE_SCOPE=tests/scope-2.1.1.conf` (each skipped check gets a
SKIP line with its reason in SUMMARY.txt), with `G9_GATE_RECORDED=DIR`, the previous release's gate output, to compare texts with.

`G9_GATE_PAPER=tests/paper-1.1.8.conf` compares tool-call failures and speed with the previous releases recorded

## Against recorded figures

`G9_GATE_PAPER=tests/paper-1.1.8.conf` compares tool-call failures and speed with the previous release's recorded
figures instead of running its image again (a check with no figure in the file still runs the previous image). Greedy text and vision replies still run the previous image (a few
minutes). The speed figures come from bench/results.csv, measured on a cool GPU at the same cap.
