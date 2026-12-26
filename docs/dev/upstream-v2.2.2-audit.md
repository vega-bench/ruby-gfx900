# Upstream v2.2.2 audit (G0ldd1/ruby-gfx906)

What upstream has added since our last sync, what of it is already here, and what to port to `gfx900-mi25`.

- Ours: `7346b14` (v0.14). Upstream: `f1cfe90` (2026-12-24); the tag `v2.2.2` is `d8234c0`, and the 12 commits after it change README, charts and docs only.
- Merge base: `fca6b04` = v2.2.1. `git log HEAD..upstream/main` lists 115 commits: 22 merges, 36 docs-only, 57 that touch code, tests or build files. All 57 are below.
- That list overstates the gap. Ten of them came here as cherry-picks or ports with new hashes, so they still show up.

How it was done: every diff of the 57 was read; "already here" was decided by the code in the tree, not by commit titles; conflicts come from simulating each cherry-pick (`git merge-tree --merge-base=C^ HEAD C`). **No C++ or HIP was built and nothing ran on a GPU for this audit.** Speeds quoted are upstream's, on an MI50. Statements about gfx900 cost are read from the code and marked as estimates.

## Summary

| | What | Commits | Conflict |
| :--- | :--- | :--- | :--- |
| **P0** | Router: check key and framing before reading a body, 100 MiB limit | `1a06211` + `7a946c1` | none |
| **P0** | Harness: the approval prompt shows the whole command | `aa18ddc` | none |
| **P0** | `G9_LOGIT_HASH=1` | `bd27c1a` + `8de0a08` | none |
| **P0** | Clef-2: 128 fields / 256 options, `--host`, rejection log | `b00c2ab` `20c6ff3` `2453a3c` `4144f5c` | docs only |
| **P0** | CMake: choose the HIP target before `project()` | `d06486c` | by hand, 5 lines |
| **P1** | Reachable on two MI25s: R13_GDN, R13_ATTN, Inkling expert grouping | `e62ad1c`; `fbcb06a` `bc3662d` `2e53166` | low to medium |
| **P1** | Needs a one-card Qwen4, which 16 GB cannot hold: R12, R17, R19, R20, R22, R23 | see below | high |
| **Skip** | Here already, replaced by ours, or gfx906 only (`G9_FAST`) | see below | - |

**The main point for v0.15:** almost all of 2.2.2's Qwen4 speedup (upstream: +14.6 % on UD-Q4_K_XL, +11.1 % on UD-Q5_K_XL, one MI50 at 150 W) sits behind `!split_ && !comm_ && !rs_`. Qwen4 does not fit one 16 GB card ([models.md](../models.md)), so on MI25s it always runs with `G9_RSPLIT`, where those paths never run. Porting them as they are would add about 16,000 lines and gain nothing. Upstream itself says that two-card runs are as before.

## P0: port now

### Router request validation: `1a06211`, tests `7a946c1`

`scripts/ruby_router.py`, `tests/models_test.py`. Both apply cleanly in this order; our router file is identical to the parent of `1a06211`.

Our `do_POST` calls `read_body()` **before** `authorized()`, and `read_body()` has no limit: anyone who reaches the port can make the router buffer any amount without a key. It also accepts `Transfer-Encoding` together with `Content-Length` and leaves unread bytes on a kept-alive connection, where they can be taken for the next request. Upstream answers 401, 400 or 413 first and closes the connection. This is the most important item here.

### Harness approval preview: `aa18ddc`

`harness/ruby_harness/{core,tools}.py`, `tests/harness_unit.py`. Applies cleanly.

Our approval prompt for `run_command` shows only the first 300 characters of the raw arguments, before module hooks change them. A longer command can hide its end from the person approving it. Upstream shows the final arguments in full, with terminal control characters escaped.

### Logit hash: `bd27c1a`, `8de0a08`

`tools/g9-gen.cpp`, 6 lines. Clean as a pair (`8de0a08` alone conflicts because it edits `bd27c1a`). `e256e92` and `249c3b1` are the same two changes again on another branch: do not take both.

`--check-n` compares a build with itself. The hash compares two builds or two settings, which is what a gate on a new kernel needs. `tune/autotune.py` uses it as soon as the binary holds the name. It covers Qwen's `--check-n` only; our Glimmer `--check-n` has its own code and would need the same lines.

### Clef-2: `b00c2ab`, `20c6ff3`, `2453a3c`, `4144f5c`

`tools/{clef-api.h,clef-options.h,clef-server.cpp,g9-clef-test.cpp}`, `tests/clef_records.py`. The code applies cleanly; only `CHANGELOG.md` and `models/clef-2/README.md` conflict. Our Clef files are unchanged since v2.2.1, and Clef-2 runs on one 16 GB card.

Take all four: `2453a3c` alone writes the reason of a rejection to the log, and `4144f5c` makes that line generic so that no request content gets there. The server has no API key: keep the loopback default and say so where `--host` is documented.

### HIP target order: `d06486c`

`CMakeLists.txt`, `tests/hip_targeting.py`. Port by hand; keep our `GPU_TARGETS` / `AMDGPU_TARGETS`.

Our file picks the target after `project(... HIP)` and falls back to `gfx906` when neither of our two variables is set. So the standard `-DCMAKE_HIP_ARCHITECTURES=gfx900` is silently replaced by gfx906. Upstream decides before `project()` and respects the standard variable. The rest of upstream's change (`RUBY_HIP_ARCH`, `d3a3cbf`) duplicates `GPU_TARGETS`: skip.

## P1: measure on MI25 first

### Reachable on two MI25s

| Item | Commits | Files | Why it might help, and the risk |
| :--- | :--- | :--- | :--- |
| `G9_R13_GDN` | `e62ad1c` | `qwen35.hip` | The verify scan as one chunk: no loop over chunks, no state write, 32-bit indices. No `v_dot4`. Its guard has no split condition, and our `layer_gdn_n` runs the same scan on each rank at 2 or more columns. Conflicts in `qwen35.hip` are small. **Try this one first.** |
| `G9_R13_ATTN` | `e62ad1c` | `qwen4_batch.inc` | Unrolled Q staging in the dense batch attention. Holds for a rank's 8:1 heads as well. Only while attention is dense (short contexts). Our `k_attn_split_b` has an extra argument for decode graphs. |
| `G9_INK_GROUP_MASK` | `fbcb06a` `bc3662d` `2e53166` (test tool: `968603e`, clean) | `mv.hip`, `mv.h`, `inkling.hip`, `ink_group_options.h` | Reads an expert once for 2 to 8 Inkling writers that picked it. Uses the `fast_sb` readers, not raw `v_dot4`, but it was tuned for gfx906 registers (`2e53166` adds a barrier to limit SGPR pressure). Up to four copies of the reader in one kernel: check its size against Vega 10's 32 KiB instruction cache and for spills. Our `mv.hip` is split into units, so it needs placing by hand. |
| `G9_R19_CAP` | `eca0b98` | `mv_r19_cap.inc`, `r19.h` and call sites | Asks for more LDS so that fewer groups run at once. The table is by matrix shape as measured on an MI50; a rank's halved shapes miss most of it. The idea is sound for Vega 10 (same 64 KiB LDS a CU, half the memory bandwidth), the numbers are not: it needs its own sweep. Never on a kernel whose blocks wait for each other, which includes every row-split exchange. |

Useful with any of these: the `G9_MTP_VERIFY_CHECK` part of `bc4ac77` (`tools/g9-gen.cpp`), a hash of the real MTP verify logits, with a mode that cancels a verify and retries.

Also test-only: `1a483bc` + `cc30445` (`tests/glimmer_server.py`), an OpenAI-API contract test of Muse Glimmer. A new file, so no conflict, but it was written for one slot and CPU vision and must be run against ours.

### Closed on a split

These cannot run under `G9_RSPLIT` or `G9_SPLIT`, by their own guards or because they build on R8 or R11, which are closed there. Each would have to be rewritten for our `TsComm` row split and its halved shapes first.

| Item | Commits | What it does | gfx900 notes |
| :--- | :--- | :--- | :--- |
| `G9_R12_DOWN` | `76f1703` `adf3388` | Staged loads in the packed expert down projection, 2 to 5 columns | Needs `G9_R11_PACK`. Clean as a pair, no `v_dot4`. |
| `G9_R17_COMMIT` / `KV` / `ATTN` | `c82ca31` `bc4ac77` | Fewer launches an MTP cycle: state commit and PLE history in one, paired K/V, fused combine for 6 to 8 columns | Fewer launches is the part most likely to carry over: the best candidate to rewrite for the row split. **Take `bc4ac77` with it.** `G9_R17_HC` in `c82ca31` makes workgroups wait on each other without a limit; `bc4ac77` removed it. |
| `G9_R19_IC` | `eca0b98` | Rolled loops, smaller code | Aimed at the instruction cache, so the idea suits Vega 10 even better. Its GDN part asks for 16:32 heads; a rank has 8:16. |
| `G9_R19_HEAD` | `eca0b98` | Q8_0 head in assembly, weight loads one bank ahead; a 204 MiB copy of the draft rows | **Does not assemble for gfx900**: literal `v_dot4_i32_i8`. The copy is a lot on a card with little room left. |
| `G9_R20_GDN` / `ATTN` | `4fb396a` | Qwen4's sizes as constants, fewer barriers | No `v_dot4`. Assumes the full head counts and a 12288-row stride. |
| `G9_R22_SEG` | `7247296` | Q8_0 projections in assembly with the next bank in flight; 15,567 generated lines | **Does not assemble for gfx900** (4,096 `v_dot4`), and `CMakeLists.txt` builds it always, so taking it breaks our build. Matches only 2048 x 12288 / 8192 and 4096 x 2048 matrices, not a rank's halves. |
| `G9_R23_QGRID` | `082b6f9` | Q, K, V and index key in one launch | Includes `mv_r22.hip`, so the same `v_dot4` problem. Needs R8. |
| `G9_R23_TAIL4` | `082b6f9` | Prompt experts padded to 4 rows, not 8 | Needs R11. Our MoE prefill has its own tail code (`mmqk_pk.inc`). R11's reader already gave wrong prompt logits here once (`fd4f5b8`): run `--check-pf`, as `--check-n` does not see this path. |

On instruction size: our `g9_sdot4` needs 6 instructions and 48 bytes where gfx906 needs one of 8 bytes. A static count of the R22 generator gives 32 dots a loop at one column (about 1.5 KB of dots on gfx900) and 192 at six (about 9 KB). So R22 by itself should fit in 32 KiB (estimate); the cost to fear is the extra arithmetic and three scratch registers. The transferable idea is requesting the next weight bank before using the current one, better tried in our own `mv_gfx900.hip`.

Merge commits that hold the final shape of these paths: `4578ab8` (R17), `c950023` (R19 with R12), `cfb4609` (R22), `1715710` (R23 with R17), `a9e4f19` (R20 with R17). Port from the state after `218152f`, not from the single commits.

## Skip

### Already here

| Upstream | Ours | Subject |
| :--- | :--- | :--- |
| `5adc5b6` `53e2b88` `64ccbc5` | `436e168` `4f1aa5b` `4b6256d` | ROCr 1.22 / ROCm 10.4 startup. `src/core/device.h` and both tests are identical. |
| `69aab2f` | `fba0990` | Client disconnect in the row-split `forward_n` prefill (#57). `tests/row_abort.py` is our own version. |
| `52b78ff` `5757f7d` | `f3d6b11` `b91617a` | Qwen4 text resume after an image (#82) and its controls. Test files identical. |
| `1049db9` `c789041` | `daf2d7d` `393389c` | `G9_TOOL_CHECKPOINT`, off by default |
| `83f546b` `9d27d74` | `4d22f8e` `979d701` | First-turn system prefix for 4B / 9B vision chats, and its test |

One difference in #82: our `seq_regions()` still returns nothing on a layer split, because `G9_SPLIT_RESUME` (`d341ba5`, before 2.2.0) is not in our tree. That is on purpose, with the other `G9_SPLIT` scheduling switches and upstream's `rs_*.inc` kernels; the message of `d1b5144` gives the reasons. `git log HEAD..upstream/main` can never show those, so look there first when an upstream switch is missing.

### Replaced by our own

| Upstream | Why |
| :--- | :--- |
| `e9a8d3e` `eae89df` `fd60af6` `fa96c87`, merge `fa78cc1`; `bb5042f` `60cf76f` | Muse Glimmer 1.5 as we sent it (#60 to #63). Ours is waves ahead. Conflicts in up to 16 files each. |
| `1a2dae0` + `tests/fit_row_cpu.py` | Row split memory check a card (#79). `d6d4add` does the same through `rs_config`, and also counts host KV and the MTP head's cut tensors. The test is tied to upstream's functions; its cases are worth copying. |
| `d3a3cbf` | `RUBY_HIP_ARCH`: we have `GPU_TARGETS`. |
| `a856c45` `beea559` | Guards and comments for `rs_hc*`, `rs_pf`, `rs_out`, `rs_ffn3`: files we do not have. |

### gfx906 only, or no use here

| Upstream | Why |
| :--- | :--- |
| `f242ad9` `a33932b` `90eace4` `dfaaf7f` `9acbfb0` (`G9_FAST`) | `fast_device()` returns false for any arch but gfx906, and `fast_single()` for two cards, so on MI25s it can only be a no-op. It also conflicts in up to 9 files. If we want one switch for a measured set, export it from `tune/autotune.py`. |
| `302d83c` (`G9_Q6_STATIC_PAIR`) | A prototype, off upstream, closed on a split and with a tune table. |
| `4d3a944` `eefaa46` `742f405` `9eb2020` `862df07` and the 36 docs-only commits | Upstream's README, figures, image tags, release notes. |

Do not turn on `G9_R5_ROUTER` and `G9_R6_HC` together: upstream saw a long Q5 rewrite stall with both and has not found the cause. Both are in our tree, off, and closed on a split; the tuner never combines them.

## Order of work

1. `git cherry-pick 1a06211 7a946c1 aa18ddc bd27c1a 8de0a08`: clean as a series. Tried on an export of the result, on Linux without a GPU: `tests/models_test.py --only router --no-gpu` passes (28 checks, 0 failed). `tests/harness_unit.py` passes its first 71 checks, upstream's two new approval checks among them, then times out in its `--issue` step; our tree without the port stops at the same step after 69. The `g9-gen` part was not built.
2. `git cherry-pick b00c2ab 20c6ff3 2453a3c 4144f5c`: keep our CHANGELOG, merge the Clef README. Then `g9-clef-test`.
3. The CMake order by hand, with a build at `-DCMAKE_HIP_ARCHITECTURES=gfx900`.
4. `G9_R13_GDN` behind its switch, then on two MI25s: `tune/autotune.py --model qwen4 --knobs G9_R13_GDN ...`. The tuner already lists every switch above and skips the ones the binary does not hold.
5. Decide on an R17-style commit and K/V pairing for the row split from a profile, not from upstream's numbers.
