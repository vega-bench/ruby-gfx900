#!/usr/bin/env python3
"""Kind and KV contracts of the engine core (ticket 3).

Kind derivation: the published nemotron_h_moe files carry no pattern string, so a block's role comes from its own
tensors, cross-checked against the per-block head arrays. Fixtures put the same role counts at different indices and
move blocks between families; the census, the attention-block list and the budget must follow the file.

KV-count rule: the attention cache is budgeted over Attention blocks only - counting every block would multiply it (29
blocks of it instead of 6 on the Cascade bring-up file). The per-block kv-head array is summed, not collapsed to a
scalar, FFN-only blocks owe no cache, and the recurrent state budget follows the recurrent blocks only.

Budget checks go through g9-info --fit, so they exercise the allocation calculation in src/core/fit.cpp: the f16 and
q8_0 charges, the conv window kept twice (ping-pong), and MTP on and off. The sparse-attention per-position charge is
checked through the engine's own helper (tools/g9-fit-test), not through a constant in this file.

The synthetic set is mandatory and fixed: MANDATORY below must run, once each, whatever else is present. Real-file
checks are independent of it: absent files are reported as unavailable and never count as passes or failures.

Run: python3 -I tests/kindcontract.py
  G9_CONTRACT_WORK      scratch for the fixtures (must be visible to scripts/run.sh; default <repo>/build/kindcontract)
  G9_CONTRACT_MODEL     the real hybrid file whose census is checked (default: unset; an absent file is reported
                        unavailable and never counts as a pass)
  G9_CONTRACT_MTP_MODEL the real MTP-capable file whose fit rows are checked
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_fixture import STR, U32, ARR, kv, write_gguf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("G9_REPO") or os.path.dirname(HERE)
WORK = os.environ.get("G9_CONTRACT_WORK", os.path.join(REPO, "build", "kindcontract"))
ARCH = "nemotron_h_moe"
REAL = os.environ.get("G9_CONTRACT_MODEL", "")
MTP_MODEL = os.environ.get("G9_CONTRACT_MTP_MODEL", "")

EMBD, VOCAB, HEAD_DIM = 256, 1024, 128
NEXP, EXP_FF, SH_FF = 8, 512, 512
CBIG = dict(ssm_inner = 32768, ssm_state = 128, ssm_heads = 64, ssm_groups = 8)   # for the state-resolution case

# the synthetic checks the release gate requires, by name, each exactly once
MANDATORY = [
    "roles-at-1-4", "roles-at-0-4", "one-attention-of-8", "kv-array-summed", "ffn-only-heavy",
    "three-recurrent", "four-recurrent", "index-independence", "state-follows-recurrent",
    "conv-window-kept-twice", "dsa-kv-charge-eight-blocks", "dsa-position-charge-helper",
]


def fix(ssm_inner = 256, ssm_state = 32, ssm_heads = 8, ssm_groups = 2, ssm_conv = 4):
    conv_dim = 2 * (ssm_state * ssm_groups) + ssm_inner
    return dict(ssm_inner = ssm_inner, ssm_state = ssm_state, ssm_heads = ssm_heads, ssm_groups = ssm_groups,
                ssm_conv = ssm_conv, conv_dim = conv_dim,
                recr_one = ssm_heads * (ssm_inner // ssm_heads) * ssm_state * 4, conv_one = (ssm_conv - 1) * conv_dim * 4)


def meta(roles, q_heads, kv_heads, f = None):
    f = f or fix()
    n = len(roles)
    hc = [q_heads[i] if roles[i] == "A" else 0 for i in range(n)]
    hk = [kv_heads[i] if roles[i] == "A" else 0 for i in range(n)]
    ffl = [SH_FF if roles[i] == "F" else 0 for i in range(n)]
    p = f"{ARCH}."
    return [kv("general.architecture", STR, ARCH),
            kv(p + "block_count", U32, n), kv(p + "embedding_length", U32, EMBD), kv(p + "context_length", U32, 4096),
            kv(p + "vocab_size", U32, VOCAB), kv(p + "attention.key_length", U32, HEAD_DIM),
            kv(p + "attention.head_count", ARR, hc, U32), kv(p + "attention.head_count_kv", ARR, hk, U32),
            kv(p + "feed_forward_length", ARR, ffl, U32),
            kv(p + "ssm.conv_kernel", U32, f["ssm_conv"]), kv(p + "ssm.inner_size", U32, f["ssm_inner"]),
            kv(p + "ssm.state_size", U32, f["ssm_state"]), kv(p + "ssm.time_step_rank", U32, f["ssm_heads"]),
            kv(p + "ssm.group_count", U32, f["ssm_groups"]),
            kv(p + "expert_count", U32, NEXP), kv(p + "expert_used_count", U32, 2),
            kv(p + "expert_feed_forward_length", U32, EXP_FF), kv(p + "expert_shared_count", U32, 1),
            kv(p + "expert_shared_feed_forward_length", U32, SH_FF)]


def tensors(roles, q_heads, kv_heads, f = None):
    f = f or fix()
    t = []
    for i, r in enumerate(roles):
        if r == "R":
            t += [(f"blk.{i}.ssm_norm.weight", [EMBD]),
                  (f"blk.{i}.ssm_in.weight", [1, f["ssm_inner"] + f["conv_dim"] + f["ssm_heads"]]),
                  (f"blk.{i}.ssm_conv1d.weight", [f["ssm_conv"], f["conv_dim"]]),
                  (f"blk.{i}.ssm_out.weight", [f["ssm_inner"], 1])]
        elif r == "A":
            t += [(f"blk.{i}.attn_norm.weight", [EMBD]),
                  (f"blk.{i}.attn_q.weight", [1, q_heads[i] * HEAD_DIM]),
                  (f"blk.{i}.attn_k.weight", [1, kv_heads[i] * HEAD_DIM]),
                  (f"blk.{i}.attn_v.weight", [1, kv_heads[i] * HEAD_DIM])]
        else:
            t += [(f"blk.{i}.ffn_norm.weight", [EMBD]),
                  (f"blk.{i}.ffn_gate_inp.weight", [EMBD, NEXP]),
                  (f"blk.{i}.exp_probs_b.bias", [NEXP]),
                  (f"blk.{i}.ffn_up_exps.weight", [EMBD, EXP_FF, NEXP]),
                  (f"blk.{i}.ffn_down_exps.weight", [EXP_FF, EMBD, NEXP]),
                  (f"blk.{i}.ffn_up_shexp.weight", [EMBD, SH_FF]),
                  (f"blk.{i}.ffn_down_shexp.weight", [SH_FF, EMBD])]
    t.append(("token_embd.weight", [EMBD, VOCAB]))
    return t


def run_cmd(argv):
    r = subprocess.run(argv, cwd = REPO, capture_output=True, text=True, timeout = 600)
    return r.returncode, r.stdout + r.stderr


def info(path, fit = False):
    return run_cmd(["bash", "scripts/run.sh", "build/bin/g9-info", path] + (["--fit"] if fit else []))


def census(out):
    def one(pat, absent = None):
        m = re.search(pat, out)
        return absent if m is None else m.group(1)
    blk = re.search(r"attention blocks:([ \d]*)", out)
    f16 = re.findall(r"f16\s+KV, MTP off: weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token", out)
    q8 = re.findall(r"q8_0 KV, MTP off: weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token", out)
    mtp = re.findall(r"(f16|q8_0)\s+KV, MTP (on|off)\s*: weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token", out)
    return dict(attn = one(r"attention: (\d+) layers"), rec = one(r"mamba2: (\d+) layers"),
                ff = one(r"ffn-only: (\d+) layers", "0"), kv_kib = one(r"f16 KV ([0-9.eE+-]+) KiB/token"),
                state_mb = one(r"state per sequence ([0-9.eE+-]+) MB"),
                blocks = [] if blk is None else [int(x) for x in blk.group(1).split()],
                fit_f16 = f16[0] if f16 else None, fit_q8 = q8[0] if q8 else None, fit_rows = mtp)


seen = []                       # every check name run, in order (duplicates are a gate failure)
syn_ok, syn_bad, real_ok, real_bad, unavailable = 0, 0, 0, 0, 0
rep = {}


def report(name, problems, detail = "", real = False):
    seen.append(name)
    global syn_ok, syn_bad, real_ok, real_bad, unavailable
    if problems == ["skip"]:
        unavailable += 1
        print(f"  skip {name}: {detail}")
        return
    if real:
        real_bad += 1 if problems else 0
        real_ok += 0 if problems else 1
    else:
        syn_bad += 1 if problems else 0
        syn_ok += 0 if problems else 1
    if problems:
        print(f"  FAIL {name}: " + "; ".join(problems))
    else:
        print(f"  ok   {name}: {detail}")


def build(name, roles, q_heads, kv_heads, f = None):
    p = os.path.join(WORK, f"kind-{name}.gguf")
    write_gguf(p, meta(roles, q_heads, kv_heads, f), tensors(roles, q_heads, kv_heads, f))
    return p


def check_census(name, roles, q_heads, kv_heads, f = None):
    """What the engine reports must equal what this fixture's own metadata says, computed here independently."""
    want_idx = [i for i, r in enumerate(roles) if r == "A"]
    want_kib = sum(kv_heads[i] for i in want_idx) * HEAD_DIM * 4 / 1024.0
    p = build(name, roles, q_heads, kv_heads, f)
    rc, out = info(p, fit = True)
    if rc != 0:
        report(name, [f"exit {rc}: {(out.strip().splitlines() or ['no output'])[-1]}"])
        return
    c = census(out)
    if c["attn"] is None or c["fit_f16"] is None:
        report(name, ["g9-info --fit output has no census or no fit line"])
        return
    problems = []
    for key, want, why in [("attn", str(roles.count("A")), "attention layers"), ("rec", str(roles.count("R")), "recurrent layers"),
                           ("ff", str(roles.count("F")), "ffn-only layers")]:
        if c[key] != want: problems.append(f"{why} {c[key]}, want {want}")
    if c["blocks"] != want_idx: problems.append(f"attention blocks {c['blocks']}, want {want_idx}")
    if abs(float(c["kv_kib"]) - want_kib) > 1e-6: problems.append(f"summary KV {c['kv_kib']} KiB/token, want {want_kib}")
    if abs(float(c["fit_f16"][2]) - want_kib) > 0.05:
        problems.append(f"fit f16 charge {c['fit_f16'][2]} KiB/token, want {want_kib}")
    want_q8 = sum(kv_heads[i] for i in want_idx) * 2 * (16 + HEAD_DIM) / 1024.0
    if c["fit_q8"] and abs(float(c["fit_q8"][2]) - want_q8) > 0.05:
        problems.append(f"fit q8_0 charge {c['fit_q8'][2]} KiB/token, want {want_q8}")
    rep[name] = c
    report(name, problems, f"{len(roles)} blocks -> attn {c['attn']} at {c['blocks']}, recurrent {c['rec']}, ffn-only {c['ff']}, "
                          f"fit f16 {c['fit_f16'][2]} KiB/token and q8_0 {c['fit_q8'][2] if c['fit_q8'] else '?'} KiB/token")


os.makedirs(WORK, exist_ok=True)
for name, roles, q, k in [
        ("roles-at-1-4",       "RARFA",    [0, 4, 0, 0, 4],    [0, 2, 0, 0, 2]),
        ("roles-at-0-4",       "ARFRA",    [4, 0, 0, 0, 4],    [2, 0, 0, 0, 2]),
        ("one-attention-of-8", "RRRRRRRA", [0] * 7 + [4],      [0] * 7 + [2]),
        ("kv-array-summed",    "RAFAR",    [0, 4, 0, 8, 0],    [0, 2, 0, 4, 0]),
        ("ffn-only-heavy",     "AR" + "F" * 8 + "A", [4] + [0] * 9 + [4], [2] + [0] * 9 + [2]),
        ("three-recurrent",    "RRRAA",    [0, 0, 0, 4, 4],    [0, 0, 0, 2, 2]),
        ("four-recurrent",     "RRRRAA",   [0, 0, 0, 0, 4, 4], [0, 0, 0, 0, 2, 2])]:
    check_census(name, roles, q, k)

a, b = rep.get("roles-at-1-4"), rep.get("roles-at-0-4")
if a and b:
    problems = []
    if a["fit_f16"] != b["fit_f16"] or a["state_mb"] != b["state_mb"]:
        problems.append("the fit budget moved with the block indices")
    elif a["blocks"] == b["blocks"]:
        problems.append("the attention-block list did not follow the file")
    report("index-independence", problems, f"{a['blocks']} vs {b['blocks']}, same fit charge {a['fit_f16'][2]} KiB/token")
else:
    report("index-independence", ["its two fixtures did not both run"])

a, b = rep.get("three-recurrent"), rep.get("four-recurrent")
if a and b:
    ratio = float(b["state_mb"]) / float(a["state_mb"])
    problems = []
    if a["fit_f16"] != b["fit_f16"]:
        problems.append(f"the attention charge changed with the recurrent blocks: {a['fit_f16'][2]} vs {b['fit_f16'][2]} KiB/token")
    elif abs(ratio - 4.0 / 3.0) > 1e-3:
        problems.append(f"state ratio {ratio:.4f}, want 1.3333 for 3 recurrent layers to 4")
    report("state-follows-recurrent", problems, f"state x{ratio:.3f} for one more recurrent layer, attention charge unchanged")
else:
    report("state-follows-recurrent", ["its two fixtures did not both run"])

# the conv window is kept twice per recurrent layer (ping-pong). conv_kernel 4 vs 16 moves conv_state_one by a known
# amount; the plan also holds the state per checkpoint copy, whose count is the engine's choice - so the test asks
# whether a whole number of TWICE-kept windows explains the buffers, and rejects the single-copy reading.
fc4, fc16 = fix(**CBIG, ssm_conv = 4), fix(**CBIG, ssm_conv = 16)
big4 = "R" * 48 + "A"
q48, k48 = [0] * 48 + [4], [0] * 48 + [1]
p4, p16 = build("conv-ping-pong-k4", big4, q48, k48, fc4), build("conv-ping-pong-k16", big4, q48, k48, fc16)
rc4, out4 = info(p4, fit = True)
rc16, out16 = info(p16, fit = True)
c4, c16 = census(out4), census(out16)
problems = []
copies = 0
if rc4 or rc16 or not c4["fit_f16"] or not c16["fit_f16"]:
    problems.append(f"the fit run failed (exit {rc4} / {rc16})")
else:
    state_delta_gb = (float(c16["state_mb"]) - float(c4["state_mb"])) / 1000.0     # the summary keeps the conv window once
    buffers_delta = float(c16["fit_f16"][1]) - float(c4["fit_f16"][1])
    if abs(float(c4["fit_f16"][2]) - float(c16["fit_f16"][2])) > 1e-9:
        problems.append(f"the attention charge moved with the conv window: {c4['fit_f16'][2]} vs {c16['fit_f16'][2]} KiB/token")
    elif state_delta_gb <= 0:
        problems.append(f"the state figure did not move with the conv window ({c4['state_mb']} -> {c16['state_mb']} MB)")
    else:
        copies = round(buffers_delta / (2 * state_delta_gb))
        if copies < 1:
            problems.append(f"buffers moved {buffers_delta:.3f} GB, state {state_delta_gb:.3f} GB: no whole number of "
                            f"twice-kept conv windows explains it")
        elif abs(buffers_delta - copies * 2 * state_delta_gb) > 0.02:
            problems.append(f"buffers moved {buffers_delta:.3f} GB; {copies} copies of a conv window kept twice predict "
                            f"{copies * 2 * state_delta_gb:.3f} GB")
        elif abs(buffers_delta - copies * state_delta_gb) <= 0.02:
            problems.append(f"buffers moved {buffers_delta:.3f} GB, which {copies} SINGLE copies of the state also explain: "
                            f"the conv window is not kept twice")
        else:
            problems = []
    detail = (f"conv kernel 4 to 16: state (one conv copy) +{state_delta_gb:.3f} GB, fit buffers +{buffers_delta:.3f} GB "
              f"= {copies} x two copies, and not {copies} x one; attention charge {c4['fit_f16'][2]} KiB/token unchanged")
    report("conv-window-kept-twice", problems, detail)

# the DSA bar of ticket 3, both halves through engine code: fit's per-token charge for eight Attention blocks, and
# fit.cpp's own cache_charge helper for the K/V plus one shared indexer key per position per block
dsa = "F" * 4 + "A" + "R" + "A" + "F" * 3 + "A" + "R" + "A" + "F" * 2 + "A" + "R" + "A" + "F" + "A" + "R" + "A"
dsa_q, dsa_k = [4 if r == "A" else 0 for r in dsa], [1 if r == "A" else 0 for r in dsa]
problems = []
if dsa.count("A") != 8:
    problems.append(f"the fixture must hold exactly eight Attention blocks, it holds {dsa.count('A')}")
else:
    rc, out = info(build("dsa-eight-blocks", dsa, dsa_q, dsa_k), fit = True)
    c = census(out)
    want_b = 8 * 1 * HEAD_DIM * 4                                  # 4,096 B/token of f16 K and V
    if rc or not c["fit_f16"]:
        problems.append(f"exit {rc}")
    else:
        if c["attn"] != "8": problems.append(f"attention layers {c['attn']}, want 8")
        if abs(float(c["fit_f16"][2]) * 1024 - want_b) > 64:
            problems.append(f"fit charges {c['fit_f16'][2]} KiB/token for eight blocks, want {want_b} B")
        if abs(float(c["fit_q8"][2]) - 8 * 2 * (16 + HEAD_DIM) / 1024.0) > 0.05:
            problems.append(f"the 8-bit charge is {c['fit_q8'][2]} KiB/token, want {8 * 2 * 164 / 1024.0:.3f}")
    report("dsa-kv-charge-eight-blocks", problems,
           f"eight Attention blocks charge {want_b} B/token of K/V through fit.cpp; the DSA figure adds the indexer "
           f"half checked next (ticket 3 bar: 5,120 B/token at fp8)")

rc, out = run_cmd(["bash", "scripts/run.sh", "build/bin/g9-fit-test"])   # engine code, inside the pinned container
problems = []
if rc != 0:
    problems.append(f"g9-fit-test exited {rc}")
for needle in ("eight DSA blocks charge 4,096 B/token of K/V", "and 1,024 B/token of shared indexer keys",
               "the position costs 5,120 B/token in total", "a helper that lost the indexer key would charge differently",
               "counting four keys per position instead of one charges more"):
    if f"ok   {needle}" not in out:
        problems.append(f"fit-test did not pass: {needle}")
m = re.search(r"== fit-test: (\d+)/(\d+)", out)
if not m or m.group(1) != m.group(2):
    problems.append(f"fit-test summary: {m.group(0) if m else 'none'}")
report("dsa-position-charge-helper", problems,
       "fit.cpp's cache_charge(8 blocks, 256 K + 256 V, one 128-wide fp8 key) = 4,096 + 1,024 = 5,120 B/token, and it "
       "charges differently if the indexer key is lost or four keys are counted")

# real files: independent of the mandatory set - absent files are skipped, never passed
for name, path, want in [("cascade-bring-up-file", REAL, dict(attn = "6", rec = "23", ff = "23", kv_kib = "6",
                                                             blocks = [5, 12, 19, 26, 33, 42])),
                         ("qwen35-mtp-fit-rows", MTP_MODEL, None)]:
    if not os.path.exists(path):
        report(name, ["skip"], f"{path} is not on this host", real = True)
        continue
    rc, out = info(path, fit = True)
    c = census(out)
    problems = []
    if rc: problems.append(f"exit {rc}")
    if want:
        for k, w in want.items():
            if c.get(k) != w: problems.append(f"{k} {c.get(k)}, want {w}")
        report(name, problems, f"attention {c.get('attn')}, mamba {c.get('rec')}, ffn-only {c.get('ff')}, "
                              f"KV {c.get('kv_kib')} KiB/token ({float(c.get('kv_kib') or 0) * 1024:.0f} B/token), "
                              f"attention blocks {c.get('blocks')}", real = True)
    else:
        rows = {(kind, mtp): (float(w), float(b), float(k)) for kind, mtp, w, b, k in c["fit_rows"]}
        if len(rows) != 4:
            problems.append(f"the fit block has {len(rows)} rows, want f16/q8_0 at MTP on and off")
        else:
            hd = int(re.search(r"heads x (\d+)", out).group(1))
            for kind in ("f16", "q8_0"):
                on, off = rows[(kind, "on")], rows[(kind, "off")]
                if not on[2] > off[2]: problems.append(f"{kind}: MTP on does not add the head's cache ({on[2]} vs {off[2]} KiB)")
                if not on[0] > off[0]: problems.append(f"{kind}: MTP on does not add the head's weights ({on[0]} vs {off[0]} GB)")
            want_ratio = (16 + hd) / (2 * hd)
            got_ratio = rows[("q8_0", "off")][2] / rows[("f16", "off")][2]
            if abs(got_ratio - want_ratio) > 0.01:
                problems.append(f"the q8_0 charge is {got_ratio:.3f} of f16; {hd}-dim rows say {want_ratio:.3f}")
            report(name, problems, f"f16 MTP on/off {rows[('f16', 'on')][2]}/{rows[('f16', 'off')][2]} KiB a token, "
                                  f"q8_0 {rows[('q8_0', 'off')][2]} KiB ({want_ratio:.3f} of f16 at {hd} dims)", real = True)

missing = [n for n in MANDATORY if seen.count(n) == 0]
twice = sorted({n for n in MANDATORY if seen.count(n) > 1})
for n in missing:
    print(f"  FAIL mandatory-synthetic-set: {n} did not run")
for n in twice:
    print(f"  FAIL mandatory-synthetic-set: {n} ran {seen.count(n)} times")
print(f"== kindcontract: mandatory {len(MANDATORY) - len(missing) - len(twice)}/{len(MANDATORY)}, "
      f"synthetic {syn_ok}/{syn_ok + syn_bad}, real {real_ok}/{real_ok + real_bad}, unavailable {unavailable}")
sys.exit(1 if (missing or twice or syn_bad or real_bad) else 0)
