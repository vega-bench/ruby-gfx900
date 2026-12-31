#!/usr/bin/env python3
"""Negative fixtures for the nemotron_h_moe capability record: each one is a metadata-only GGUF whose tensor list
states something the record must refuse - a role family that is not exclusive, incomplete FFN evidence, a shared
expert the metadata promises but the block does not carry, an array that does not match the block count, a shape
that contradicts the derived arithmetic. A valid control is included: the checks must refuse the bad files without
refusing the good one.

Run: python3 -I tests/configneg.py     (fixtures under WORK; runs build/bin/g9-info through scripts/run.sh)
"""
import os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("G9_REPO") or os.path.dirname(HERE)
WORK = os.environ.get("G9_CFG_WORK", os.path.join(REPO, "build", "configneg"))
ARCH = "nemotron_h_moe"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_fixture import STR, U32, I32, F32, ARR, I64, s, kv, write_gguf





# a small but self-consistent nemotron_h_moe: block 0 Mamba2, block 1 attention, block 2 routed FFN only.
# The family names follow the published Cascade files: ffn_gate_inp, ffn_up_exps, ffn_down_exps, ffn_up_shexp,
# ffn_down_shexp and the router bias exp_probs_b.bias.
EMBD, VOCAB, HEAD_DIM = 256, 1024, 128
SSM_INNER, SSM_STATE, SSM_HEADS, SSM_GROUPS, SSM_CONV = 256, 32, 8, 2, 4
CONV_DIM = 2 * (SSM_STATE * SSM_GROUPS) + SSM_INNER


def meta(n_block = 3, head_count = (0, 4, 0), head_kv = (0, 2, 0), ffl = (0, 0, 512), **over):
    m = [kv("general.architecture", STR, ARCH),
         kv(f"{ARCH}.block_count", U32, n_block),
         kv(f"{ARCH}.embedding_length", U32, EMBD),
         kv(f"{ARCH}.context_length", U32, 4096),
         kv(f"{ARCH}.vocab_size", U32, VOCAB),
         kv(f"{ARCH}.attention.key_length", U32, HEAD_DIM),
         kv(f"{ARCH}.attention.head_count", ARR, list(head_count), U32),
         kv(f"{ARCH}.attention.head_count_kv", ARR, list(head_kv), U32),
         kv(f"{ARCH}.feed_forward_length", ARR, list(ffl), U32),
         kv(f"{ARCH}.ssm.conv_kernel", U32, SSM_CONV),
         kv(f"{ARCH}.ssm.inner_size", U32, SSM_INNER),
         kv(f"{ARCH}.ssm.state_size", U32, SSM_STATE),
         kv(f"{ARCH}.ssm.time_step_rank", U32, SSM_HEADS),
         kv(f"{ARCH}.ssm.group_count", U32, SSM_GROUPS),
         kv(f"{ARCH}.expert_count", U32, 8),
         kv(f"{ARCH}.expert_used_count", U32, 2),
         kv(f"{ARCH}.expert_feed_forward_length", U32, 512),
         kv(f"{ARCH}.expert_shared_count", U32, 1),
         kv(f"{ARCH}.expert_shared_feed_forward_length", U32, 512)]
    for k, v in over.items():
        m = [x for x in m if not x.startswith(s(k))]
        if v is not None:
            typ, v = v if isinstance(v, tuple) else (U32, v)
            m.append(kv(k, typ, v))
    return m


def tensors(drop = (), attn_q_rows = 4 * HEAD_DIM, attn_kv_rows = 2 * HEAD_DIM,
            conv_rows = CONV_DIM, ssm_in_rows = SSM_INNER + CONV_DIM + SSM_HEADS, embd = True, extra = ()):
    t = [("blk.0.ssm_norm.weight", [EMBD]),
         ("blk.0.ssm_in.weight", [1, ssm_in_rows]),
         ("blk.0.ssm_conv1d.weight", [SSM_CONV, conv_rows]),
         ("blk.0.ssm_out.weight", [SSM_INNER, 1]),
         ("blk.1.attn_norm.weight", [EMBD]),
         ("blk.1.attn_q.weight", [1, attn_q_rows]),
         ("blk.1.attn_k.weight", [1, attn_kv_rows]),
         ("blk.1.attn_v.weight", [1, attn_kv_rows]),
         ("blk.2.ffn_norm.weight", [EMBD]),
         ("blk.2.ffn_gate_inp.weight", [EMBD, 8]),
         ("blk.2.exp_probs_b.bias", [8]),
         ("blk.2.ffn_up_exps.weight", [EMBD, 512, 8]),
         ("blk.2.ffn_down_exps.weight", [512, EMBD, 8]),
         ("blk.2.ffn_up_shexp.weight", [EMBD, 512]),
         ("blk.2.ffn_down_shexp.weight", [512, EMBD])]
    if embd:
        t.append(("token_embd.weight", [EMBD, VOCAB]))
    return [(n, d) for n, d in t if n not in drop] + list(extra)


os.makedirs(WORK, exist_ok=True)
CASES = [
    ("control-valid", meta(), tensors(), 0,
     ["mamba2: 1 layers, 8 heads x 32 wide, state 32", "attention: 1 layers", "ffn-only: 1 layers",
      "moe: 8 experts, top 2, expert ff 512, 1 shared expert(s) ff 512", "router bias on 1 of 1 FFN blocks, 8 wide each",
      "the file states no gating function"]),
    ("ffn-block-without-router-bias", meta(),
     tensors(drop = ("blk.2.exp_probs_b.bias",)), 1, ["without its own router bias tensor"]),
    ("router-bias-width-contradicts-expert-count", meta(),
     tensors(extra = [("blk.2.exp_probs_b.bias", [7])], drop = ("blk.2.exp_probs_b.bias",)), 1,
     ["router bias width vs expert_count"]),
    ("rope-dims-odd", meta(**{f"{ARCH}.rope.dimension_count": 85}), tensors(), 1,
     ["2 <= value <= attention.key_length, even"]),
    ("rope-dims-exceed-head-width", meta(**{f"{ARCH}.rope.dimension_count": 200}), tensors(), 1,
     ["2 <= value <= attention.key_length, even"]),
    ("rope-dims-signed-negative", meta(**{f"{ARCH}.rope.dimension_count": (I32, -2)}), tensors(), 1,
     ["2 <= value <= attention.key_length, even"]),
    ("rope-dims-would-narrow-to-minus-two", meta(**{f"{ARCH}.rope.dimension_count": (I64, 4294967294)}),
     tensors(), 1, ["2 <= value <= attention.key_length, even"]),
    ("rope-dims-oversized-i32", meta(**{f"{ARCH}.rope.dimension_count": (I32, 2147483647)}), tensors(), 1,
     ["2 <= value <= attention.key_length, even"]),
    ("no-family-block", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (0,)),
     tensors(drop = ("blk.0.ssm_in.weight", "blk.0.ssm_conv1d.weight", "blk.0.ssm_out.weight")),
     1, ["neither a mixer family nor an FFN family"]),
    ("mixed-mixer", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (0,)),
     tensors(drop = ("blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"),
             extra = [("blk.0.attn_q.weight", [1, 4 * HEAD_DIM]), ("blk.0.attn_k.weight", [1, 2 * HEAD_DIM]),
                      ("blk.0.attn_v.weight", [1, 2 * HEAD_DIM])]),
     1, ["both ssm_in and attn_q"]),
    ("mixer-plus-router", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (0,)),
     tensors(drop = ("blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"),
             extra = [("blk.0.ffn_gate_inp.weight", [EMBD, 8])]),
     1, ["a mixer family and an FFN family"]),
    ("mixer-plus-experts", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (512,)),
     tensors(drop = ("blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"),
             extra = [("blk.0.ffn_gate_inp.weight", [EMBD, 8]), ("blk.0.ffn_up_exps.weight", [EMBD, 512, 8]),
                      ("blk.0.ffn_down_exps.weight", [512, EMBD, 8])]),
     1, ["a mixer family and an FFN family"]),
    ("ffn-length-without-routed-tensor", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (512,)),
     tensors(drop = ("blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight")),
     1, ["feed_forward_length vs the MoE tensors"]),
    ("incomplete-ffn-no-expert-projections", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (512,)),
     tensors(drop = ("blk.0.ssm_norm.weight", "blk.0.ssm_in.weight", "blk.0.ssm_conv1d.weight", "blk.0.ssm_out.weight",
                     "blk.1.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight",
                     "blk.2.ffn_norm.weight", "blk.2.ffn_gate_inp.weight", "blk.2.exp_probs_b.bias",
                     "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight", "blk.2.ffn_up_shexp.weight",
                     "blk.2.ffn_down_shexp.weight"),
             extra = [("blk.0.ffn_norm.weight", [EMBD]), ("blk.0.ffn_gate_inp.weight", [EMBD, 8])]),
     1, ["without the router and both expert projections"]),
    ("promised-shared-expert-missing", meta(n_block = 1, head_count = (0,), head_kv = (0,), ffl = (512,)),
     tensors(drop = ("blk.0.ssm_norm.weight", "blk.0.ssm_in.weight", "blk.0.ssm_conv1d.weight", "blk.0.ssm_out.weight",
                     "blk.1.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight",
                     "blk.2.ffn_norm.weight", "blk.2.ffn_gate_inp.weight", "blk.2.exp_probs_b.bias",
                     "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight", "blk.2.ffn_up_shexp.weight",
                     "blk.2.ffn_down_shexp.weight"),
             extra = [("blk.0.ffn_norm.weight", [EMBD]), ("blk.0.ffn_gate_inp.weight", [EMBD, 8]),
                      ("blk.0.ffn_up_exps.weight", [EMBD, 512, 8]), ("blk.0.ffn_down_exps.weight", [512, EMBD, 8])]),
     1, ["expert_shared_count promises a shared expert"]),
    ("head-array-too-short", meta(head_kv = (0, 2)), tensors(), 1, ["head_count_kv has 2 entries, want 3"]),
    ("head-entry-out-of-range", meta(head_count = (0, 5000, 0)), tensors(), 1, ["outside [0, 4096]"]),
    ("heads-not-divisible", meta(head_count = (0, 4, 0), head_kv = (0, 3, 0)),
     tensors(attn_kv_rows = 3 * HEAD_DIM), 1, ["head_count % head_count_kv"]),
    ("conv-shape-contradicts-kernel", meta(), tensors(conv_rows = CONV_DIM - 1), 1,
     ["ssm_conv1d shape vs conv_kernel"]),
    ("inner-not-divisible-by-heads", meta(**{f"{ARCH}.ssm.inner_size": SSM_INNER - 1}),
     tensors(ssm_in_rows = SSM_INNER - 1 + 2 * (SSM_STATE * SSM_GROUPS) + SSM_HEADS,
             conv_rows = 2 * (SSM_STATE * SSM_GROUPS) + SSM_INNER - 1), 1, ["ssm inner % heads"]),
    ("no-token-embedding", meta(), tensors(embd = False), 1, ["token_embd.weight missing"]),
    ("kv-heads-on-a-non-attention-block", meta(head_kv = (2, 2, 0)), tensors(), 1,
     ["non-Attention block carrying kv heads"]),
]

bad = []
for name, m, t, want_rc, needles in CASES:
    p = f"{WORK}/{name}.gguf"
    write_gguf(p, m, t)
    r = subprocess.run(["bash", "scripts/run.sh", "build/bin/g9-info", p], cwd = REPO,
                       capture_output=True, text=True, timeout = 300)
    out = (r.stdout + r.stderr)
    line = next((l for l in out.splitlines() if "config:" in l or "moe:" in l or "array" in l),
                (out.strip().splitlines() or [""])[-1])
    ok = r.returncode == want_rc and all(n in out for n in needles)
    if not ok:
        bad.append(name)
    print(f"  {'ok  ' if ok else 'FAIL'} {name:<38} exit={r.returncode} want={want_rc}  {line.strip()[:118]}")
print(f"== configneg: {len(CASES) - len(bad)}/{len(CASES)} fixtures behave as expected" + (f", wrong: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
