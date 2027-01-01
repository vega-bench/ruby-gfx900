"""The engine's VRAM fit check in Python, from a GGUF's header alone: no GPU, no engine binary, no estimate from file size.

A line-by-line port of src/core/fit.cpp (fit_qwen_est, fit_ink, fit_flint, fit_glimmer_est, the layer split of fit_qwen_ctx),
Cascade::fit, NemoChonk::fit and Gemma4::fit (src/models),
with the layouts of src/core/repack.cpp and pick_layout (src/kernels/mv.hip), at the engine's default settings. When one of
those changes, this must change with it: tests/kit_parity.py compares the two on real files.
"""
import os
from copy import copy

from . import gguf
from .gguf import GGUFError

MB = 1 << 20
CHUNK, SPARE, MISC = 1024, 512 * MB, 384 * MB               # fit.cpp
MIN_CTX = 4096                                              # the engine refuses less
V4 = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
      "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4", "Q1_0", "Q2_0", "BF16", "F16", "F32"}
ROW = {"Q4_K", "Q5_K", "IQ4_XS", "Q6_K", "IQ4_NL", "Q3_K", "IQ3_S", "Q1_0", "Q2_0", "IQ2_S", "IQ3_XXS", "IQ2_XXS", "IQ2_XS",
       "Q2_K", "IQ1_S"}
PREFILL = {"F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL", "IQ4_XS", "Q2_K", "Q3_K", "Q4_K", "Q5_K",
           "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"}
FAMILY = {"qwen35": "qwen", "qwen35moe": "qwen", "qwen4exp": "qwen", "inkling2": "inkling", "inkling2_loop": "inkling",
          "flint": "flint", "muse-glimmer": "glimmer", "nemotron_h_moe": "cascade", "nemochonk": "chonk", "gemma4": "gemma4"}
PLE = "per_layer_token_embd.weight"


class Unsupported(GGUFError):
    """a GGUF, but not a chat model this version of Ruby runs."""


# ------------------------------------------------------------------------------------------------------------- weight sizes

def _v4_bytes(name, K, N, n_mat):
    _, blck, bs = next(v for v in gguf.TYPES.values() if v[0] == name)
    if name not in V4:
        raise Unsupported("no kernel for %s matrices" % name)
    if blck == 1:
        g = 128 // bs
    else:
        g = 1
        while g * bs % 4:
            g *= 2
    nb = K // blck
    full, rem = nb // g, nb % g
    return (N + 63) // 64 * (full * (g * bs // 4) + (rem * bs + 3) // 4) * 256 * n_mat


def _row_bytes(name, K, N, n_mat):
    _, blck, bs = next(v for v in gguf.TYPES.values() if v[0] == name)
    return K // blck * bs * N * n_mat


def layout_bytes(name, K, N, n_mat, v4=False):
    """pick_layout's choice for a matrix, as bytes on the card. v4: G9_LAYOUT=v4 (Flint sets it)."""
    if name == "Q8_0" and N <= 64 and n_mat == 1:
        return _row_bytes(name, K, N, n_mat)
    can = name in ROW and n_mat == 1 and K % 256 == 0 and K <= 32768
    if v4 or not can:
        return _v4_bytes(name, K, N, n_mat)
    row = True
    if N > 1024:
        down, gu = K >= 2 * N, K == 5120 and N == 17408
        if name == "IQ2_S":
            row = N == 12288
        elif name == "IQ2_XS":
            row = N in (5120, 12288)
        elif name == "IQ4_NL":
            row = False
        elif name == "IQ4_XS":
            row = N == 12288 or K == 6144 or N > 65536 or gu
        elif name in ("Q4_K", "Q5_K"):
            row = not (down or N == 6144)
        elif name == "Q2_K":
            row = N <= 65536
        if name in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS") and down:
            return _v4_bytes(name, K, N, n_mat)
    if name in ("IQ3_XXS", "IQ3_S") and K < 2 * N:
        return K // 256 * 136 * N * n_mat                   # R4, the lossless 4-bit repack
    return _row_bytes(name, K, N, n_mat) if row else _v4_bytes(name, K, N, n_mat)


def mat_bytes(t, v4=False):
    name, n_mat = gguf.TYPES[t.type][0], t.ne[2] * t.ne[3]
    if t.n_dims >= 2:
        if t.ne[1] <= 64 and n_mat == 1 and (name != "Q8_0" or t.f32) and ("ssm_alpha" in t.name or "ssm_beta" in t.name):
            b = _row_bytes("BF16" if name == "BF16" and not t.f32 else "F32", t.ne[0], t.ne[1], 1)
        elif "ssm_conv1d" not in t.name:
            b = layout_bytes(name, t.ne[0], t.ne[1], n_mat, v4)
        else:
            b = t.ne[0] * t.ne[1] * n_mat * 4
    else:
        b = t.ne[0] * 4
    return _pad(b)


def _pad(b):
    return (b + 255) // 256 * 256 + 256


def _f32(t):
    return _pad(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4)


# ------------------------------------------------------------------------------------------------------------------ config

class Config:
    """the shape numbers of a model that the fit needs, by the engine's own names (src/core/config.h)."""


def block(name):
    if not name.startswith("blk."):
        return -1
    n = name[4:].split(".", 1)[0]
    return int(n) if n.isdigit() and len(n) < 6 else -1


def config(m):
    fam = FAMILY.get(m.arch)
    if not fam:
        raise Unsupported(kind(m)[1])
    c = Config()
    c.family, c.n_ctx_train = fam, m.dim(".context_length")
    c.E = m.dim(".embedding_length")
    m.tensor("token_embd.weight")
    {"qwen": _qwen, "inkling": _inkling, "flint": _flint, "glimmer": _glimmer, "cascade": _cascade, "chonk": _chonk, "gemma4": _gemma4}[fam](m, c)
    return c


def _qwen(m, c):
    c.qwen4 = m.arch == "qwen4exp"
    c.moe = m.arch != "qwen35"
    c.n_layer_all, nextn = m.dim(".block_count", most=4096), m.dim(".nextn_predict_layers", 0, 64)
    c.n_layer = c.n_layer_all - nextn
    if c.n_layer < 1 or c.E < 32 or c.E % 32:
        raise GGUFError("block_count / embedding_length")
    c.n_expert = c.n_expert_used = c.expert_ff = 0
    if c.moe:
        c.n_expert, c.n_expert_used = m.dim(".expert_count", most=256), m.dim(".expert_used_count", most=32)
        c.expert_ff, c.F = m.dim(".expert_feed_forward_length"), m.dim(".expert_shared_feed_forward_length")
    else:
        c.F = m.dim(".feed_forward_length")
    c.H, c.HK = m.dim(".attention.head_count", most=4096), m.dim(".attention.head_count_kv", most=4096)
    if not c.H or not c.HK:
        raise GGUFError("attention head counts")
    c.D = m.dim(".attention.key_length", c.E // c.H)
    c.conv = m.dim(".ssm.conv_kernel", most=64)
    c.inner, c.state = m.dim(".ssm.inner_size"), m.dim(".ssm.state_size")
    c.vh, c.kh = m.dim(".ssm.time_step_rank", most=4096), m.dim(".ssm.group_count", most=4096)
    if not c.vh or not c.kh or not c.conv:
        raise GGUFError("ssm head counts")
    if m.key(".attention.recurrent_layers") in m.meta:
        c.recr = [bool(x) for x in m.array(".attention.recurrent_layers", c.n_layer_all)]
    else:
        iv = m.dim(".full_attention_interval", 4, 4096) or 4
        c.recr = [i < c.n_layer and (i + 1) % iv != 0 for i in range(c.n_layer_all)]
    c.has_mtp = nextn > 0 and "blk.%d.nextn.eh_proj.weight" % c.n_layer in m.by_name
    for t in m.tensors:                             # alpha and beta of two types: both load as fp32 rows (GGUFFile::pair_types)
        other = m.by_name.get(t.name.replace("ssm_alpha.", "ssm_beta.")) if "ssm_alpha.weight" in t.name else None
        if other is not None:
            t.f32 = other.f32 = ({8: 0, 30: 1}.get(t.type, 2) != {8: 0, 30: 1}.get(other.type, 2))
    c.idx_dim = c.idx_pool = c.qsa_from = 0
    c.ple_layer = -1
    if c.qwen4:
        c.ple_layer = max([block(t.name) for t in m.tensors if t.name.endswith(".ple_key.weight")] or [-1])
        if m.key(".attention.indexer.head_count") in m.meta:
            c.idx_dim, topk = m.dim(".attention.indexer.key_length", most=4096), m.dim(".attention.indexer.top_k", 0)
            r = m.meta.get(m.key(".attention.compress_ratios"))
            c.idx_pool = max([int(x) for x in (r if isinstance(r, list) else [r]) if isinstance(x, (int, float))] or [0])
            c.qsa_from = topk + c.idx_pool          # the first context that uses the sparse attention, and with it the host KV
    c.slots_max = 8     # one card or a layer split; the tensor split (G9_TSPLIT) takes 4
    c.kv_q8, c.can_split = True, True


def _inkling(m, c):
    blocks = {block(t.name) for t in m.tensors} - {-1}
    c.n_block = max(blocks or {-1}) + 1
    loop = m.arch == "inkling2_loop"
    c.loop_start, c.loop_end = (m.dim(".loop.start" if loop else ".loop.core_start", most=4096),
                                m.dim(".loop.end" if loop else ".loop.core_end", most=4096))
    c.loop_count = m.dim(".loop.count" if loop else ".num_loops", most=64)
    if not 0 <= c.loop_start < c.loop_end <= c.n_block <= 4096 or c.loop_count < 1:
        raise GGUFError("loop range")
    ev = (list(range(c.loop_start)) + list(range(c.loop_start, c.loop_end)) * c.loop_count + list(range(c.loop_end, c.n_block)))
    c.n_eval = len(ev)
    bc = m.dim(".block_count", most=1 << 16)
    n = c.n_block if loop else bc
    if n not in (c.n_block, c.n_eval):
        raise GGUFError("per-layer array length")

    def per_block(k):
        a = m.array(k, n)
        return a if n == c.n_block else [a[ev.index(b)] for b in range(c.n_block)]

    c.heads, c.hkv = per_block(".attention.head_count"), per_block(".attention.head_count_kv")
    c.swa = [bool(x) for x in per_block(".attention.sliding_window_pattern")]
    c.D, c.n_swa = m.dim(".attention.key_length"), m.dim(".attention.sliding_window")
    c.n_expert, c.n_expert_used = m.dim(".expert_count", most=4096), m.dim(".expert_used_count", most=4096)
    c.expert_ff, c.n_vocab = m.dim(".expert_feed_forward_length"), m.dim(".vocab_size")
    c.rel_extent = m.dim(".attention.relative_extent")
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = False, 8, True, False


def _flint(m, c):
    c.n_layer, c.H, c.HK = m.dim(".block_count", most=4096), m.dim(".attention.head_count", most=4096), m.dim(".attention.head_count_kv", most=4096)
    c.D, c.n_swa = m.dim(".attention.key_length"), m.dim(".attention.sliding_window")
    c.n_expert, c.n_expert_used = m.dim(".expert_count", most=4096), m.dim(".expert_used_count", most=4096)
    c.expert_ff, c.F = m.dim(".expert_feed_forward_length"), max(m.dim(".feed_forward_length"), m.dim(".expert_shared_feed_forward_length"))
    c.swa = [bool(x) for x in m.array(".attention.sliding_window_pattern", c.n_layer)]
    c.n_vocab = m.tensor("token_embd.weight").ne[1]
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = False, 1, False, False


def _glimmer(m, c):
    c.n_layer, c.H, c.HK = m.dim(".block_count", most=4096), m.dim(".attention.head_count", most=4096), m.dim(".attention.head_count_kv", most=4096)
    c.D, c.n_swa, c.F = m.dim(".attention.key_length"), m.dim(".attention.sliding_window"), m.dim(".feed_forward_length")
    if m.key(".attention.sliding_window_pattern") in m.meta:
        c.swa = [bool(x) for x in m.array(".attention.sliding_window_pattern", c.n_layer)]
    else:
        c.swa = [i % 4 < 3 for i in range(c.n_layer)]
    c.n_vocab = m.tensor("token_embd.weight").ne[1]
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = False, 8, True, False


def _cascade(m, c):
    """Nemotron-Labs-Cascade-3-30B-A3B, the one shape of nemotron_h_moe Ruby runs (Cascade::validate)."""
    want = {".block_count": 52, ".embedding_length": 2688, ".vocab_size": 131072, ".attention.head_count": 32, ".attention.key_length": 128,
            ".expert_count": 128, ".expert_used_count": 6, ".expert_feed_forward_length": 1856, ".ssm.state_size": 128, ".ssm.inner_size": 4096}
    for k, v in want.items():
        got = m.get(k, v)
        if (max(got) if isinstance(got, list) and got else got) != v:
            raise Unsupported("a nemotron_h_moe model other than Cascade-3 30B (%s is not %d)" % (k[1:], v))
    c.n_layer, c.n_vocab = 52, 131072
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = False, 1, False, False


def _chonk(m, c):
    """load_nemochonk_config. The last block of a head's file is the draft's own."""
    total = m.dim(".block_count", most=256)
    c.nextn = m.dim(".nextn_predict_layers", 0, 1)
    c.n_layer, c.n_vocab = total - c.nextn, m.dim(".vocab_size")
    c.draft_only = bool(c.nextn) and "blk.0.attn_norm.weight" not in m.by_name
    c.H, c.D = m.dim(".attention.head_count", most=64), m.dim(".attention.key_length", most=256)
    c.IH, c.ID, c.IT = m.dim(".attention.indexer.head_count", most=8), m.dim(".attention.indexer.key_length", most=256), m.dim(".attention.indexer.top_k", most=4096)
    c.G, c.n_expert, c.n_expert_used = m.dim(".ssm.group_count", most=64), m.dim(".expert_count", most=1024), m.dim(".expert_used_count", most=32)
    c.latent = m.dim(".moe_latent_size", most=4096)
    c.kv_heads = m.array(".attention.head_count_kv", total)
    c.ff = max(m.array(".feed_forward_length", total) + m.array(".expert_feed_forward_length", total))
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = bool(c.nextn) and not c.draft_only, 1, False, False


def _gemma4(m, c):
    """load_gemma4_config: the model with experts only."""
    if m.get(".embedding_length_per_layer_input", 0) or m.get(".attention.shared_kv_layers", 0) or not m.get(".expert_count", 0):
        raise Unsupported("a Gemma 4 model other than 26B-A4B")
    c.n_layer, c.n_vocab = m.dim(".block_count", most=256), m.tensor("token_embd.weight").ne[1]
    c.H, c.D, c.DS = m.dim(".attention.head_count", most=64), m.dim(".attention.key_length", most=512), m.dim(".attention.key_length_swa", most=512)
    c.n_swa, c.n_expert, c.n_expert_used = m.dim(".attention.sliding_window"), m.dim(".expert_count", most=1024), m.dim(".expert_used_count", most=32)
    c.X, c.F = m.dim(".expert_feed_forward_length"), max(m.array(".feed_forward_length", c.n_layer))
    c.swa = [bool(x) for x in m.array(".attention.sliding_window_pattern", c.n_layer)]
    c.kv_heads = m.array(".attention.head_count_kv", c.n_layer)
    c.has_mtp, c.slots_max, c.kv_q8, c.can_split = False, 1, False, False


# -------------------------------------------------------------------------------------------------------------------- plans

class Plan:
    """FitPlan: bytes on one card. need(ctx, slots), max_ctx(free, slots)."""

    def __init__(self):
        self.weights = self.per_token = self.per_token_all = self.per_slot = self.fixed = 0

    def need(self, ctx, slots=1):
        return self.weights + self.fixed + ctx * self.per_token_all + slots * (self.per_slot + ctx * self.per_token)

    def max_ctx(self, free, slots=1):
        base = self.weights + self.fixed + slots * self.per_slot
        if base >= free:
            return 0
        return min((free - base) // (self.per_token_all + slots * self.per_token) // 1024 * 1024, 1 << 22)

    def buffers(self, slots=1):
        return self.fixed + slots * self.per_slot

    def kib(self, slots=1):
        """KiB a token of context, every slot counted."""
        return (self.per_token_all + slots * self.per_token) / 1024


def plan(m, c, kv="f16", slots=1, mtp=True, head=None, kv_host=False, ckpt=None):
    """one card's plan, as g9-server makes it. mtp: the head is loaded (built in, or head: a separate MTP GGUF's Model).
    ckpt: checkpoints a slot on the card (None: the server's number for one card; a split keeps them in system memory, 0)."""
    q8 = kv == "q8_0" and c.kv_q8
    if c.family == "qwen":
        return qwen_part(m, c, kv, max(1, 4 // slots) if ckpt is None else ckpt, mtp and (c.has_mtp or head is not None), head, 0, c.n_layer, True, slots, kv_host)
    if c.family == "inkling":
        return _ink_plan(m, c, q8, max(1, 4 // slots) if slots > 1 else 4)
    if c.family == "chonk":
        return _chonk_plan(m, c, head if mtp else None)
    if c.family == "glimmer":
        return _glimmer_plan(m, c, q8, slots)
    if c.family == "gemma4":
        return _gemma4_plan(m, c, head if mtp else None)
    return {"flint": _flint_plan, "cascade": _cascade_plan}[c.family](m, c)


def qwen_part(m, c, q8, ckpt, mtp, head, lo, hi, home, slots=1, kv_host=False):
    """Estimate one Qwen partition. The original q8 flag also accepts a KV format name."""
    kv = ("q8_0" if q8 else "f16") if isinstance(q8, bool) else q8
    p = Plan()
    if not hasattr(m, "_mat"):
        m._mat = [(t.name, block(t.name), mat_bytes(t)) for t in m.tensors if t.name != PLE]
    tied = "output.weight" not in m.by_name
    n = c.n_layer
    for name, il, b in m._mat:
        if name == "token_embd.weight" and not tied:
            continue
        if il >= n and (not mtp or head is not None):
            continue
        if (il < lo or il >= hi) if 0 <= il < n else not home:
            continue
        p.weights += b
    n_attn = sum(not r for r in c.recr[lo:hi])
    n_recr = hi - lo - n_attn
    if mtp and home and head is None:
        n_attn += sum(not r for r in c.recr[n:])
    if mtp and home and head is not None:
        pre = "blk.%d." % n
        p.weights += sum(mat_bytes(t) for t in head.tensors if t.name.startswith(pre))
        n_attn += 1
    rb = {"f16": 2 * c.D, "q8_0": 16 + c.D, "tq4": 8 + c.D // 2}[kv]
    p.per_token = n_attn * 2 * c.HK * rb
    p.per_token_all = c.H * 4
    host_slot = 0
    p.host_per_token = 0
    if c.qwen4 and c.idx_pool > 0:
        DI, P, H, QG, S = c.idx_dim, c.idx_pool, 2048, 64, 4096 if slots > 1 else 8192
        p.per_token += n_attn * DI * 2 // P + QG * 4 // P + (8 // P if kv_host else n_attn * DI * 2)
        attention_group = (QG if kv_host else 512) if kv == "f16" else 0
        p.fixed += max(65 * QG * c.H * (c.D + 2) * 4, attention_group * c.H * 2310 * 4)
        if kv_host:
            p.per_token -= n_attn * 2 * c.HK * rb
            p.host_per_token = n_attn * (2 * c.HK * rb + DI * 2)
            host_slot = n_attn * ((2 * H + P * S) * 2 * c.HK * rb + 2 * H * DI * 2)
    conv_dim = 2 * c.state * c.kh + c.inner
    state = n_recr * (c.inner // c.vh * c.vh * c.state * 4 + 2 * (c.conv - 1) * conv_dim * 4)
    p.per_slot = state * (1 + max(0, ckpt)) + host_slot
    E, F = c.E, c.F
    moe_row = (E // 32 * 36 + 2 * c.expert_ff * 4 + c.expert_ff // 32 * 36 + E * 4 + 32) if c.moe else 0
    moe_token = c.n_expert * 4 + c.n_expert_used * 8 + 4 + E * 4 if c.moe else 0
    row = (4 * (6 * E + conv_dim + 2 * c.inner + 5 * c.H * c.D + 2 * c.HK * c.D + 3 * F + 2 * c.state * c.kh + 2 * c.vh * c.state)
           + 2 * (max(F, 2 * E) // 32 * 36) + 6 * F + c.n_expert_used * moe_row + moe_token)
    FW = max(F, conv_dim, 2 * c.H * c.D) if c.moe else F
    p.fixed += CHUNK * row + 4 * FW * E * 2 + 7 * c.n_expert * moe_row + 512 * MB + SPARE + MISC
    return p


def _ink_plan(m, c, q8, ckpt):
    p = Plan()
    mats = (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight", "_exps.weight")
    for t in m.tensors:
        if t.name == "token_embd.weight":
            if gguf.TYPES[t.type][0] == "Q8_0":
                p.weights += t.nbytes
        elif t.name == "output.weight" or any(s in t.name for s in mats):
            p.weights += mat_bytes(t)
        else:
            p.weights += _f32(t)
    T, HK, D, E = 1024, c.hkv[0], c.D, c.E
    full = swa = 0
    for b in range(c.n_block):
        k = c.loop_count if c.loop_start <= b < c.loop_end else 1
        if c.swa[b]:
            swa += k
        else:
            full += k
    row = 2 * HK * (D + D // 32 * 2) if q8 else 2 * HK * D * 2
    p.per_token = full * row
    state = swa * (c.n_swa + T) * row + (full + swa) * 3 * (2 * HK * D + 2 * E) * 4
    p.per_slot = state * (1 + max(0, ckpt))
    F = c.expert_ff
    rows = T * c.n_expert_used + 7 * c.n_expert
    mx = max(c.heads[0] * D, 2 * E, 2 * F)
    p.fixed = (c.n_vocab * 4 + (2 * c.n_eval + 8) * T * E * 4 + rows * (2 * F + E) * 4 + 8 * T * mx * 4 + 11 * T * E * 4 +
               T * max(c.rel_extent, c.n_swa) * c.heads[0] * 4 + SPARE + MISC)
    return p


def _flint_plan(m, c):
    p = Plan()
    mats = (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".ffn_gate.weight", ".ffn_up.weight",
            ".ffn_down.weight", "_shexp.weight", "_exps.weight")
    for t in m.tensors:
        if t.name == "token_embd.weight":
            continue
        if t.name == "output.weight" or any(s in t.name for s in mats):
            p.weights += mat_bytes(t, v4=True)
            continue
        p.weights += _f32(t)
        if "ffn_gate_inp" in t.name:
            p.weights += _pad(t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 2)
    T, row, ns = 1024, 2 * c.HK * c.D * 2, sum(c.swa)
    p.per_token = (c.n_layer - ns) * row
    p.per_slot = ns * (c.n_swa + T + 4096) * row
    rows = T * c.n_expert_used + 7 * c.n_expert
    p.fixed = (c.n_vocab * 4 + rows * (2 * c.expert_ff + c.E) * 8 + T * c.H * c.D * 12 + T * c.E * 48 + T * c.F * 12 + SPARE + MISC)
    return p


def _cascade_plan(m, c):
    p = Plan()
    p.weights = sum(_pad(t.nbytes) if gguf.TYPES[t.type][0] == "F32" or t.name == "token_embd.weight" else mat_bytes(t) for t in m.tensors)
    p.per_token, p.per_slot = 6 * 512 * 2, 23 * (4096 * 128 + 6144 * 3) * 4
    p.fixed = (212 + 42) * MB + SPARE
    return p


def _chonk_part(m, c):
    """fit_nemochonk: (weights, state, scratch, cache a token)."""
    w = 0
    for t in m.tensors:
        if t.name == "token_embd.weight":
            continue   # read from system memory
        mat = t.name == "output.weight" or t.name.endswith(".weight") and any(s in t.name for s in (
            ".attn_q.", ".attn_k.", ".attn_v.", ".attn_gate.", ".attn_output.", ".attn_q_b.", "indexer.proj.", "eh_proj", "ssm_alpha", "ssm_beta", "ffn_up", "ffn_down",
            "ffn_gate_inp", "ffn_latent"))
        n_mat = t.ne[2] * t.ne[3]
        name = gguf.TYPES[t.type][0]   # Q8_0 has no row kernel here, not even for the few rows of ssm_alpha
        b = (_v4_bytes if name == "Q8_0" else layout_bytes)(name, t.ne[0], t.ne[1], n_mat) if mat else t.ne[0] * t.ne[1] * n_mat * 4
        w += (b + 255) // 256 * 256
    n_att = 1 if c.draft_only else sum(1 for x in c.kv_heads[:c.n_layer] if x == 1) + c.nextn
    gdp = 0 if c.draft_only else c.n_layer - sum(1 for x in c.kv_heads[:c.n_layer] if x == 1)
    conv, n, top = c.G * (4 * 128 + 3 * 64), _chonk_width(c), c.n_expert_used
    scratch = 4 * (8 * n + 3 * c.E + c.n_vocab + top * (c.ff + c.latent + 2) + c.IT) + top * 36 * ((n + 31) // 32) + \
        4 * c.H * ((c.IT + 31) // 32) * (c.D + 2)
    return w, gdp * (c.G * 128 * 64 + 3 * conv) * 4, scratch, n_att * (2 * c.D + c.ID) * 2 + 4


def _chonk_width(c):
    return max(c.E, c.latent, c.n_expert, c.ff, 2 * c.D + c.ID, c.H * c.D, c.G * (4 * 128 + 3 * 64), c.IH * c.ID)


def _chonk_plan(m, c, head):
    """NemoChonk::fit: the trunk, the batched prompt pass (Impl::batch_bytes) and, with a head, its buffers and the pair pass."""
    p, B, S, n, top = Plan(), 64, 64, _chonk_width(c), c.n_expert_used   # Impl::small_chunk, Impl::sparse_rows
    q8 = lambda v: (v + 31) // 32 * 36
    p.weights, p.per_slot, scratch, cache = _chonk_part(m, c)
    p.per_token = cache + S * 4
    rows, d = B * top + (7 * c.n_expert if B > S else 0), head is not None
    q = c.H * c.D   # Impl::batch_widths
    work = sum((w + 63) // 64 * 64 for w in (
        c.E, c.E, max(c.E, c.G * 128, q, c.ff), max(c.E, 3 * c.G * 128, c.D, c.n_expert), max(2 * c.E, 3 * c.G * 64, c.D, c.latent),
        max(c.E, c.G, c.ID), max(3 * c.G, q, c.D), max(c.G * 64, c.IH, c.D), max(c.G * (4 * 128 + 3 * 64), c.IH * c.ID, c.ID), c.G * 64))
    floats = ((B + 1) * c.E if d else 0) + B * (work + 3 * c.E + top) + S * c.H * ((c.IT + 31) // 32) * (c.D + 2) + S * top * c.latent + rows * (c.latent + c.ff)
    ints = 3 * B * top + 3 * c.n_expert + 1 + 5 * rows + S * c.IT
    p.fixed = scratch + (floats + ints) * 4 + rows * q8((max(c.latent, c.ff) + 31) // 32 * 32) + 2 * SPARE
    if d:
        hw, hs, hx, hc = _chonk_part(head, config(head))
        p.weights += hw
        p.per_token += hc
        p.fixed += hs + hx + p.per_slot + 8 * (10 * n + 3 * c.E + c.n_vocab + top * (c.ff + c.latent + 2)) + 2 * top * q8((n + 31) // 32 * 32)
    return p


def _gemma4_plan(m, c, head):
    """Gemma4::fit: Scratch's and, with a drafter, Drafter::scratch's pieces, each rounded up to 256 bytes."""
    C, FEW, NARROW, PAD, TOP, EXP = 1024, 8, 16, 8, c.n_expert_used, c.n_expert
    q8 = lambda n: n // 32 * 36
    size = lambda parts: sum((int(b) + 255) // 256 * 256 for b in parts)
    router = lambda n: ".ffn_gate_inp." in n
    weigh = lambda ts, skip: sum(mat_bytes(t) if t.n_dims >= 2 and not router(t.name) else _f32(t) for t in ts if t.name not in skip)
    p, E, V, X, F = Plan(), c.E, c.n_vocab, c.X, c.F
    kw = [h * (c.DS if s else c.D) for h, s in zip(c.kv_heads, c.swa)]
    Q, K, P = c.H * max(c.D, c.DS), max(kw), C * TOP + EXP * (PAD - 1)
    p.weights = weigh(m.tensors, ("rope_freqs.weight",) + (("token_embd.weight",) if "output.weight" in m.by_name else ()))
    p.per_token = sum((w + 64) * 4 for w, s in zip(kw, c.swa) if not s)
    p.per_slot = sum(w * 4 for w, s in zip(kw, c.swa) if s) * (c.n_swa + 64)
    top = FEW * ((V + 4095) // 4096 + 2) * 64 * 4
    p.fixed = size([FEW * V * 4, NARROW * E * 4, top, top] + [C * E * 4] * 5 + [C * q8(E)] * 2 + [C * Q * 4] * 3 + [C * K * 4] * 2 +
                   [NARROW * c.H * max(16 * (256 + 64), 256 * (512 + 64)) * 4] + [C * F * 4] * 3 +
                   [C * q8(max(E, Q, F)), P * 2 * X * 4, P * q8(X), P * E * 4, P * q8(E), C * EXP * 4] + [C * TOP * 4] * 3 + [P * 4, P * 8, P * 8, 12]) + 2 * SPARE
    if head is not None:
        e, ff = head.dim(".embedding_length"), head.dim(".feed_forward_length")
        p.weights += weigh(head.tensors, ("rope_freqs.weight",))
        p.fixed += size([2 * E * 4] + [e * 4] * 3 + [Q * 4] * 2 + [ff * 4] * 2 + [e * 4, V * 4, q8(2 * E), q8(e), q8(max(Q, ff))])
    return p


def glimmer_lm_split(m, c):
    """glimmer_ts_lm_on: G9_GL_TS_LM=1 cuts output.weight over both cards of the tensor split."""
    return os.environ.get("G9_GL_TS_LM", "0") not in ("", "0") and "output.weight" in m.by_name and c.n_vocab % 2 == 0


GLIMMER_CUT = {"attn_q.weight": 1, "attn_gate.weight": 1, "attn_k.weight": 1, "attn_v.weight": 1, "attn_output.weight": 0,
               "ffn_gate.weight": 1, "ffn_up.weight": 1, "ffn_down.weight": 0}    # glimmer_ts_slice: the dimension halved


def _glimmer_plan(m, c, q8=False, slots=1, rank=-1, lm_split=False):
    """fit_glimmer_est, and fit_glimmer_ctx's wide pass for several slots. rank: a card of the tensor split, -1 one card."""
    p = Plan()
    tied, two = "output.weight" not in m.by_name, rank >= 0
    for t in m.tensors:
        if t.name == "token_embd.weight" and (not tied or rank == 1) or t.name == "output.weight" and rank == 1 and not lm_split:
            continue
        side = None
        if two:
            side = GLIMMER_CUT.get(t.name.split(".", 2)[2]) if block(t.name) >= 0 else 1 if t.name == "output.weight" and lm_split else None
        if side is not None:
            t = copy(t)
            t.ne = [n // 2 if i == side else n for i, n in enumerate(t.ne)]
        p.weights += mat_bytes(t)
    H, HKN, F = (x // 2 if two else x for x in (c.H, c.HK, c.F))
    E, HQ, HK, T = c.E, H * c.D, HKN * c.D, 512
    row = 2 * HKN * 136 if q8 else HK * 4
    vocab = c.n_vocab // 2 if lm_split and two else 0 if rank == 1 else c.n_vocab
    ns = sum(c.swa)
    p.per_token = (c.n_layer - ns) * row
    p.per_slot = ns * (c.n_swa + T) * row + c.n_swa * row
    big = max(2 * F * E, (2 * HQ + 2 * HK) * E)
    p.fixed = (T * (4 * E * 4 + max(E, F) // 32 * 36 + 3 * HQ * 4 + 2 * HK * 4 + 2 * F * 4) + 24 * vocab * 4 +
               1024 * 16 * 130 * 4 + 256 * MB + 2 * (big * 3 // 2) + SPARE + MISC)
    if any(block(t.name) >= 0 and gguf.TYPES[t.type][0] in ("Q4_K", "Q5_K") for t in m.tensors):    # G9_MMQ_Q4V
        p.fixed += big * 3 // 4
        if not two:    # G9_MMQ_Q4S: 16 fp32 columns a row, a layer and in the two slots
            p.fixed += (c.n_layer + 2) * (2 * F + 2 * HQ + 2 * HK + E) * 64
    if slots > 1:    # up to 64 columns a pass: 40 more rows of logits and attention partials
        p.fixed += 40 * (vocab * 4 + H * (256 if two else 128) * (c.D + 2) * 4)
    return p


def _ts_cut(c, t):
    """tsplit_cut.h: which side of a tensor the tensor split halves, 0 the row, 1 the rows, None for a whole copy a card."""
    if block(t.name) < 0:
        return None
    n = t.name.split(".", 2)[2]
    if n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight"):
        return 1
    if n in ("attn_output.weight", "ffn_down.weight"):
        return 0
    if c.recr[block(t.name)]:
        if n in ("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"):
            return 1
        if n in ("ssm_dt.bias", "ssm_a", "ssm_out.weight"):
            return 0
    return None


def tensor_plans(m, c, kv="f16", slots=1, mtp=True, head=None):
    """both cards of G9_TSPLIT, the dense Qwen model (fit_qwen_est's ts_rank) or Glimmer: half of what is cut, the head on the first."""
    if c.family == "glimmer":
        return [_glimmer_plan(m, c, kv == "q8_0", slots, r, glimmer_lm_split(m, c)) for r in (0, 1)]
    if c.family != "qwen" or c.moe:
        raise Unsupported("the tensor split plan covers the dense Qwen model")
    rank = copy(c)
    for key in ("H", "HK", "kh", "vh", "inner", "F"):
        if getattr(c, key) % 2:
            raise Unsupported("tensor split needs even head counts and widths")
        setattr(rank, key, getattr(c, key) // 2)
    out = []
    for r in (0, 1):
        half = copy(m)
        half._mat = []
        for t in m.tensors:
            if t.name == PLE or r and t.name in ("output.weight", "token_embd.weight"):
                continue
            side = _ts_cut(c, t)
            if side is not None:
                t = copy(t)
                t.ne = [n // 2 if i == side else n for i, n in enumerate(t.ne)]
            half._mat.append((t.name, block(t.name), mat_bytes(t)))
        out.append(plan(half, rank, kv, slots, mtp, head, ckpt=0))
    return out


def split_plan(m, c, free_far, free_home, kv="f16", slots=1, mtp=True, head=None):
    """the layer split G9_SPLIT=far,home as the engine picks it: (K, far Plan, home Plan, most context). Qwen models only."""
    if not c.can_split:
        raise Unsupported("this model has no layer split")
    mtp = mtp and (c.has_mtp or head is not None)
    best = None
    for k in range(max(1, c.ple_layer + 1), c.n_layer):
        far = qwen_part(m, c, kv, 0, mtp, head, 0, k, False, slots)
        home = qwen_part(m, c, kv, 0, mtp, head, k, c.n_layer, True, slots)
        mx, diff = min(far.max_ctx(free_far, slots), home.max_ctx(free_home, slots)), abs(far.weights - home.weights)
        if best is None or mx > best[3] or (mx == best[3] and diff < best[4]):
            best = (k, far, home, mx, diff)
    if best is None:
        raise Unsupported("too few layers to split")
    return best[:4]


def row_plan(m, c, kv, slots, mtp, head):
    """Qwen4's conservative per-rank allocation from fit_qwen_ctx."""
    rank = copy(c)
    for key in ("H", "HK", "kh", "vh", "inner"):
        count = getattr(c, key)
        if count % 2:
            raise Unsupported("row split needs even attention and recurrent head counts")
        setattr(rank, key, count // 2)
    p = plan(m, rank, kv, slots, mtp, head, ckpt=0)
    for t in m.tensors:
        if block(t.name) >= c.n_layer and (not mtp or head is not None):
            continue
        side = _rs_cut(c, t)
        if side is not None:
            half = copy(t)
            half.ne = [n // 2 if i == side else n for i, n in enumerate(t.ne)]
            p.weights -= mat_bytes(t) - mat_bytes(half)
    return p


def _rs_cut(c, t):
    """tsplit_cut.h's rs_cut: which side of a Qwen4 tensor the row split halves, as _ts_cut. The MTP block keeps whole experts."""
    if t.name == "output.weight":
        return 1
    il = block(t.name)
    if il < 0:
        return None
    n = t.name.split(".", 2)[2]
    if n in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
        return 1
    if il >= c.n_layer or n in ("attn_output.weight", "ssm_out.weight"):
        return None
    return 1 if n in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight") else _ts_cut(c, t) if n.startswith(("attn_", "ssm_")) else None


# ----------------------------------------------------------------------------------------- heads, kernels, what a file is

def find_head(m, c):
    """the separate MTP head g9-server would load from the model's folder: (Model or None, note)."""
    if c.family not in ("qwen", "chonk", "gemma4"):
        return None, ""
    d, ok, notes = os.path.dirname(os.path.abspath(m.path)), [], []
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith("mtp-") and n.endswith(".gguf") and len(n) > 9)
    except OSError:
        return None, ""
    for n in names:
        p = os.path.join(d, n)
        if not os.path.isfile(p) or os.path.realpath(p) == os.path.realpath(m.path):
            continue
        try:
            h = gguf.Model(p)
            why = head_mismatch(h, m, c)
        except GGUFError:
            why = "malformed GGUF metadata"
        except OSError:
            why = "the file is unreadable"
        if why:
            notes.append("%s does not fit this model: %s" % (n, why))
        else:
            ok.append(h)
    if len(ok) > 1:
        return None, "several MTP heads match (%s): none is loaded; keep one, or pass --mtp-file" % ", ".join(os.path.basename(h.path) for h in ok)
    return (ok[0] if ok else None), "; ".join(notes)


def head_mismatch(h, m, c):
    if h.missing or h.short:
        return "its GGUF is incomplete"
    if c.family == "gemma4":   # a model of its own (arch gemma4-assistant), not a block of the trunk
        same = h.arch == "gemma4-assistant" and h.get(".embedding_length_out", -1) == c.E and h.tensor("token_embd.weight").ne[1] == c.n_vocab
        return "" if same else "it is not a drafter for this model's shape"
    if h.arch != m.arch:
        return "it is for %s, the model is %s" % (h.arch or "?", m.arch)
    if h.get(".embedding_length", -1) != c.E:
        return "embedding length %s, the model has %d" % (h.get(".embedding_length", -1), c.E)
    pre = "blk.%d." % c.n_layer
    if pre + "nextn.eh_proj.weight" not in h.by_name:
        return "no %snextn.eh_proj.weight" % pre
    if c.family == "chonk":
        hc = config(h)
        return "" if hc.draft_only and (hc.n_layer, hc.n_vocab) == (c.n_layer, c.n_vocab) else "it is not a head for this model's shape"
    la = max([i for i in range(c.n_layer) if not c.recr[i]] or [-1])
    for t in h.tensors:
        if t.name.startswith(pre):
            r = m.by_name.get(t.name) or m.by_name.get("blk.%d.%s" % (la, t.name[len(pre):]))
            if r and r.ne != t.ne:
                return "%s has another shape" % t.name
    return ""


def structure(m, c):
    """what a Qwen file must have in each layer (the first checks of load_qwen): [problem], at most one a kind."""
    if c.family != "qwen":
        return []
    out = {}
    for i in range(c.n_layer):
        if c.recr[i]:
            names = ("attn_qkv_gate", "ssm_beta_alpha", "ssm_conv1d", "ssm_out") if c.qwen4 else ("attn_qkv", "attn_gate", "ssm_conv1d", "ssm_out")
        else:
            names = ("attn_q", "attn_k", "attn_output")
        if c.moe:
            names += ("ffn_gate_inp", "ffn_down_exps", "ffn_down_shexp")
        else:
            names += ("ffn_up", "ffn_down")
        for n in names:
            t = "blk.%d.%s.weight" % (i, n)
            if t not in m.by_name:
                out.setdefault(n, "no tensor %s: Ruby would refuse it (a part missing, or another converter's layout)" % t)
    return list(out.values())[:3]


def kernel_gaps(m, c):
    """matrices this version has no decode or prefill kernel for: [(tensor name, type, why)] (matrix_kernel_gap)."""
    out = []
    for t in m.tensors:
        name, n_mat = gguf.TYPES[t.type][0], t.ne[2] * t.ne[3]
        if t.name in ("token_embd.weight", PLE):
            continue
        if c.family == "qwen":
            mat = t.n_dims >= 2 and not any(s in t.name for s in ("ssm_conv1d", "ple_conv1d", "norm")) and \
                not (c.qwen4 and "ffn_gate_inp.weight" in t.name)
        elif c.family == "glimmer":
            mat = t.n_dims >= 2
        else:
            mat = t.name == "output.weight" or any(s in t.name for s in (
                ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight", "_exps.weight"))
        if not mat:
            continue
        if name not in V4:
            out.append((t.name, name, "no kernel"))
        elif n_mat > 1:
            if gguf.TYPES[t.type][1] == 1:
                out.append((t.name, name, "no kernel for unquantised experts"))
        elif t.name != "output.weight" and name not in PREFILL and not (t.ne[1] <= 64 and ("ssm_alpha" in t.name or "ssm_beta" in t.name)):
            out.append((t.name, name, "decode only, no prefill kernel"))
    return out


def kind(m):
    """what a GGUF is for Ruby: (chat | projector | mtp-head | drafter | adapter | embed | other, a sentence)."""
    if m.meta.get("general.type") == "adapter" or "adapter.type" in m.meta:
        return "adapter", "a LoRA adapter: pass it separately with --adapter or --lora"
    if m.arch == "clip":
        return "projector", "a vision projector: give it to a chat model with --mmproj (Docker: MMPROJ)"
    if m.arch == "dflash":
        return "drafter", "a DFlash drafter: give it to its model with --dflash"
    if m.arch in ("qwen35", "qwen35moe", "qwen4exp", "nemochonk") and "blk.0.attn_norm.weight" not in m.by_name and \
            not any(t.name.startswith("blk.0.") for t in m.tensors) and any(".nextn." in t.name for t in m.tensors):
        return "mtp-head", "a separate MTP head: put it next to its model (g9-server loads mtp-*.gguf from there)"
    if m.arch == "gemma4-assistant":
        return "mtp-head", "a Gemma 4 drafter: put it next to its model (g9-server loads mtp-*.gguf from there)"
    if m.arch in FAMILY:
        return "chat", "a chat model of a kind Ruby runs"
    if m.arch == "clef2":
        return "other", "Clef-2 runs in its own server (models/clef-2/README.md), not in g9-server"
    if m.arch in ("qwen3", "bert"):
        return "embed", "architecture %s: not a chat model in Ruby. A Qwen3 embedding or reranker model goes to --embed / --rerank" % m.arch
    return "other", "architecture %s is not supported by this version of Ruby" % (m.arch or "(none)")
