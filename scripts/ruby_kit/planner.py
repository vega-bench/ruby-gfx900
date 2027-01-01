"""One plan for every view (inspect, configure, doctor, catalog, profile): open a model, find its head, fit it on cards."""
import os

from . import fit, gguf
from .common import GB, KitError, clean

COMFORT = 32768            # below this an agent runs out of room: a split is taken before a smaller context on one card
TARGET = 131072            # the context asked for when none is given


class Loaded:
    """a chat model's file(s): m (gguf.Model), c (fit.Config), head (gguf.Model or None), notes, problems."""

    def __init__(self, path, head=True, lookup=None):
        """lookup: the Qwen4 n-gram table's own file, when it is kept away from the model (G9_PLE)."""
        self.path = path
        try:
            self.m = gguf.Model(path)
        except OSError as e:
            raise KitError("%s: %s" % (path, e.strerror))
        except gguf.GGUFError as e:
            raise KitError("%s: %s" % (path, clean(e)))
        self.kind, self.what = fit.kind(self.m)
        self.c, self.head, self.head_note, self.problems = None, None, "", []
        for p in self.m.missing if not (lookup and self.table_elsewhere()) else []:
            self.problems.append("%s is missing: this model needs all its parts in one folder" % os.path.basename(p) +
                                 (" (its one tensor is the lookup table: G9_PLE or ruby library --lookup may name another copy)" if self.table_elsewhere() else ""))
        total = self.m.meta.get("split.count", 1)
        for f in self.m.files:
            filename = os.path.basename(f.path)
            part = gguf.PART.search(filename)
            arch = f.meta.get("general.architecture", self.m.arch)
            if part and total > 1 and (
                arch != self.m.arch or f.meta.get("split.count", total) != total
                or f.meta.get("split.no", int(part[1]) - 1) != int(part[1]) - 1
            ):
                self.problems.append("%s has incompatible shard metadata" % filename)
            if f.short:
                self.problems.append("%s ends %.1f MB early: an incomplete download" % (os.path.basename(f.path), f.short / 1e6))
        if self.kind != "chat":
            return
        try:
            self.c = fit.config(self.m)
            self.problems += fit.structure(self.m, self.c)
        except gguf.GGUFError as e:
            self.problems.append("Ruby would refuse it: %s" % clean(e))
            return
        gaps = fit.kernel_gaps(self.m, self.c)
        if gaps:
            self.problems.append("no GPU kernel for %d of its matrices (%s: %s, %s); another quant is needed" % (
                len(gaps), clean(gaps[0][0], 60), gaps[0][1], gaps[0][2]))
        if head:
            self.head, self.head_note = fit.find_head(self.m, self.c)

    def table_elsewhere(self):
        """the engine's rule (GGUFFile::open): a Qwen4 split model may lack a part when its one tensor is the n-gram table."""
        want = self.m.meta.get("split.tensors.count")
        return (self.m.arch == "qwen4exp" and bool(self.m.missing) and type(want) is int
                and want - len(self.m.tensors) == 1 and fit.PLE not in self.m.by_name)

    @property
    def mtp(self):
        return bool(self.c and (self.c.has_mtp or self.head))

    @property
    def host_ram(self):
        """bytes of the n-gram table that stays in system memory (Qwen4)."""
        t = getattr(self, "lookup", None) or self.m.by_name.get(fit.PLE)
        return t.nbytes if t else 0

    def need_chat(self):
        if self.kind != "chat":
            raise KitError("%s: %s" % (os.path.basename(self.path), self.what))
        if self.problems:
            raise KitError("%s: %s" % (os.path.basename(self.path), "; ".join(self.problems)))
        return self


class Fit:
    """one way to run a model: cards (indices), split ("far,home" as device numbers of the sorted cards, or None), kv, mtp,
    max_ctx, K (first layer of the home card), need: {card index: function ctx -> bytes}."""


def one_card(L, card, kv, mtp, slots=1, kv_host=False):
    f = Fit()
    p = fit.plan(L.m, L.c, kv, slots, mtp, L.head if mtp else None, kv_host)
    f.cards, f.split, f.kv, f.mtp, f.slots, f.K = [card["index"]], None, kv, mtp and L.mtp, slots, 0
    f.max_ctx = min(p.max_ctx(free(card), slots), L.c.n_ctx_train or 1 << 22)
    f.plans, f.free = {card["index"]: p}, {card["index"]: free(card)}
    return f


def two_cards(L, a, b, kv, mtp, slots=1):
    """the layer split over two cards, in the order that holds the longer context (it matters when they differ)."""
    best = None
    lo, hi = sorted((a, b), key=lambda c: c["index"])
    for far, home in ((hi, lo), (lo, hi)):
        K, pf, ph, mx = fit.split_plan(L.m, L.c, free(far), free(home), kv, slots, mtp, L.head if mtp else None)
        f = Fit()
        f.cards, f.kv, f.mtp, f.slots, f.K = [lo["index"], hi["index"]], kv, mtp and L.mtp, slots, K
        f.split = "1,0" if far is hi else "0,1"
        f.max_ctx = min(mx, L.c.n_ctx_train or 1 << 22)
        f.plans, f.free = {far["index"]: pf, home["index"]: ph}, {far["index"]: free(far), home["index"]: free(home)}
        if best is None or f.max_ctx > best.max_ctx:
            best = f
    return best


def free(card):
    return card.get("free", max(0, card["vram"] - int(0.2 * GB)))     # as ruby pull: an idle card less 0.2 GB


def ways(L, cards, kv=None, mtp=None, slots=1, split=None, kv_host=False):
    """every way to run L on cards, the preferred first: MTP before none, one card before two, f16 before q8_0."""
    out = []
    order = sorted(cards, key=lambda c: -free(c))
    kvs = [kv] if kv else ["f16", "q8_0"] if L.c.kv_q8 else ["f16"]
    if kv == "tq4" and L.c.family != "qwen":
        raise KitError("TQ4 KV requires Qwen; try f16 or q8_0")
    if kv == "q8_0" and not L.c.kv_q8:
        raise KitError("this model runs with an f16 KV cache only")
    if slots > L.c.slots_max:
        raise KitError("this model decodes at most %d request%s at once" % (L.c.slots_max, "s" if L.c.slots_max > 1 else ""))
    for m in ([mtp] if mtp is not None else [True, False] if L.mtp else [False]):
        for n in (1, 2):
            if n == 1 and split is True or n == 2 and (split is False or len(order) < 2 or not L.c.can_split or kv_host):
                continue
            for q in kvs:
                out.append(one_card(L, order[0], q, m, slots, kv_host) if n == 1 else two_cards(L, order[0], order[1], q, m, slots))
    if not out:
        raise KitError("no layout to try: a split needs two cards and a Qwen model")
    return out


def context(ctx):
    """a requested context: None or 0 = automatic (None), else within what a server accepts."""
    if not ctx:
        return None
    if not fit.MIN_CTX <= ctx <= 1 << 22:
        raise KitError("--ctx %d: set a context from %d to %d tokens, or 0 for an automatic one" % (ctx, fit.MIN_CTX, 1 << 22))
    return ctx


def pick(L, cards, ctx=None, **kw):
    """the way to run it, and its context. With ctx: the first that holds it. Without: the first that holds
    min(trained, 128K); else the first with a comfortable context; else the longest."""
    ctx = context(ctx)
    w = ways(L, cards, **kw)
    best = max(w, key=lambda f: f.max_ctx)
    if best.max_ctx < fit.MIN_CTX:
        f = min(w, key=lambda f: max(p.need(fit.MIN_CTX, f.slots) - f.free[i] for i, p in f.plans.items()))
        over = max(p.need(fit.MIN_CTX, f.slots) - f.free[i] for i, p in f.plans.items())
        raise KitError("%s does not fit these cards: the closest way is %.1f GB short with a %d-token context. A smaller quant is needed%s." % (
            os.path.basename(L.path), over / GB, fit.MIN_CTX,
            "" if f.split or len(cards) > 1 or not L.c.can_split else ", or a second card"))
    if ctx:
        for f in w:
            if f.max_ctx >= ctx:
                return f, ctx
        raise KitError("--ctx %d does not fit: the most here is %d" % (ctx, best.max_ctx))
    goal = min(L.c.n_ctx_train or TARGET, TARGET)
    for want in (goal, min(goal, COMFORT)):
        for f in w:
            if f.max_ctx >= want:
                return f, min(f.max_ctx, goal)
    return best, best.max_ctx


def registry_vram(f, ctx, need_gb):
    """the fit as the numbers ruby serve plans with: need_gb(vram, ctx, kv, split) gives what the engine's check wants on
    the fuller card, slots included (ruby.py adds 0.3 GB of its own and scales a q8_0 cache by 0.53)."""
    scale = {"q8_0": 0.53, "tq4": 0.265}.get(f.kv, 1.0)
    ps = list(f.plans.values())
    kib = max(p.kib(f.slots) for p in ps)
    buf = max(p.buffers(f.slots) for p in ps) / GB
    most = max(p.need(ctx, f.slots) for p in ps) / GB
    w = most - buf - ctx * kib * 1024 / GB
    n = 2 if f.split else 1
    v = {"weights_gb": round(w * n, 3), "buffers_gb": round(buf - 0.3, 3), "kv_kib": round(kib * n / scale, 2), "fit": 1}
    v["weights_gb"] = round(v["weights_gb"] - n * (need_gb(v, ctx, f.kv, bool(f.split)) - most), 3)   # the roundings
    return v
