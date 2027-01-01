"""JSON-only planning contract for the CLI and the management API."""

from .common import NAME
from .fit import MIN_CTX

GIB = 1 << 30
PRESETS = {
    "chat": (8192, 1, "One interactive conversation with modest cache use."),
    "coding": (32768, 1, "A larger window for code and tool results."),
    "agents": (32768, 2, "Two agent conversations, each with a full context cache."),
    "long": (131072, 1, "One large context. Long prompts need extra memory and time."),
    "throughput": (8192, 4, "Four concurrent requests, each with its own cache."),
}
LAYOUTS = ("auto", "single", "layer", "row", "tensor")
KV = ("f16", "q8_0", "tq4")
# Manifest baselines (decimal GB, KiB/token); select a quant's facts when available.
BASELINES = {
    "qwen4": ("qwen4exp", 2.4, 26, 8),
    "qwen3.8-27b": ("qwen35", 3.8, 68, 8),
    "inkling": ("inkling2", 4.1, 32, 8),
}
QWEN = ("qwen35", "qwen35moe", "qwen4exp")
ARCHES = (*QWEN, "inkling2", "inkling2_loop", "muse-glimmer", "flint", "nemotron_h_moe", "nemochonk", "gemma4")
RESERVE = 200_000_000 / GIB
STARTUP = 300_000_000 / GIB


def number(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum


def integer(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def settings_for(payload):
    """Resolve defaults while preserving an explicit value, including MTP off."""
    preset = payload.get("preset", "chat")
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError("Choose chat, coding, agents, long or throughput for preset.")
    default_ctx, default_slots, tradeoff = PRESETS[preset]
    settings = {"preset": preset, "ctx": payload.get("ctx", default_ctx),
                "slots": payload.get("slots", default_slots), "kv": payload.get("kv", "f16"),
                "mtp": payload.get("mtp", "auto"), "layout": payload.get("layout", "auto"),
                "kv_host": payload.get("kv_host", False), "adapter": payload.get("adapter", "none")}
    if not integer(settings["ctx"], MIN_CTX, 1 << 22):
        raise ValueError("Set ctx to an integer between 4096 and 4194304.")
    if not integer(settings["slots"], 1, 8):
        raise ValueError("Set slots to an integer between 1 and 8.")
    if settings["kv"] not in KV or settings["layout"] not in LAYOUTS:
        raise ValueError("Choose a documented KV format and layout.")
    mtp = settings["mtp"]
    if type(mtp) is bool:
        settings["mtp"] = "auto" if mtp else 0
    elif mtp != "auto" and not integer(mtp, 0, 7):
        raise ValueError("Set mtp to auto, off (0), or a depth from 1 to 7.")
    if type(settings["kv_host"]) is not bool or settings["adapter"] not in ("none", "gguf", "lora"):
        raise ValueError("Set kv_host to a boolean and adapter to none, gguf or lora.")
    return settings, tradeoff


def incompatible(settings, arch, slots_max=None, ctx_max=None, draft="unknown"):
    """Return actionable errors for combinations with known backend restrictions."""
    layout, kv, slots = (settings[k] for k in ("layout", "kv", "slots"))
    adapter = settings["adapter"]
    if ctx_max and settings["ctx"] > ctx_max:
        return "Reduce context to the model's recorded limit of %d tokens." % ctx_max
    if slots_max and slots > slots_max:
        return "Reduce slots to %d or fewer for this model." % slots_max
    if layout == "tensor" and slots > 4:
        return "Use at most four slots on a tensor split, or choose a layer split."
    if arch and layout == "layer" and arch not in QWEN:
        return "This architecture has no layer split. Choose one card."
    if arch and layout == "row" and arch != "qwen4exp":
        return "Choose layer for Qwen3.x or tensor for Muse Glimmer. Row split requires Qwen4."
    if arch and layout == "tensor" and arch not in ("qwen35", "muse-glimmer"):
        return "Choose layer for Qwen4 or one card for a model without tensor split support."
    if arch and kv == "tq4" and arch not in QWEN:
        return "This architecture does not support TQ4. Choose f16."
    if arch in ("flint", "nemotron_h_moe", "nemochonk", "gemma4") and kv != "f16":
        return "%s uses f16 KV. Choose f16." % {"flint": "Flint", "nemochonk": "NemoChonk", "gemma4": "Gemma 4"}.get(arch, "Cascade-3")
    if settings["kv_host"] and (arch and arch != "qwen4exp" or layout not in ("single", "auto")):
        return "Host KV planning requires Qwen4 on one card. Choose single or turn host KV off."
    if adapter != "none" and arch and arch not in QWEN:
        return "Adapters require a supported Qwen model. Remove the adapter or select Qwen."
    if adapter == "lora" and layout not in ("single", "auto") or adapter != "none" and layout == "row":
        return "Choose one card for this adapter, or remove it."
    if layout == "tensor" and draft == "external" and settings["mtp"]:
        return "Tensor split cannot use a separate MTP head. Turn MTP off or choose layer."
    if draft == "none" and type(settings["mtp"]) is int and settings["mtp"] > 0:
        return "This model has no MTP head. Turn MTP off."
    return None


def card_row(index, capacity, weights=None, kv=None, work=None, draft=None, projector=None, adapter=None):
    reserve = min(capacity, RESERVE)
    budget = capacity - reserve
    parts = dict(weights_gib=weights, kv_gib=kv, work_gib=work, draft_gib=draft,
                 projector_gib=projector, adapter_gib=adapter)
    used = sum(parts.values()) if all(v is not None for v in parts.values()) else None
    return dict(parts, index=index, capacity_gib=capacity, budget_gib=budget, used_gib=used,
                reserved_gib=reserve, free_gib=None if used is None else budget - used)


def evaluate(rows, settings, active, warnings, host, quality="estimated", tradeoff=None):
    selected = [rows[i] for i in active]
    limit = min(selected, key=lambda row: row["free_gib"])["index"] if selected and all(
        row["free_gib"] is not None for row in selected) else None
    return {"fits": None if limit is None else rows[limit]["free_gib"] >= -1e-12,
            "cards": rows, "warnings": warnings, "settings": settings, "host_gib": host,
            "limiting_card": limit, "active_cards": active, "confidence": quality, "tradeoff": tradeoff}


def estimate(cards, weights, cache, shared_cache, work, extras, layout):
    order = sorted(range(len(cards)), key=lambda i: -cards[i])
    if layout == "single":
        active, fractions = order[:1], [1]
    elif layout == "layer":
        active = order[:2]
        # Fixed buffers live on both ranks. Put the head on the larger card.
        head_extra = sum(extras)
        room = [cards[active[0]] - head_extra - RESERVE - work, cards[active[1]] - RESERVE - work]
        share = 0.5 + (room[0] - room[1]) / (2 * max(weights + cache, 0.01))
        fractions = [min(0.95, max(0.05, share)), 0]
        fractions[1] = 1 - fractions[0]
    else:
        active, fractions = order[:2], [0.5, 0.5]
    rows = [card_row(i, capacity, 0, 0, 0, 0, 0, 0) for i, capacity in enumerate(cards)]
    for rank, (i, ratio) in enumerate(zip(active, fractions)):
        draft, projector, adapter = extras if rank == 0 else (0, 0, 0)
        rows[i] = card_row(i, cards[i], weights * ratio, cache * ratio + shared_cache, work, draft, projector, adapter)
    return rows, active


def plan(payload):
    """Return JSON data only. Model facts are supplied as values by the caller.

    For quantized Qwen4, provide an explicit F16 kv_kib per slot-token,
    its unquantized kv_indexer_kib subset, and kv_shared_kib per context
    token outside that total. Use zero for a known absent allocation.
    With host KV, host_kv_device_kib describes the remaining device
    allocation per slot-token, excluding the shared term and fixed ring.
    """
    rows, settings, tradeoff = [], {}, None

    def unavailable(message, fits=None):
        return dict(evaluate(rows, settings, [], [message], None, "unavailable", tradeoff), fits=fits)

    if not isinstance(payload, dict):
        return unavailable("Send a JSON object.", False)
    cards = payload.get("cards")
    if not isinstance(cards, list) or not 1 <= len(cards) <= 8 or not all(number(g, 0, 256) for g in cards):
        return unavailable("Supply one to eight card capacities in GiB (0 to 256 each).", False)
    rows = [card_row(i, cap) for i, cap in enumerate(cards)]
    model = payload.get("model")
    if not isinstance(model, str) or not NAME.fullmatch(model):
        return unavailable("Select a registered model ID.", False)
    try:
        settings, tradeoff = settings_for(payload)
    except ValueError as error:
        return unavailable(str(error), False)
    facts = payload.get("model_facts", {})
    if not isinstance(facts, dict):
        return unavailable("Model facts must be an object.", False)
    arch, work_gb, kv_kib, slots_max = BASELINES.get(model, (None, None, None, None))
    arch = facts.get("arch", arch)
    if arch not in ARCHES:
        arch = None
    numeric = (("weights_gib", payload.get("weights_gib"), 2048),
               ("work_gib", facts.get("work_gib", None if work_gb is None else work_gb * 1e9 / GIB), 2048),
               ("kv_kib", facts.get("kv_kib", kv_kib), 1 << 20),
               ("kv_indexer_kib", facts.get("kv_indexer_kib"), 1 << 20),
               ("kv_shared_kib", facts.get("kv_shared_kib"), 1 << 20),
               ("draft_gib", facts.get("draft_gib"), 2048),
               ("projector_gib", facts.get("projector_gib", 0), 2048),
               ("projector_host_gib", facts.get("projector_host_gib", 0), 2048),
               ("adapter_gib", facts.get("adapter_gib"), 2048),
               ("host_base_gib", facts.get("host_base_gib"), 2048),
               ("host_kv_kib", facts.get("host_kv_kib"), 1 << 20),
               ("host_kv_device_kib", facts.get("host_kv_device_kib"), 1 << 20),
               ("host_kv_work_gib", facts.get("host_kv_work_gib"), 2048))
    if any(value is not None and not number(value, 0, maximum) for _, value, maximum in numeric):
        return unavailable("Memory facts must be finite non-negative numbers within the documented ranges.", False)
    values = {key: value for key, value, _ in numeric}
    slots_max = facts.get("slots_max", slots_max)
    ctx_max = facts.get("ctx_max")
    draft = facts.get("draft", "none" if arch and arch not in QWEN else "unknown")
    if draft not in ("unknown", "none", "external", "built-in") or (
        slots_max is not None and not integer(slots_max, 1, 8)
    ) or (ctx_max is not None and not integer(ctx_max, MIN_CTX, 1 << 22)):
        return unavailable("Check the model facts for slot, context and draft limits.", False)
    if draft == "none" and settings["mtp"] == "auto":
        settings["mtp"] = 0
    problem = incompatible(settings, arch, slots_max, ctx_max, draft)
    if problem:
        return unavailable(problem, False)
    layout = settings["layout"]
    if layout not in ("single", "auto") and len(cards) < 2:
        return unavailable("This layout needs two cards. Add a second budget or choose single.", False)
    if not arch or any(values[key] is None for key in ("weights_gib", "work_gib")):
        return unavailable("Memory or architecture facts are missing. Inspect the registered model and retry.")
    cache_kib, indexer_kib, shared_kib = (values[key] for key in ("kv_kib", "kv_indexer_kib", "kv_shared_kib"))
    if indexer_kib is not None and cache_kib is not None and indexer_kib > cache_kib:
        return unavailable("The unquantized indexer must be included in the F16 per-slot cache fact.", False)
    kv = settings["kv"]
    host = values["host_base_gib"]
    if host is not None:
        host += values["projector_host_gib"] or 0
    warnings = ["Planning estimate. Confirm peak allocations and selected paths on the target deployment."]
    if layout in ("row", "tensor"):
        warnings.append("Split weights include rank-specific or replicated tensors. A half-weight approximation cannot establish fit.")
    if kv == "tq4":
        warnings.append("TQ4 saves cache memory and can change model output.")
    if settings["kv_host"]:
        if host is None or shared_kib is None or any(values[key] is None for key in (
            "host_kv_kib", "host_kv_device_kib", "host_kv_work_gib"
        )):
            return unavailable("Host KV needs separate host rows, remaining device rows, shared cache and GPU ring facts.")
        cache_kib = values["host_kv_device_kib"]
        host += values["host_kv_kib"] * settings["ctx"] * settings["slots"] / (1 << 20)
    elif kv != "f16" and (arch == "qwen4exp" or indexer_kib is not None):
        if facts.get("kv_kib") is None or indexer_kib is None or shared_kib is None:
            return unavailable("Quantized indexed KV needs explicit F16, unquantized indexer and shared cache facts "
                               "(kv_kib, kv_indexer_kib, kv_shared_kib).")
        # Supported quantized Qwen heads have width 256. Scale K/V rows
        # only. The indexer retains its own representation in both modes.
        scale = {"q8_0": 272 / 512, "tq4": 136 / 512}[kv]
        cache_kib = (cache_kib - indexer_kib) * scale + indexer_kib
    elif cache_kib is None:
        return unavailable("The model's F16 cache fact is missing. Inspect the registered model and retry.")
    else:
        cache_kib *= {"f16": 1, "q8_0": 0.53, "tq4": 0.265}[kv]
    if host is None:
        warnings.append("Host memory is unknown. Check lookup table and projector requirements separately.")
    draft_gib = values["draft_gib"]
    total_weights = values["weights_gib"]
    if draft_gib is not None and draft_gib > total_weights:
        return unavailable("Draft weights must be included in the total weight budget.", False)
    trunk_weights = total_weights - (draft_gib or 0)
    if not settings["mtp"]:
        draft_gib = 0
    adapter_gib = values["adapter_gib"] if settings["adapter"] != "none" else 0
    uncertain = adapter_gib is None or layout in ("row", "tensor")
    if draft_gib is None:
        warnings.append("MTP weights are included in the supplied total. Their separate share is unknown.")
    if adapter_gib is None:
        warnings.append("Adapter allocation is unknown. Inspect its weights on the host.")
    if layout in ("row", "tensor"):
        largest = "replicated split weights"
    elif draft_gib is None or adapter_gib is None:
        largest = "MTP weights" if draft_gib is None else "adapter weights"
    else:
        largest = "work buffers and temporary allocations"
    cache = cache_kib * settings["slots"] * settings["ctx"] / (1 << 20)
    shared_cache = (shared_kib or 0) * settings["ctx"] / (1 << 20)
    work = values["work_gib"] + STARTUP
    if settings["kv_host"]:
        work += values["host_kv_work_gib"]
    options = [layout] if layout != "auto" else ["single"]
    if layout == "auto" and len(cards) > 1 and arch in QWEN and not settings["kv_host"] and settings["adapter"] != "lora":
        options.append("layer")
    extras = (draft_gib or 0, values["projector_gib"] or 0, adapter_gib or 0)
    results = []
    for option in options:
        rows, active = estimate(cards, trunk_weights, cache, shared_cache, work, extras, option)
        result = evaluate(rows, dict(settings, layout=option), active, warnings, host, tradeoff=tradeoff)
        results.append(result)
        if result["fits"]:
            break
    result = max(results, key=lambda r: (r["fits"], r["cards"][r["limiting_card"]]["free_gib"]))
    result["largest_uncertain_allocation"] = largest
    if uncertain:
        result.update(fits=None, confidence="partial")
    elif not result["fits"]:
        warnings.append("Choose a smaller quant, fewer slots, a shorter context or a supported two-card layout.")
    return result


def add(sub, common):
    p = sub.add_parser("plan", help="estimate placement for a JSON request from standard input")
    p.epilog = "Input and output use GiB. See docs/planning.md for the contract."


def run(args, rb):
    import json
    import sys

    raw = sys.stdin.read(65537)
    try:
        payload = json.loads(raw) if len(raw) <= 65536 else None
    except (ValueError, RecursionError):
        payload = None
    result = plan(payload)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["fits"] is not False else 1
