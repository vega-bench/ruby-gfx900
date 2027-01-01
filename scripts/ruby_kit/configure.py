"""ruby configure MODEL: the layout, context, KV cache and MTP that fit these cards, as a server command and a registry entry."""
import os
import shlex

from . import fit, planner
from .common import GB, NAME, KitError, card_live, clean, confirm, k, write_file
from .inspector import find


def mmproj_for(path, rb):
    """the projector the manifest pairs with this file, when it is in the same folder."""
    base = os.path.basename(path)
    for m in rb.load_manifest()["models"].values():
        if m.get("mmproj") and any(os.path.basename(q["files"][0]["path"]) == base for q in m["quants"].values()):
            p = os.path.join(os.path.dirname(path), m["mmproj"].get("name") or os.path.basename(m["mmproj"]["path"]))
            if os.path.isfile(p):
                return p
    return None


def known(path, rb):
    """(manifest key, title, quant) of a file the manifest lists, else (None, file name, "?")."""
    base = os.path.basename(path)
    for key, m in rb.load_manifest()["models"].items():
        for q, d in m["quants"].items():
            if os.path.basename(d["files"][0]["path"]) == base:
                return key, m["title"], q
    return None, base, "?"


def entry_for(L, f, ctx, rb, mdir, mmproj=None):
    """a ruby-models.json entry, as ruby add writes it, with the VRAM numbers of the real fit."""
    def rel(p):
        return os.path.basename(p) if p and os.path.dirname(os.path.abspath(p)) == os.path.abspath(mdir) else p

    key, title, quant = known(L.path, rb)
    arch = "inkling" if L.c.family == "inkling" else "qwen4" if getattr(L.c, "qwen4", False) else "qwen"
    e = {"title": title, "quant": quant, "arch": arch, "file": rel(L.path), "mmproj": rel(mmproj), "ctx": ctx, "kv": f.kv, "slots": f.slots,
         "mtp": "auto" if f.mtp else 0, "split": bool(f.split), "vram": planner.registry_vram(f, ctx, rb.need_gb),
         "host_ram_gb": round(L.host_ram / GB, 1), "files": [rel(x.path) for x in L.m.files] + ([rel(mmproj)] if mmproj else []) +
         ([rel(L.head.path)] if L.head and f.mtp else []), "source": "configured"}
    if key:
        e["model"] = key
    if f.split == "0,1":
        e["env"] = {"G9_SPLIT": "0,1"}                       # else 1,0, as server_args sets
    return e


def cards_now(cards, use_free):
    """notes about VRAM other programs hold; with use_free, plan with what is free now."""
    notes = []
    for c in cards:
        live = card_live(c)
        if live["used"] and live["used"] > 0.3e9:
            notes.append("card %d: %.1f GB is in use now%s" % (c["index"], live["used"] / GB, "" if use_free else
                         "; the plan is for an idle card (--free-now plans with what is free)"))
            if use_free:
                c["free"] = max(0, min(c["vram"], live["total"] or c["vram"]) - live["used"] - int(0.1 * GB))
    return notes


def run(a, rb):
    a.ctx = planner.context(a.ctx)
    if (a.preset or a.layout or a.kv_host or a.json or a.host_gib is not None or a.adapter or a.lora
            or a.mtp is not None or a.kv == "tq4"):
        return run_settings(a, rb)
    a.slots = a.slots or 1
    mdir = rb.models_dir(a.models_dir)
    L = planner.Loaded(find(a.model, a, rb)).need_chat()
    cards = rb.detect_cards(a.vram)
    if not cards:
        raise KitError("no gfx906 card found (--vram 16 or --vram 32,32 plans for another machine)")
    notes = cards_now(cards, a.free_now)
    f, ctx = planner.pick(L, cards, a.ctx, kv=a.kv, slots=a.slots, split=True if a.split else False if a.one_card else None,
                          mtp=False if a.no_mtp else None)
    mm = None if a.no_vision else os.path.abspath(os.path.expanduser(a.mmproj)) if a.mmproj else mmproj_for(L.path, rb)
    if a.mmproj and mm and not os.path.isfile(mm):
        raise KitError("%s not found" % a.mmproj)
    e = entry_for(L, f, ctx, rb, mdir, mm)
    rb.print_cards(cards)
    print("%s" % os.path.basename(L.path))
    print("  layout: " + ("split over cards %d and %d, the second part from layer %d" % (*f.cards, f.K) if f.split else "one card (card %d)" % f.cards[0]))
    print("  context: %s tokens%s, %s KV cache (most that fits this way: %s)" % (k(ctx), " in each of %d slots" % f.slots if f.slots > 1 else "", f.kv, k(f.max_ctx)))
    print("  MTP: " + ("on (%s)" % (os.path.basename(L.head.path) if L.head else "built-in head") if f.mtp else "off" + (
        " (with it, too little context is left)" if L.mtp and not a.no_mtp else " (no head)" if not L.mtp else "")))
    if f.kv == "q8_0" and not a.kv:
        print("  q8_0 because an f16 cache would hold less than that; --kv f16 keeps f16")
    for i, p in sorted(f.plans.items()):
        print("  card %d: %.1f GB of %.1f GB free: weights %.1f, buffers %.1f, KV %.1f" % (
            i, p.need(ctx, f.slots) / GB, f.free[i] / GB, p.weights / GB, p.buffers(f.slots) / GB,
            (p.need(ctx, f.slots) - p.weights - p.buffers(f.slots)) / GB))
    if mm:
        print("  vision: %s (runs on the CPU; no VRAM)" % os.path.basename(mm))
    if L.head_note:
        notes.append(clean(L.head_note))
    ram = rb.mem_total_gb()
    if L.host_ram and ram and ram < L.host_ram / GB + 4:
        notes.append("this model keeps %.1f GB in system memory and this machine has %.0f GB: expect it to read from disk" % (L.host_ram / GB, ram))
    if ctx < planner.COMFORT and not a.ctx:
        notes.append("under 32K tokens is short for coding agents")
    if f.kv == "f16" and not a.kv and not a.ctx and L.c.kv_q8 and ctx < min(L.c.n_ctx_train, planner.TARGET):
        q8 = max((w for w in planner.ways(L, cards, kv="q8_0", slots=a.slots, split=bool(f.split)) if w.mtp == f.mtp), key=lambda w: w.max_ctx)
        notes.append("a q8_0 cache holds %s: --kv q8_0" % k(q8.max_ctx))
    if f.split and not a.split:
        one = max(planner.ways(L, cards, kv=a.kv, slots=a.slots, split=False), key=lambda x: x.max_ctx)
        if one.max_ctx >= fit.MIN_CTX:
            notes.append("one card alone holds %s (%s KV, MTP %s): --one-card" % (k(one.max_ctx), one.kv, "on" if one.mtp else "off"))
    here = os.path.dirname(L.path)                          # the command mounts the folder the file is in
    shown = entry_for(L, f, ctx, rb, here, mm)
    for p in [x.path for x in L.m.files] + ([L.head.path] if L.head and f.mtp else []) + ([mm] if mm else []):
        if os.path.dirname(os.path.realpath(p)) != os.path.realpath(here):
            notes.append("%s is a link or in another folder: the container only sees %s, so put the file itself there for Docker" % (os.path.basename(p), here))
    for n in notes:
        print("  note: " + n)
    name = a.save or a.name or known(L.path, rb)[0] or "ruby"
    print()
    rb.print_command(shown, name, here, cards, f.cards)
    if a.write:
        path = os.path.abspath(os.path.expanduser(a.write))
        text = "#!/bin/sh\n# %s on %s, made by ruby configure\n%s\n" % (os.path.basename(L.path).replace("\n", " "), "two cards" if f.split else "one card",
                                                                      "exec " + rb.docker_command(shown, name, here, rb.devices_env(cards, f.cards)))
        if os.path.exists(path) and not confirm("%s exists. Replace it (a copy is kept)?" % path, a.yes):
            return 1
        old = write_file(path, text, 0o755)
        print("Wrote %s%s. Start the server: sh %s" % (path, " (the old one is %s)" % old if old else "", shlex.quote(path)))
    if a.save:
        rpath = rb.registry_path(mdir, a.registry)
        reg = rb.load_registry(rpath)
        if a.save in reg["models"] and not confirm("%r is recorded already. Replace its settings (a copy of the file is kept)?" % a.save, a.yes):
            return 1
        save_entry(rb, rpath, reg, a.save, e)
        print("Recorded as %r in %s; ruby serve serves it." % (a.save, rpath))
        print_cold_load_limit(e)
    return 0


def save_entry(rb, rpath, reg, name, e):
    """put an entry in the registry, keeping a dated copy of the old file. reg is the registry the user was asked about: the
    file is read again, so entries other commands wrote since then stay."""
    import json
    with rb.registry_lock(rpath):
        now = rb.load_registry(rpath)
        if now["models"].get(name) != reg["models"].get(name):
            raise KitError("%r was changed by another command in the meantime: nothing was written, run this again" % name)
        now["models"][name] = e
        write_file(rpath, json.dumps(now, indent=2) + "\n", 0o644)


def saved_environment(entry, loaded):
    """Keep only the environment overrides needed by a registry launch."""
    env = dict(entry.get("env") or {})
    if env.get("G9_KV") in ("q8_0", "tq4") or os.environ.get("G9_KV") not in ("q8_0", "tq4"):
        env.pop("G9_KV", None)  # the non-default KV types are already explicit server arguments
    if env.get("G9_KV_HOST") == "0" and os.environ.get("G9_KV_HOST", "") in ("", "0"):
        del env["G9_KV_HOST"]
    if (env.get("G9_VISION_GPU") == "0" and loaded.c.family == "qwen"
            and os.environ.get("G9_VISION_GPU", "") in ("", "0")):
        del env["G9_VISION_GPU"]
    if entry.get("split") and env.get("G9_SPLIT") == "1,0":
        del env["G9_SPLIT"]  # ruby serve supplies this order for layer splits
    return env


def saved_launch(entry, loaded, auto_head):
    """Remove redundant overrides and keep explicit companion selection."""
    entry = dict(entry)
    env = saved_environment(entry, loaded)
    if env:
        entry["env"] = env
    else:
        entry.pop("env", None)

    args = list(entry.get("args") or ())
    head = entry.pop("mtp_file", None)
    if head and (auto_head is None or os.path.realpath(auto_head.path) != os.path.realpath(head)):
        # Explicit head selection is a custom launch argument and follows the
        # same conservative admission rule as other custom arguments.
        args.extend(["--mtp-file", head])
    if args:
        entry["args"] = args
    else:
        entry.pop("args", None)
    return entry


def print_cold_load_limit(entry):
    requirements = sorted(entry.get("env") or {})
    if entry.get("args"):
        requirements.append("custom launch arguments")
    if requirements:
        print("Protected cold load is unavailable for this entry because it requires %s. "
              "Use a standalone launch from ruby configure." % ", ".join(requirements))


def parse_mtp(value):
    import argparse

    if value == "auto":
        return value
    if value in tuple(map(str, range(8))):
        return int(value)
    raise argparse.ArgumentTypeError("choose auto or a depth from 0 to 7")


def add(sub, common):
    p = sub.add_parser("configure", help="the server command that fits a model to these cards")
    p.add_argument("model", help="a GGUF, or the name of a model in the models folder")
    p.add_argument("--ctx", type=int, help="this context, 4096 to 4194304 (0 or left out: up to 131072, what fits)")
    p.add_argument("--slots", type=int, choices=range(1, 9), metavar="N", help="requests at once, each with the full context")
    from .plan224 import KV, LAYOUTS, PRESETS

    p.add_argument("--kv", choices=KV)
    p.add_argument("--preset", choices=PRESETS)
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--kv-host", action="store_true", default=None)
    p.add_argument("--host-gib", type=float, help="optional host RAM budget in GiB")
    p.add_argument("--json", action="store_true", help="return the estimate as JSON")
    adapters = p.add_mutually_exclusive_group()
    adapters.add_argument("--adapter", help="single LoRA GGUF to validate")
    adapters.add_argument("--lora", help="stacked/PEFT adapter path for a compatibility preview")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--split", action="store_true", help="only a split over two cards")
    g.add_argument("--one-card", action="store_true", help="only one card")
    mtp = p.add_mutually_exclusive_group()
    mtp.add_argument("--no-mtp", action="store_true")
    mtp.add_argument("--mtp", type=parse_mtp, help="auto or a draft depth from 0 to 7")
    p.add_argument("--mmproj", help="a vision projector (default: the model's own when it is in the folder)")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--free-now", action="store_true", help="plan with the VRAM that is free now, not with idle cards")
    p.add_argument("--name", help="the name in the command")
    p.add_argument("--save", metavar="NAME", help="record it in ruby-models.json for ruby serve")
    p.add_argument("--write", metavar="FILE.sh", help="write the Docker command to a script")
    p.add_argument("--yes", action="store_true", help="do not ask")
    common(p)


def selected(a, loaded, cards, mm):
    """Plan explicit 2.2.4 settings with the engine's GGUF allocation model."""
    from . import plan224

    requested = {key: getattr(a, key) for key in ("preset", "ctx", "slots", "kv", "mtp", "layout", "kv_host")
                 if getattr(a, key) is not None}
    if a.no_mtp:
        requested["mtp"] = 0
    if a.one_card or a.split:
        requested["layout"] = "single" if a.one_card else "layer"
    requested["adapter"] = "gguf" if a.adapter else "lora" if a.lora else "none"
    try:
        settings, tradeoff = plan224.settings_for(requested)
    except ValueError as error:
        raise KitError(str(error)) from error
    c, model = loaded.c, loaded.m
    if settings["mtp"] == "auto" and not loaded.mtp:
        settings["mtp"] = 0
    shape = "external" if loaded.head else "built-in" if c.has_mtp else "none"
    error = plan224.incompatible(settings, model.arch, c.slots_max, c.n_ctx_train, shape)
    if error:
        raise KitError(error)
    if settings["kv"] in ("q8_0", "tq4") and c.family == "qwen" and (c.D != 256 or c.H > 8 * c.HK):
        raise KitError("Quantised KV needs 256-wide heads and at most eight query heads per KV head. Choose f16.")
    if settings["kv"] == "q8_0" and not c.kv_q8:
        raise KitError("This model needs f16 KV. Choose --kv f16.")
    if settings["kv_host"] and not c.idx_pool:
        raise KitError("Host KV needs a Qwen4 indexed-attention GGUF. Turn it off for this model.")
    projector_size = 0
    if mm:
        from .library import companion

        projector_size = companion(mm, "projector", loaded).size
    adapter_bytes = 0
    if a.adapter:
        from . import gguf

        adapter = gguf.Model(a.adapter)
        if (adapter.meta.get("general.type") != "adapter" or adapter.meta.get("adapter.type") != "lora" or adapter.arch != model.arch or adapter.missing or adapter.short):
            raise KitError("Select a complete LoRA GGUF for this architecture.")
        adapter_bytes = gguf_adapter_bytes(adapter, model)
    if a.lora and not (os.path.isdir(a.lora) or os.path.isfile(a.lora)):
        raise KitError("The LoRA file or directory is missing.")
    ctx, slots, kv, mtp = (settings[key] for key in ("ctx", "slots", "kv", "mtp"))
    layout, host = settings["layout"], settings["kv_host"]
    dense = host and ctx < c.qsa_from
    if dense:
        host = False    # the engine keeps every KV row on the card below that context (qsa_active)
    if layout in ("layer", "row", "tensor") and len(cards) < 2:
        raise KitError("This layout needs two cards. Specify two budgets or choose single.")

    # Compute in bytes, check the complete boundary and only then present GiB.
    by_index = {card["index"]: n for n, card in enumerate(cards)}
    order = sorted(cards, key=lambda card: -planner.free(card))
    if layout in ("row", "tensor"):
        if layout == "tensor" and c.family != "glimmer" and (model.arch != "qwen35" or c.n_layer != 64):
            raise KitError("Tensor fit planning is available for Qwen3.8-27B and Muse Glimmer. Choose single or use the backend fit check.")
        f = planner.one_card(loaded, order[0], kv, bool(mtp), slots)
        f.cards = sorted(card["index"] for card in order[:2])
        f.free = {card["index"]: planner.free(card) for card in order[:2]}
        head = loaded.head if mtp else None
        if layout == "row":
            rank = fit.row_plan(model, c, kv, slots, bool(mtp), loaded.head if mtp else None)
            trunk = fit.row_plan(model, c, kv, slots, False, None)
        else:
            rank = fit.tensor_plans(model, c, kv, slots, bool(mtp), head)    # the first card also holds the output matrix
            trunk = fit.tensor_plans(model, c, kv, slots, False)
        if layout == "row":
            rank, trunk = [rank] * 2, [trunk] * 2
        f.plans = dict(zip(f.cards, rank))
        f.max_ctx = min([f.plans[i].max_ctx(f.free[i], slots) for i in f.cards] + [c.n_ctx_train or 1 << 22])
        draft_by_card = {i: p.weights - t.weights for i, p, t in zip(f.cards, rank, trunk)}
    else:
        split = False if layout == "single" or host or a.lora else True if layout == "layer" else None
        choices = planner.ways(loaded, cards, kv=kv, mtp=bool(mtp), slots=slots, split=split, kv_host=host)
        f = next((x for x in choices if x.max_ctx >= ctx), max(choices, key=lambda x: x.max_ctx))
        layout = "layer" if f.split else "single"
        draft_by_card = {}
        for i, allocation in f.plans.items():
            if not mtp:
                draft_by_card[i] = 0
            elif f.split:
                home = f.cards[int(f.split.split(",")[1])]
                if i == home:
                    trunk = fit.qwen_part(model, c, kv, 0, False, None, f.K, c.n_layer, True, slots)
                    draft_by_card[i] = allocation.weights - trunk.weights
            else:
                trunk = fit.plan(model, c, kv, slots, False, kv_host=host)
                draft_by_card[i] = allocation.weights - trunk.weights

    settings["layout"] = layout
    if f.split:
        settings["first_home_layer"] = f.K
    notes = ["GGUF header estimate. Confirm peak memory and selected paths at backend startup."]
    if c.family == "glimmer":
        notes.append("A DFlash-2 drafter is not counted: leave about 2 GiB free on the first card for it.")
    if layout == "tensor" and c.family == "glimmer" and fit.glimmer_lm_split(model, c):
        notes.append("Each card holds half of every split matrix, of the output matrix (G9_GL_TS_LM) and of the KV cache.")
    elif layout == "tensor":
        notes.append("Each card holds half of every split matrix and the whole KV cache of its half of the heads. The first card also holds the output matrix.")
    if dense:
        notes.append("Host KV has no effect below %d tokens. The cache stays on the card." % c.qsa_from)
    if adapter_bytes and layout == "layer":
        notes.append("The adapter's full allocation is reserved on each card as a conservative bound.")
    if a.lora:
        notes.append("Stacked LoRA compatibility and allocation require backend validation. No launch can be saved from this preview.")
    if kv == "tq4":
        notes.append("TQ4 can change model output.")
    host_parts = {"lookup_gib": loaded.host_ram / plan224.GIB, "projector_gib": projector_size / plan224.GIB,
                  "kv_gib": 0}
    rows = []
    for n, card in enumerate(cards):
        i = card["index"]
        capacity = card["vram"]
        budget = planner.free(card)
        allocation = f.plans.get(i)
        draft = draft_by_card.get(i, 0)
        rows.append(plan224.card_row(n, capacity / plan224.GIB,
                                     (allocation.weights - draft) / plan224.GIB if allocation else 0,
                                     ctx * allocation.kib(slots) / (1 << 20) if allocation else 0,
                                     allocation.buffers(slots) / plan224.GIB if allocation else 0,
                                     draft / plan224.GIB, 0, adapter_bytes / plan224.GIB if allocation else 0))
        rows[-1].update(budget_gib=budget / plan224.GIB, reserved_gib=(capacity - budget) / plan224.GIB,
                        free_gib=budget / plan224.GIB - rows[-1]["used_gib"])
        if allocation and host:
            host_parts["kv_gib"] += allocation.host_per_token * ctx * slots / plan224.GIB
    if f.split:
        # The engine stores split recurrent checkpoints on the host.
        host_parts["checkpoint_gib"] = sum(
            fit.qwen_part(model, c, kv, max(1, 4 // slots), False, None,
                          lo, hi, is_home, slots).per_slot
            - fit.qwen_part(model, c, kv, 0, False, None, lo, hi, is_home, slots).per_slot
            for lo, hi, is_home in ((0, f.K, False), (f.K, c.n_layer, True))) * slots / plan224.GIB
    elif layout in ("row", "tensor") and c.family == "qwen":
        whole = lambda n: fit.qwen_part(model, c, kv, n, False, None, 0, c.n_layer, True, slots).per_slot
        host_parts["checkpoint_gib"] = (whole(max(1, 4 // slots)) - whole(0)) * slots / plan224.GIB
    result = plan224.evaluate(rows, settings, [by_index[i] for i in f.cards], notes, sum(host_parts.values()),
                              quality="gguf-estimate", tradeoff=tradeoff)
    result.update(host_breakdown=host_parts, largest_uncertain_allocation="temporary work buffers and backend allocations",
                  max_context=f.max_ctx, support="estimated")
    if result["fits"] and ctx > f.max_ctx:
        result["fits"] = False
        notes.append("Reduce context to %d tokens or choose a smaller quant." % f.max_ctx)
    if a.host_gib is not None and result["host_gib"] > a.host_gib:
        result["fits"] = False
        notes.append("Known host allocations exceed the supplied RAM budget. Reduce context or disable host KV.")
    if a.lora and result["fits"]:
        result.update(fits=None, confidence="partial")
    if result["fits"] is False and len(notes) == 1:
        notes.append("Use a smaller quant, fewer slots, or a shorter context.")
    return f, result


def gguf_adapter_bytes(adapter, model):
    """Check each standard A/B pair and size the retained low-rank weights."""
    tensors = adapter.by_name
    targets = {name.rsplit(".lora_", 1)[0] for name in tensors if name.endswith((".lora_a", ".lora_b"))}
    if not targets or len(targets) * 2 != len(tensors):
        raise KitError("The adapter must contain only complete LoRA tensor pairs.")
    weights = 0
    for target in sorted(targets):
        a, b = tensors.get(target + ".lora_a"), tensors.get(target + ".lora_b")
        base = model.by_name.get(target)
        if not a or not b or not base or a.ne[0] != base.ne[0] or b.ne[:2] != (a.ne[1], base.ne[1]) or any(
                tensor.ne[2:] != (1, 1) for tensor in (a, b, base)):
            raise KitError("The LoRA tensor pair does not match a model matrix: " + clean(target, 80))
        if any(tensor.type not in (0, 1, 30) for tensor in (a, b)):
            raise KitError("Only F32, F16 and BF16 LoRA tensors can be sized by this preview.")
        # The backend may keep factors or merge into Q8_0. Bound both paths.
        factors = 2 * a.ne[1] * (base.ne[0] + base.ne[1])
        realigned = max(0, fit.layout_bytes("Q8_0", base.ne[0], base.ne[1], 1) - fit.mat_bytes(base)) if base.ne[0] % 32 == 0 else 0
        weights += max(factors, realigned)
    return weights


def show_plan(result):
    settings = result["settings"]
    if settings:
        print("%s · %s · %d tokens per slot · %d slots · %s KV · MTP %s" %
              (settings["preset"], settings["layout"], settings["ctx"], settings["slots"], settings["kv"], settings["mtp"]))
        print("  " + result["tradeoff"])
    print("  fit: " + {True: "yes (estimate)", False: "no", None: "unknown"}[result["fits"]])
    for row in result["cards"]:
        if row["used_gib"] is not None:
            print("  card %d: %.2f of %.2f GiB used, %.2f GiB free, %.2f GiB reserved" %
                  (row["index"], row["used_gib"], row["budget_gib"], row["free_gib"], row["reserved_gib"]))
            print("    weights %.2f, KV %.2f, draft %.2f, work %.2f, projector %.2f, adapter %.2f GiB" %
                  tuple(row[k + "_gib"] for k in ("weights", "kv", "draft", "work", "projector", "adapter")))
    if result["host_gib"] is not None:
        print("  known host allocations: %.2f GiB" % result["host_gib"])
    if result.get("limiting_card") is not None:
        print("  limiting card: %d" % result["limiting_card"])
    for warning in result["warnings"]:
        print("  note: " + warning)


def preview_companions(a, rb, loaded, mdir, entry):
    from . import gguf, library

    path = loaded.path
    env = entry.get("env") or {}
    _, _, catalog = library.matching_catalog(rb, path)
    expected = library.companion_paths(path, entry, catalog, rb, mdir)
    mm = None if a.no_vision else os.path.abspath(a.mmproj) if a.mmproj else expected.get("projector")
    if mm and not os.path.isfile(mm):
        if a.mmproj or entry.get("mmproj"):
            raise KitError("The nominated vision projector is missing. Restore it or choose --no-vision.")
        mm = None
    if entry.get("mtp_head") and not a.no_mtp and a.mtp != 0:
        head_path = expected["MTP head"]
        try:
            loaded.head = library.companion(head_path, "MTP head", loaded)
        except (gguf.GGUFError, OSError):
            raise KitError("The registered MTP GGUF is missing or malformed. Restore it or use --no-mtp.") from None
    if env.get("G9_PLE"):
        try:
            table = library.companion(expected["lookup table"], "lookup table", loaded)
        except (gguf.GGUFError, OSError):
            raise KitError("The registered lookup GGUF is missing or malformed.") from None
        loaded.lookup = table.by_name[fit.PLE]
    if loaded.c.family == "qwen" and loaded.c.qwen4 and loaded.c.ple_layer >= 0 and not loaded.host_ram:
        raise KitError("The Qwen4 lookup table is missing. Restore the model shards or register a compatible lookup GGUF.")
    return mm, expected


def registered_preview(rb, mdir, entry, payload):
    """Read only paths from the existing registry. Never launch, write or apply settings."""
    return registered_fit(rb, mdir, entry, payload)[0]


def registered_fit(rb, mdir, entry, payload):
    """Keep the allocation and companion data private to the host for a confirmed save."""
    from types import SimpleNamespace
    from . import plan224

    if set(payload) - {"registered", "cards", "preset", "ctx", "slots", "kv", "mtp", "layout", "kv_host", "no_vision"}:
        raise ValueError
    settings, _ = plan224.settings_for(payload)
    no_vision = payload.get("no_vision", False)
    if type(no_vision) is not bool:
        raise ValueError
    settings.pop("adapter")
    opts = SimpleNamespace(**settings, adapter=None, lora=None, host_gib=None, no_mtp=False,
                           no_vision=no_vision, mmproj=None, one_card=False, split=False)
    loaded = planner.Loaded(rb.model_path(mdir, entry["file"]), lookup=(entry.get("env") or {}).get("G9_PLE")).need_chat()
    auto_head = loaded.head
    mm, expected = preview_companions(opts, rb, loaded, mdir, entry)
    cards = [dict(index=i, vram=int(gib * plan224.GIB)) for i, gib in enumerate(payload["cards"])]
    fit_result, result = selected(opts, loaded, cards, mm)
    if loaded.head_note or expected.get("projector") and not mm and not no_vision:
        result["warnings"].append("Check companion files in the model library.")
    if entry.get("args") or set(entry.get("env") or {}) - {"G9_PLE"}:
        result["warnings"].append("Additional launch overrides were excluded. Review the saved model with ruby compare.")
    return result, fit_result, loaded, auto_head, mm


def run_settings(a, rb):
    """The explicit configuration path. No launch happens here."""
    import json

    from . import gguf, library, plan224

    if a.no_vision and a.mmproj or a.layout and (a.split or a.one_card):
        raise KitError("Use just one layout flag and one vision selection.")
    if a.host_gib is not None and not plan224.number(a.host_gib, 0, 2048):
        raise KitError("--host-gib requires a finite capacity between 0 and 2048 GiB.")
    if a.json and (a.save or a.write):
        raise KitError("Use --json for preview. Use --save or --write in a separate command.")
    mdir = rb.models_dir(a.models_dir)
    entry = dict(rb.load_registry(rb.registry_path(mdir, a.registry))["models"].get(a.model, {}))
    if os.environ.get("G9_PLE") and not (entry.get("env") or {}).get("G9_PLE"):    # the engine reads it too
        entry["env"] = dict(entry.get("env") or {}, G9_PLE=os.path.abspath(os.environ["G9_PLE"]))
    env = entry.get("env") or {}
    try:
        path = find(a.model, a, rb)
        loaded = planner.Loaded(path, lookup=env.get("G9_PLE")).need_chat()
    except (KitError, gguf.GGUFError, OSError):
        if a.json:
            raise KitError("The selected GGUF is missing, incomplete or unsupported. Run ruby library for file details.") from None
        raise
    auto_head = loaded.head
    mm, expected = preview_companions(a, rb, loaded, mdir, entry)
    cards = rb.detect_cards(a.vram)
    if not cards:
        raise KitError("No gfx906 card found. Use --vram 16 or --vram 16,16 for a simulation.")
    if a.free_now and (a.vram or os.environ.get("RUBY_VRAM")):
        raise KitError("--free-now needs actual card observations; omit it with --vram.")
    notes = cards_now(cards, True) if a.free_now else []
    try:
        f, result = selected(a, loaded, cards, mm)
    except (gguf.GGUFError, OSError):
        if a.json:
            raise KitError("A selected companion GGUF is missing, unreadable or malformed.") from None
        raise
    if loaded.head_note:
        result["warnings"].append("Review the local MTP head selection in ruby library.")
    if a.save and f.split:
        result["warnings"].append("The router reserves the full estimate on each card and chooses the cut at startup.")
    result["warnings"].extend(notes)
    if expected.get("projector") and not mm and not a.no_vision:
        result["warnings"].append("The catalog projector is missing. This preview is for text-only use.")
    if entry.get("args") or set(env) - {"G9_PLE", "G9_KV", "G9_KV_HOST", "G9_SPLIT", "G9_VISION_GPU"}:
        result["warnings"].append("The saved entry contains additional launch settings. Inspect their sources with ruby compare.")
        if a.save == a.model:
            raise KitError("Save this plan under another model ID to preserve the existing custom settings.")
    if a.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        show_plan(result)
    if result["fits"] is not True:
        return 1
    if a.json:
        return 0
    s = result["settings"]
    if a.save and (s["layout"] in ("row", "tensor") or a.adapter or a.lora):
        raise KitError("Use --write for a standalone launcher. Router admission does not account for this layout or adapter.")
    if not rb.switch("RUBY_DOCKER_CMD"):
        raise KitError("Enable RUBY_DOCKER_CMD for 2.2.4 launch settings.")
    if a.save and not NAME.fullmatch(a.save):
        raise KitError("Use a valid registered ID with --save.")
    cli_env = {"G9_KV": s["kv"], "G9_KV_HOST": "1" if s["kv_host"] else "0"}
    if env.get("G9_PLE"):
        cli_env["G9_PLE"] = env["G9_PLE"]
    if s["layout"] == "row":
        cli_env["G9_RSPLIT"] = "0,1"
    elif s["layout"] == "tensor":
        cli_env["G9_TSPLIT"] = "0,1"
        if loaded.c.family == "glimmer" and fit.glimmer_lm_split(loaded.m, loaded.c):
            cli_env["G9_GL_TS_LM"] = "1"
    if a.adapter:
        cli_env["G9_ADAPTER"] = os.path.abspath(a.adapter)
    if mm:
        cli_env["G9_VISION_GPU"] = "0"  # the explicit plan budgets CPU vision
    name = a.save or a.name or known(path, rb)[0] or "ruby"

    def entry_in(directory, docker=False):
        e = entry_for(loaded, f, s["ctx"], rb, directory, mm)
        e.update(mtp=s["mtp"], env=dict(e.get("env", {}), **cli_env))
        if s["mtp"] == 1:
            e["source"] = "added"  # entry_mtp preserves an explicit depth of 1 for this source
        if s["layout"] == "layer":
            e["env"]["G9_SPLIT"] = f.split if a.save and not docker else f.split + ":" + str(f.K)
        if loaded.head and s["mtp"]:
            e["mtp_head"] = loaded.head.path
            if not docker:
                e["mtp_file"] = loaded.head.path
        if s["layout"] == "tensor" and loaded.c.family == "qwen":
            e["args"] = ["--mtp-file", "none"]
        if docker:
            for key in ("G9_PLE", "G9_ADAPTER"):
                if key in e["env"]:
                    e["env"][key] = "/models/" + os.path.basename(e["env"][key])
        return e

    standalone = entry_in(os.path.dirname(path), docker=True)
    native = entry_in(mdir)
    command_env = native["env"].copy()
    visible = rb.devices_env(cards, f.cards, "hip")
    if visible:
        command_env["HIP_VISIBLE_DEVICES"] = visible
    args, _ = rb.server_args(native, mdir, host="127.0.0.1")
    print("Native launch preview")
    print("  " + " ".join([key + "=" + shlex.quote(str(value)) for key, value in command_env.items()]) +
          " " + shlex.join(["g9-server", *args, "--alias", name]))
    # A standalone Docker launcher mounts the directory containing the primary GGUF.
    companions = [mm, expected.get("lookup table"), cli_env.get("G9_ADAPTER"),
                  loaded.head.path if loaded.head and s["mtp"] else None]
    outside = any(p and os.path.dirname(os.path.realpath(p)) != os.path.realpath(os.path.dirname(path)) for p in companions)
    if loaded.head and s["mtp"]:
        outside |= auto_head is None or os.path.realpath(auto_head.path) != os.path.realpath(loaded.head.path)
    if outside and a.write:
        raise KitError("Put the companion files beside the model before writing a Docker launcher.")
    if outside:
        print("Docker needs the companion files beside the model and a uniquely discoverable MTP head.")
    else:
        command = rb.docker_command(standalone, name, os.path.dirname(path), rb.devices_env(cards, f.cards))
        print("Docker launch preview")
        print("  " + command.replace("\n", "\n  "))
        if a.write:
            if os.path.exists(a.write) and not confirm("Replace the launcher and keep a backup?", a.yes):
                return 1
            write_file(a.write, "#!/bin/sh\nexec " + command + "\n", 0o755)
    if a.save:
        rpath = rb.registry_path(mdir, a.registry)
        registry = rb.load_registry(rpath)
        if a.save in registry["models"] and not confirm("Replace the saved entry and keep a backup?", a.yes):
            return 1
        saved = saved_launch(native, loaded, auto_head)
        save_entry(rb, rpath, registry, a.save, saved)
        print("Recorded " + a.save)
        print_cold_load_limit(saved)
    return 0
