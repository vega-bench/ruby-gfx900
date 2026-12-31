"""Edit a launch on disk. A running router keeps its immutable startup configuration."""

import hmac
import json
import os

import ruby
from . import configure, gguf
from .console_install import locations, InstallError
from .common import KitError


def error(status, code, message):
    return status, {"error": {"code": code, "message": message}}


def summary(entry):
    return {
        "ctx": entry.get("ctx") or "auto",
        "slots": entry.get("slots", 1),
        "kv": entry.get("kv") or "f16",
        "mtp": ruby.entry_mtp(entry),
        "layout": "layer" if entry.get("split") else "single",
    }


def prepare(router, original, plan):
    # Simulated capacities, unsupported layouts, omitted projectors and arbitrary
    # launch overrides remain preview-only. Never turn them into a saved launch.
    cards = plan.get("cards")
    if (
        not isinstance(cards, list)
        or not 1 <= len(cards) <= min(2, len(router.cards))
        or any(
            type(gib) not in (float, int) or not 0 < gib <= 512 or abs(gib - card["vram"] / 2**30) > 0.00501
            for gib, card in zip(cards, router.cards)
        )
    ):
        raise ValueError
    if set(plan) - {"registered", "cards", "layout", "ctx", "slots", "preset", "kv", "mtp"}:
        raise ValueError
    if (
        original.get("args")
        or (original.get("mtp_file") and original["mtp_file"] != original.get("mtp_head"))
        or set(original.get("env") or {}) - {"G9_PLE", "G9_SPLIT"}
    ):
        raise ValueError
    if not ruby.switch("RUBY_DOCKER_CMD"):
        raise ValueError
    actual = dict(plan, cards=[c["vram"] / 2**30 for c in router.cards[: len(cards)]])
    result, fit, model, auto_head, mm = configure.registered_fit(ruby, router.mdir, original, actual)
    s = result["settings"]
    if result["fits"] is not True or s["layout"] not in ("single", "layer"):
        raise ValueError
    # Keep the model identity, companion list, aliases and other registry metadata.
    # The browser cannot add command-line arguments or environment settings.
    calculated = configure.entry_for(model, fit, s["ctx"], ruby, router.mdir, mm)
    updated = dict(original)
    for field in ("ctx", "slots", "kv", "split", "vram", "host_ram_gb"):
        updated[field] = calculated[field]
    updated["mtp"] = s["mtp"]
    if s["mtp"] == 1:
        updated["source"] = "profile"
    if mm and not original.get("mmproj"):
        raise ValueError  # preview included a projector that is absent from the launch
    if (
        model.head
        and s["mtp"]
        and not original.get("mtp_file")
        and (not auto_head or os.path.realpath(auto_head.path) != os.path.realpath(model.head.path))
    ):
        raise ValueError
    env = dict(original.get("env") or {})
    env.pop("G9_SPLIT", None)
    if fit.split:
        env["G9_SPLIT"] = fit.split
    env.update(G9_KV=s["kv"], G9_KV_HOST="0")
    if mm:
        env["G9_VISION_GPU"] = "0"
    updated["env"] = env
    updated = configure.saved_launch(updated, model, auto_head)
    paths = [f.path for f in model.m.files]
    if mm:
        paths.append(mm)
    if s["mtp"] and model.head:
        paths.append(model.head.path)
    if env.get("G9_PLE"):
        paths.append(ruby.model_path(router.mdir, env["G9_PLE"]))
    identity = []
    for path in paths:
        stat = os.stat(path)
        identity.append((stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size))
    return updated, identity


def handle(server, body):
    action, plan = body.get("action"), body.get("plan")
    if (
        action not in ("preview", "save")
        or not isinstance(plan, dict)
        or set(body) != ({"action", "plan", "revision"} if action == "save" else {"action", "plan"})
    ):
        return error(400, "invalid_profile", "Check the settings and preview them again.")
    name = plan.get("registered")
    router = server.router
    if not isinstance(name, str) or name not in router.backends or router.typ(name) != "chat":
        return error(400, "invalid_model", "Choose a registered chat model.")
    if not server.management_lock.acquire(blocking=False):
        return error(409, "busy", "A library change is in progress. Try again shortly.")
    try:
        _, path = locations(server)
        if path.is_symlink() or not path.is_file():
            return error(409, "unavailable", "Check the registry on the host before saving.")
        raw = path.read_bytes()
        registry = json.loads(raw)
        original = registry["models"][name]
        active = router.backends[name].entry
        for key in ("file", "model", "type", "mmproj", "mtp_head"):
            if active.get(key) != original.get(key):
                return error(
                    409, "stale", "The registered model changed. Restart the router before editing it."
                )
        proposed, identity = prepare(router, original, plan)
        # Bind the confirmation to the inputs, model files and complete registry.
        material = json.dumps([plan, proposed, identity], sort_keys=True, allow_nan=False).encode()
        revision = hmac.digest(server.profile_key, raw + b"\x00" + material, "sha256").hex()
        if action == "preview":
            return 200, dict(
                active=summary(active),
                saved=summary(original),
                proposed=summary(proposed),
                revision=revision,
                custom=bool(proposed.get("env")),
                restart=summary(active) != summary(proposed),
            )
        if (
            not isinstance(body["revision"], str)
            or body["revision"] != revision
            or path.is_symlink()
            or path.read_bytes() != raw
        ):
            return error(
                409, "stale", "The registry or model changed. Check fit to review the new differences."
            )
        if original != proposed:
            configure.save_entry(ruby, str(path), registry, name, proposed)
        return 200, dict(saved=summary(proposed), restart=summary(active) != summary(proposed))
    except InstallError as e:
        return e.status, e.payload
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        KitError,
        gguf.GGUFError,
    ):
        return error(
            422,
            "unsupported_profile",
            "Check the model, card sizes and file permissions. Use ruby configure on the host for custom launches.",
        )
    finally:
        server.management_lock.release()
