"""Secret-free configuration comparison with source and override tracking."""

import json
import os
import re

from . import plan224, tuning
from .common import KitError, confirm
from .configure import print_cold_load_limit, save_entry, saved_environment

OPTIONS = {"--ctx": "ctx", "--slots": "slots", "--kv": "kv", "--mtp": "mtp"}
LAYOUT_ENV = {"G9_SPLIT": "layer", "G9_RSPLIT": "row", "G9_TSPLIT": "tensor"}
RENAMED = {"--context": "--ctx", "--context-size": "--ctx", "--parallel": "--slots",
           "--cache-type-k": "--kv", "--draft-depth": "--mtp"}
DEFAULT = {"ctx": 32768, "slots": 1, "kv": "f16", "mtp": "auto", "layout": "single", "kv_host": False}
RUN_ENV = {"G9_KV", "G9_KV_HOST", *LAYOUT_ENV, *tuning.ENV}


def safe_value(key, value):
    if key == "kv":
        return value if value in plan224.KV else None
    if key == "mtp" and value == "auto":
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,8}", value):
        value = int(value)
    limits = {"ctx": (4096, 1 << 22), "slots": (1, 8), "mtp": (0, 7)}
    return value if plan224.integer(value, *limits[key]) else None


def snapshot(entry=None, process_env=None, client_window=None, source="registry"):
    """Calculate the effective values that can be known without opening a model."""
    entry = entry or {}
    values = {k: {"value": v, "source": "default"} for k, v in DEFAULT.items()}
    warnings = []
    for key in OPTIONS.values():
        if entry.get(key) is None:
            continue
        value = safe_value(key, entry[key])
        if value is None:
            warnings.append("Invalid saved value for " + key + ".")
        else:
            values[key] = {"value": value, "source": source}
    if entry.get("split") is True:
        values["layout"] = {"value": "layer", "source": source}
    env = entry.get("env") or {}
    if not isinstance(env, dict):
        warnings.append("The saved environment must be an object.")
        env = {}
    effective = {key: (env[key], source + " environment") if key in env else
                 (process_env[key], "process environment") for key in RUN_ENV
                 if key in env or process_env and key in process_env}
    layouts = []
    for flag, layout in LAYOUT_ENV.items():
        if flag in effective and effective[flag][0] not in (None, "", "0", 0, False):
            layouts.append(layout)
            values["layout"] = {"value": layout, "source": effective[flag][1]}
            if flag in ("G9_SPLIT", "G9_RSPLIT", "G9_TSPLIT") and not re.fullmatch(
                    r"[0-9]{1,3},[0-9]{1,3}(?::[0-9]{1,4})?", str(effective[flag][0])):
                warnings.append("Invalid card selector in " + flag + ".")
    if entry.get("split") is True and "layer" not in layouts:
        layouts.append("layer")
    if len(layouts) > 1:
        warnings.append("Conflicting split selections. Keep only one layout.")
        values["layout"] = {"value": None, "source": "conflicting settings"}
    if "G9_KV_HOST" in effective:
        value, env_source = effective["G9_KV_HOST"]
        if str(value) in ("1", "0"):
            values["kv_host"] = {"value": str(value) == "1", "source": env_source}
        else:
            warnings.append("Invalid value for G9_KV_HOST.")
    if "G9_KV" in effective:
        value, env_source = effective["G9_KV"]
        value = safe_value("kv", value)
        if value is None:
            warnings.append("Invalid value for G9_KV.")
        elif values["kv"]["value"] == "f16":
            values["kv"] = {"value": value, "source": env_source}
        elif value != values["kv"]["value"]:
            warnings.append("The registered KV flag takes precedence over G9_KV.")
    if process_env and process_env.get("RUBY_MTP_AUTO") is not None and values["mtp"]["value"] == 1:
        word = process_env["RUBY_MTP_AUTO"].strip().lower()
        if entry.get("source") != "added" and word not in ("off", "0", "false", "no"):
            values["mtp"] = {"value": "auto", "source": "process environment"}
    if values["mtp"]["value"] == 1 and entry.get("source") != "added" and (
            not process_env or "RUBY_MTP_AUTO" not in process_env):
        values["mtp"] = {"value": "auto", "source": "Ruby MTP default"}
    for key in sorted(tuning.ENV):
        if key in effective:
            raw, env_source = effective[key]
            value = tuning.number(raw, *tuning.ENV[key][:3])
            if value is None:
                warnings.append("Invalid value for " + key + ".")
            else:
                values[key] = {"value": value, "source": env_source}
    args = entry.get("args", [])
    if not isinstance(args, list):
        warnings.append("Saved launch arguments must be an array.")
        args = []
    for idx, arg in enumerate(args):
        if not isinstance(arg, str):
            continue
        if arg in RENAMED:
            warnings.append("Rename " + arg + " to " + RENAMED[arg] + " before applying.")
        if arg not in OPTIONS:
            continue
        key = OPTIONS[arg]
        value = safe_value(key, args[idx + 1] if idx + 1 < len(args) else None)
        if value is None:
            warnings.append("Invalid launch argument for " + key + ".")
        else:
            if values[key]["value"] != value:
                warnings.append("Launch arguments override the value for " + key + ".")
            values[key] = {"value": value, "source": "launch arguments"}
    if process_env:
        for key in sorted(RUN_ENV.intersection(process_env)):
            if key not in env:
                warnings.append(key + " is inherited from the process environment.")
    if client_window is not None and values["ctx"]["value"] < client_window:
        warnings.append("The client window exceeds the planned per-slot server context.")
    if values["kv_host"]["value"] and values["layout"]["value"] not in ("single", None):
        warnings.append("Host KV requires a supported Qwen4 single-card launch.")
    return {"values": values, "warnings": list(dict.fromkeys(warnings))}


def compare(left, right):
    fields = left["values"].keys() | right["values"].keys()
    return {"changes": [{"key": key, "before": left["values"].get(key), "after": right["values"].get(key)}
                        for key in sorted(fields) if left["values"].get(key) != right["values"].get(key)],
            "before_warnings": left["warnings"], "after_warnings": right["warnings"]}


def run(a, rb):
    mdir = rb.models_dir(a.models_dir)
    registry_path = rb.registry_path(mdir, a.registry)
    registry = rb.load_registry(registry_path)
    models = registry["models"]
    if a.before != "defaults" and a.before not in models:
        raise KitError("The first configuration must be defaults or a registered model.")
    if a.profile and a.after or not a.profile and a.after not in models:
        raise KitError("Choose either a second registered model or --profile FILE.")
    if a.client_window is not None and not plan224.integer(a.client_window, 1, 1 << 22):
        raise KitError("The client window must be a positive token count.")
    profile = None
    if a.profile:
        try:
            profile = tuning.load(a.profile)
        except (OSError, KitError, ValueError) as error:
            raise KitError("The profile could not be read or contains invalid settings.") from error
        proposed = dict(profile["settings"], env=profile["env"], source="added")
    else:
        proposed = models[a.after]
    inherited = os.environ
    current = models.get(a.before, {}) if a.before != "defaults" else {}
    left = snapshot(current, inherited if a.before != "defaults" else None, a.client_window)
    right = snapshot(proposed, inherited, a.client_window, "profile" if profile else "registry")
    result = compare(left, right)
    result.update(before=left["values"], after=right["values"])
    if a.json:
        print(json.dumps(result, indent=2))
    else:
        for change in result["changes"]:
            def display(record):
                return "(unset)" if record is None else "%s (%s)" % (record["value"], record["source"])

            print("%s  %s → %s" % (change["key"], display(change["before"]), display(change["after"])))
        for text in result["before_warnings"] + result["after_warnings"]:
            print("  note: " + text)
        if not result["changes"]:
            print("The comparable settings match.")
    if not a.apply:
        return 0
    if a.json or not profile or a.before not in models or a.before == "defaults":
        raise KitError("To apply a profile, compare it against a registered model and use the text preview.")
    if right["warnings"] or current.get("args") or set(current.get("env") or {}) - tuning.ENV.keys() - {"G9_SPLIT", "G9_KV", "G9_KV_HOST"}:
        raise KitError("Resolve inherited settings or custom launch arguments before applying.")
    if not a.vram and not os.environ.get("RUBY_VRAM"):
        raise KitError("Supply --vram with the deployment budgets to validate the fit before applying.")
    loaded, fitted = tuning.place(profile, a, rb)
    if os.path.realpath(loaded.path) != os.path.realpath(rb.model_path(mdir, current["file"])):
        raise KitError("This profile describes a different model file.")
    settings = profile["settings"]
    if settings["mtp"] and not fitted.mtp:
        raise KitError("The profile enables MTP without a compatible head at the requested context.")
    if not confirm("Apply these settings to the registered model and keep a backup?", a.yes):
        return 1
    from . import planner

    updated = dict(current, **settings)
    if settings["mtp"] == 1:
        updated["source"] = "added"  # preserve an explicit depth under entry_mtp
    updated["env"] = dict(profile["env"], G9_KV=settings["kv"], G9_KV_HOST="0")
    if fitted.split:
        updated["env"]["G9_SPLIT"] = fitted.split
    env = saved_environment(updated, loaded)
    if env:
        updated["env"] = env
    else:
        del updated["env"]
    updated["vram"] = planner.registry_vram(fitted, settings["ctx"], rb.need_gb)
    save_entry(rb, registry_path, registry, a.before, updated)
    print("Profile applied. The previous registry was saved as a backup.")
    print_cold_load_limit(updated)
    return 0


def add(sub, common):
    p = sub.add_parser("compare", help="compare saved profiles, defaults and effective launch settings")
    p.add_argument("before", help="defaults or a registered model")
    p.add_argument("after", nargs="?", help="a registered model")
    p.add_argument("--profile", help="compare an exported Ruby profile")
    p.add_argument("--client-window", type=int, help="planned client context in tokens")
    p.add_argument("--json", action="store_true")
    p.add_argument("--apply", action="store_true", help="apply a validated profile after showing the diff")
    p.add_argument("--yes", action="store_true")
    common(p)
