"""Read-only, explicit host checks for an authenticated local administrator."""

import os
import shutil

import ruby
from . import doctor, gguf
from .common import KitError, card_live


def handle(server, body):
    if body:
        return 400, {"error": {"code": "invalid_check", "message": "Run diagnostics without any parameters."}}
    if not server.inspection.acquire(blocking=False):
        return 409, {"error": {"code": "busy", "message": "Wait for the file inspection to finish."}}
    try:
        return 200, inspect(server)
    finally:
        server.inspection.release()


def inspect(server):
    router = server.router
    simulated = server.source == "simulation"
    status = server.monitor.snapshot()
    rows = []

    def add(area, level, summary):
        rows.append({"area": area, "level": level, "summary": summary})

    if simulated:
        add("Device access", "note", "Simulation uses sample readings. No devices were checked.")
    elif os.name == "posix":
        allowed = os.access("/dev/kfd", os.R_OK | os.W_OK)
        add(
            "Device access",
            "ok" if allowed else "warning",
            "Compute device accessible."
            if allowed
            else "Check the compute device mapping and render group permissions.",
        )
    else:
        add("Device access", "unknown", "Device information requires the Linux host.")
    for card, observed in zip(router.cards, status["cards"]):
        title = "GPU %d" % observed["index"]
        sensor = observed.get("sensor") or {}
        live = {}
        if not simulated:
            try:
                live = card_live(card)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        edge = live.get("edge_c") if live.get("edge_c") is not None else sensor.get("edge_c")
        junction = live.get("junction_c")
        used = live.get("used") if live.get("used") is not None else sensor.get("vram_used")
        cap = live.get("cap_w") or sensor.get("power_cap_w")

        def value(n, unit):
            return "unavailable" if n is None else ("%.1f " % n) + unit

        temp = max(edge or 0, (junction or 0) - 10)
        level = "warning" if temp >= 90 else "unknown" if edge is None or used is None else "ok"
        if simulated:
            level = "sample"
        add(
            title,
            level,
            "Edge %s · Junction %s · VRAM used %s of %s · Power limit %s"
            % (
                value(edge, "°C"),
                value(junction, "°C"),
                value(used / 2**30 if used is not None else None, "GiB"),
                value(card["vram"] / 2**30, "GiB"),
                value(cap, "W"),
            ),
        )
        if temp >= 90:
            add(title, "warning", "High temperature can limit speed. Check cooling on the host.")
        if live.get("bar") and len(router.cards) > 1 and live["bar"] < card["vram"] * 0.9:
            add(
                title,
                "warning",
                "The PCIe memory window is smaller than VRAM. Review Resizable BAR on the host.",
            )
        normal = live.get("cap_default_w")
        if normal and cap and cap < 0.7 * normal:
            add(title, "note", "The power limit is below the usual range for this card.")
    try:
        free = shutil.disk_usage(router.mdir).free
        add(
            "Storage",
            "sample" if simulated else "warning" if free < 5e9 else "ok",
            "Temporary model folder."
            if simulated
            else "%.1f GiB available in the models folder." % (free / 2**30),
        )
    except OSError:
        add("Storage", "unknown", "The model folder is unavailable.")
    with router.cond:
        models = [(name, dict(b.entry), b.recovery_failures) for name, b in router.backends.items()]
    for name, entry, failures in models[:64]:
        if failures:
            add(
                name,
                "warning",
                "Recent startup failures: %d. Inspect launch settings before retrying." % failures,
            )
        report = doctor.Report()
        try:
            doctor.entry(report, ruby, router.mdir, router.cards, name, entry)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
            KitError,
            gguf.GGUFError,
        ):
            add(name, "unknown", "Could not inspect the registered files. Check the model on the host.")
            continue
        # The CLI's raw findings include file names and local paths. Only return
        # the status and a fixed remedy, never log text or suggested commands.
        levels = {row["level"] for row in report.rows}
        if "FAIL" in levels:
            add(
                name, "failed", "Check the model and companion files, layout and memory fit with ruby doctor."
            )
        elif "WARN" in levels:
            add(name, "warning", "Check optional companions and available host RAM with ruby doctor.")
        elif "note" in levels:
            add(name, "note", "Review the estimated allocation and launch settings on the host.")
        elif "ok" in levels:
            add(name, "ok", "The registered files passed the offline checks.")
        else:
            add(name, "unknown", "No model checks were available.")
    if len(models) > 64:
        add("Models", "note", "Only the first 64 models were inspected. Use ruby doctor for the full list.")
    return {"checks": rows, "simulated": simulated}
