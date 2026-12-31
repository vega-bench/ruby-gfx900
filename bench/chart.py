#!/usr/bin/env python3
"""Draw Ruby's benchmark history from bench/results.csv. No dependencies.

Writes bench/charts/<metric>-light.svg and -dark.svg (small multiples: one panel per model, Ruby vs the
llama.cpp number from the same session, context 0 only) and bench/history.md (per-model tables and full history).
Usage: python3 bench/chart.py [results.csv]
"""
import csv
import os
import sys
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results.csv")
OUT = os.path.join(HERE, "charts")

METRICS = OrderedDict([("decode_mtp", "Decode with MTP depth 1, prose prompt"), ("decode", "Decode"),
                       ("decode_batch", "Decode, 4 parallel requests, total"), ("pp512", "Prefill, 512-token prompt"),
                       ("pp8192", "Prefill, 8192-token prompt, sustained (2nd run)")])
# Rows a metric's chart and table use when several kinds exist: notes must contain this tag. A model with no
# tagged rows for that metric falls back to all of its rows.
# decode_mtp: depth 1, the depth the fork's draft-mtp comparison (n-max 1) runs at
PREFER = {"decode_batch": "4 slots", "server_parallel": "4 requests", "decode_mtp": "MTP depth 1 prose", "mtp_verify_ms": "MTP depth 1 prose", "pp8192": "run 2"}
# Kept in results.csv and the run history, left out of the latest tables (multi-slot isn't a v1.0 feature)
HIDE = {"decode_batch", "server_parallel"}
MODEL_ORDER = ["UD-IQ3_XXS", "GSQ-IQ2_S", "GSQ-IQ3_XXS", "Huihui-Q4_K_M", "Inkling-GSQ-IQ3_S", "Inkling-UD-Q4_K_XL",
               "Caveling-2-Mini-Q4_K_M"]
MODEL_NAMES = {"UD-IQ3_XXS": "Qwen3.8-27B UD-IQ3_XXS", "GSQ-IQ2_S": "Qwen3.8-27B GSQ IQ2_S",
               "GSQ-IQ3_XXS": "Qwen3.8-27B GSQ IQ3_XXS", "Huihui-Q4_K_M": "Qwen3.8-27B Huihui Q4_K_M",
               "Inkling-GSQ-IQ3_S": "Inkling 2 Mini GSQ-RCO IQ3_S", "Inkling-UD-Q4_K_XL": "Inkling 2 Mini UD-Q4_K_XL",
               "Caveling-2-Mini-Q4_K_M": "Caveling 2 Mini Q4_K_M"}
# other spellings of the same file in results.csv
MODEL_ALIASES = {"Qwen3.8-27B-UD-IQ3_XXS": "UD-IQ3_XXS", "Huihui-Qwen3.8-27B-Q4_K_M": "Huihui-Q4_K_M"}
# the llama.cpp a model's fork_value was measured with: the gfx906 fork for Qwen, upstream for the Inkling family
FORK = "llama.cpp-gfx906"
BASELINE = {"Inkling-GSQ-IQ3_S": "llama.cpp (upstream)", "Inkling-UD-Q4_K_XL": "llama.cpp (upstream)",
            "Caveling-2-Mini-Q4_K_M": "llama.cpp (upstream)"}
# Ruby red vs blue: validated (lightness, chroma, CVD, contrast all pass on each surface). Fork is also dashed.
THEMES = {
    "light": dict(bg="#FCFCFB", ink="#0B0B0B", ink2="#52514E", muted="#898781", grid="#E1E0D9", axis="#C3C2B7",
                  ruby="#D4143F", fork="#2A78D6"),
    "dark": dict(bg="#14161A", ink="#F0EFEC", ink2="#C3C2B7", muted="#898781", grid="#2C2C2A", axis="#383835",
                 ruby="#F0446F", fork="#3987E5"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
PW, PH, COLS = 440, 230, 2            # panel size, panels per row
PAD_L, PAD_R, PAD_T, PAD_B = 48, 64, 34, 30


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def read_rows():
    with open(SRC, newline="", encoding="utf-8") as f:
        return [dict(r, model=MODEL_ALIASES.get(r["model"], r["model"])) for r in csv.DictReader(f)]


def load():
    # metric -> model -> date -> (ruby, fork, commit, kld, power)
    data = defaultdict(lambda: defaultdict(OrderedDict))
    rows = sorted(read_rows(), key=lambda r: r.get("date", ""))
    rows = [r for r in rows if num(r.get("value")) is not None and (num(r.get("ctx")) or 0) == 0]
    tagged = {(r["metric"], r["model"]) for r in rows
              if r["metric"] in PREFER and PREFER[r["metric"]] in (r.get("notes") or "")}
    def kept(r):
        tag = PREFER.get(r["metric"])
        return not (tag and (r["metric"], r["model"]) in tagged and tag not in (r.get("notes") or ""))
    # rejected A/B candidates and opt-in (non-default) configs stay in the all-runs table, never in the latest numbers
    # or charts
    rows = [r for r in rows if kept(r) and "(rejected)" not in (r.get("notes") or "") and "(opt-in)" not in (r.get("notes") or "")]
    # a row without a fork number borrows one from the same session only: same day, model, metric and commit
    # (a ratio of two different builds or sessions is not a comparison)
    same_session_fork = {}
    for r in rows:
        if num(r.get("fork_value")) is not None:
            same_session_fork[(r["metric"], r["model"], r["date"], r.get("commit", ""))] = num(r["fork_value"])
    for r in rows:
        key = (r["metric"], r["model"], r["date"], r.get("commit", ""))
        if num(r.get("fork_value")) is None and key in same_session_fork:
            r = dict(r, fork_value=same_session_fork[key])
        entry = (num(r["value"]), num(r.get("fork_value")), r.get("commit", ""), num(r.get("kld_mean")),
                 num(r.get("power_w")))
        day = data[r["metric"]][r["model"]]
        # within a day, a row with a baseline beats a later one without (the day's comparison stays visible)
        if r["date"] not in day or entry[1] is not None or day[r["date"]][1] is None:
            day[r["date"]] = entry
    return data


def load_all():
    return [r for r in read_rows() if num(r.get("value")) is not None]


def nice_max(v):
    for step in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if v / step <= 6:
            return step * (int(v / step) + 1), step
    return v * 1.1, v / 5


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def order(keys):
    return [m for m in MODEL_ORDER if m in keys] + sorted(m for m in keys if m not in MODEL_ORDER)


def chart(metric, models, t):
    dates = sorted({d for m in models.values() for d in m})
    top = max(max(v[0], v[1] or 0) for m in models.values() for v in m.values())
    ymax, ystep = nice_max(top)
    names = order(models)
    cols = min(COLS, len(names))
    rows = (len(names) + cols - 1) // cols
    W, HEAD = max(cols * PW, 640), 72
    H = HEAD + rows * PH + 8
    title = esc(METRICS.get(metric, metric))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<title>Ruby: {title}, tok/s</title>',
         '<desc>Ruby versus llama.cpp on the same card (llama.cpp-gfx906 for Qwen, upstream llama.cpp '
         'for Inkling), one panel per model, context 0. Per-model tables: bench/README.md</desc>',
         f'<rect width="100%" height="100%" rx="8" fill="{t["bg"]}"/>',
         f'<text x="20" y="30" font-size="17" font-weight="600" fill="{t["ink"]}">{title}'
         f'<tspan dx="10" font-weight="400" font-size="14" fill="{t["ink2"]}">tok/s on one MI50 32 GB, higher is better</tspan></text>']
    lx = 20
    for lab, col, dash in (("Ruby", t["ruby"], ""), ("llama.cpp", t["fork"], ' stroke-dasharray="6 4"')):
        o.append(f'<line x1="{lx}" y1="52" x2="{lx + 24}" y2="52" stroke="{col}" stroke-width="2"{dash}/>'
                 f'<circle cx="{lx + 12}" cy="52" r="4" fill="{col}" stroke="{t["bg"]}" stroke-width="2"/>'
                 f'<text x="{lx + 32}" y="56" font-size="12" fill="{t["ink2"]}">{lab}</text>')
        lx += 32 + int(6.6 * len(lab)) + 28
    o.append(f'<text x="{W - 20}" y="56" font-size="11" text-anchor="end" fill="{t["muted"]}">updated {dates[-1]}</text>')

    for i, name in enumerate(names):
        ox, oy = (i % cols) * PW, HEAD + (i // cols) * PH
        x0, x1, y0, y1 = ox + PAD_L, ox + PW - PAD_R, oy + PH - PAD_B, oy + PAD_T

        def X(d):
            return (x0 + x1) / 2 if len(dates) == 1 else x0 + (x1 - x0) * dates.index(d) / (len(dates) - 1)

        def Y(v):
            return y0 - (y0 - y1) * v / ymax

        o.append(f'<text x="{x0}" y="{oy + 20}" font-size="13" font-weight="600" fill="{t["ink"]}">'
                 f'{esc(MODEL_NAMES.get(name, name))}</text>')
        k = 0.0
        while k <= ymax + 1e-9:
            yy = Y(k)
            o.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{t["axis"] if k == 0 else t["grid"]}" stroke-width="1"/>'
                     f'<text x="{x0 - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{t["muted"]}">{k:g}</text>')
            k += ystep
        for d in ((dates[0], dates[-1]) if len(dates) > 1 else dates):
            o.append(f'<text x="{X(d):.1f}" y="{y0 + 18}" font-size="11" text-anchor="middle" fill="{t["muted"]}">{d[5:]}</text>')
        pts = models[name]
        for key, col, dash, ink in ((1, t["fork"], ' stroke-dasharray="6 4"', t["ink2"]), (0, t["ruby"], "", t["ink"])):
            ser = [(X(d), Y(v[key]), v[key]) for d, v in pts.items() if v[key] is not None]
            if not ser:
                continue
            if len(ser) > 1:
                o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"{dash} points="'
                         + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in ser) + '"/>')
            for x, y, v in ser:
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="{t["bg"]}" stroke-width="2"/>')
            x, y, v = ser[-1]
            o.append(f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" font-size="12" font-weight="{600 if key == 0 else 400}" '
                     f'fill="{ink}">{v:g}</text>')
    o.append("</svg>")
    return "\n".join(o)


# The headline chart: the newest same-session Ruby vs llama.cpp pair for each (model, metric, context) below
HEADLINE = [("Decode", [("Qwen4-35B-A3B-UD-Q4_K_XL", "server_edit", 0, "Editing, MTP"),
                        ("Qwen4-35B-A3B-UD-Q4_K_XL", "server_chat", 0, "Chat, MTP"),
                        ("UD-IQ3_XXS", "decode", 0, "Decode"), ("UD-IQ3_XXS", "decode_mtp", 0, "Decode with MTP"),
                        ("Inkling-UD-Q4_K_XL", "decode", 0, "Decode")]),
            ("Prefill", [("Qwen4-35B-A3B-UD-Q4_K_XL", "prefill", 512, "512-token prompt"),
                         ("UD-IQ3_XXS", "pp512", 0, "512-token prompt"), ("UD-IQ3_XXS", "pp8192", 0, "8K-token prompt"),
                         ("Inkling-UD-Q4_K_XL", "prefill", 1556, "1.5K-token prompt")])]
HEAD_NAMES = {"Qwen4-35B-A3B-UD-Q4_K_XL": "Qwen4-35B-A3B", "UD-IQ3_XXS": "Qwen3.8-27B", "Inkling-UD-Q4_K_XL": "Inkling 2 Mini"}

# Shown under the headline bars until each model has its same-session numbers (then it moves into HEADLINE)
COMING_SOON = ["Qwen3.8-Flash-Next · two MI50s", "Qwen3.5-9B", "Bonsai 8B · 1-bit", "Ternary Bonsai 9B and 27B"]


def headline_pairs(rows):
    out = []
    for panel, items in HEADLINE:
        got = []
        for model, metric, cx, label in items:
            tag = PREFER.get(metric)
            cand = [r for r in rows if r["model"] == model and r["metric"] == metric and int(num(r.get("ctx")) or 0) == cx
                    and num(r.get("fork_value")) is not None and (not tag or tag in (r.get("notes") or ""))
                    and "(rejected)" not in (r.get("notes") or "") and "(opt-in)" not in (r.get("notes") or "")]
            if cand:
                r = sorted(cand, key=lambda r: r["date"])[-1]
                got.append((model, label, num(r["value"]), num(r["fork_value"]), r["date"]))
        if got:
            out.append((panel, got))
    return out


def headline(pairs, t):
    W, PWH, HEAD, GH = 960, 480, 84, 70
    H = HEAD + max(len(g) for _, g in pairs) * GH + 34 + (44 if COMING_SOON else 0)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         '<title>Ruby vs llama.cpp, tok/s</title>',
         '<desc>Ruby versus llama.cpp on the same card and GGUF file (llama.cpp-gfx906 for Qwen, '
         'upstream llama.cpp for Inkling). Numbers and notes: bench/README.md</desc>',
         f'<rect width="100%" height="100%" rx="8" fill="{t["bg"]}"/>',
         f'<text x="24" y="32" font-size="18" font-weight="600" fill="{t["ink"]}">Ruby vs llama.cpp'
         f'<tspan dx="10" font-weight="400" font-size="14" fill="{t["ink2"]}">tok/s on one MI50 32 GB, same GGUF file, '
         'same card; higher is better</tspan></text>']
    lx = 24
    for lab, col in (("Ruby", t["ruby"]), ("llama.cpp", t["fork"])):
        o.append(f'<rect x="{lx}" y="48" width="14" height="10" rx="2" fill="{col}"/>'
                 f'<text x="{lx + 20}" y="57" font-size="12" fill="{t["ink2"]}">{lab}</text>')
        lx += 20 + int(6.6 * len(lab)) + 24
    last = max(d for _, g in pairs for *_, d in g)
    o.append(f'<text x="{W - 24}" y="57" font-size="11" text-anchor="end" fill="{t["muted"]}">measured {last}</text>')
    for i, (panel, got) in enumerate(pairs):
        ox = i * PWH
        x0, x1 = ox + 24, ox + PWH - 150   # right of the bars: value label, then the speed-up
        top = max(max(v, f) for _, _, v, f, _ in got)
        o.append(f'<text x="{x0}" y="{HEAD - 4}" font-size="14" font-weight="600" fill="{t["ink"]}">{panel}</text>')
        for j, (model, label, v, f, _) in enumerate(got):
            y = HEAD + 18 + j * GH
            o.append(f'<text x="{x0}" y="{y}" font-size="13" fill="{t["ink"]}"><tspan font-weight="600">'
                     f'{esc(HEAD_NAMES.get(model, model))}</tspan><tspan fill="{t["ink2"]}"> · {esc(label)}</tspan></text>'
                     f'<text x="{ox + PWH - 24}" y="{y + 32}" font-size="20" font-weight="700" text-anchor="end" '
                     f'fill="{t["ruby"]}">{v / f:.2f}×</text>')
            for k, (val, col, ink, wt) in enumerate(((v, t["ruby"], t["ink"], 600), (f, t["fork"], t["ink2"], 400))):
                by = y + 8 + k * 20
                w = max(2, (x1 - x0) * val / top)
                o.append(f'<rect x="{x0}" y="{by}" width="{w:.1f}" height="16" rx="3" fill="{col}"/>'
                         f'<text x="{x0 + w + 6:.1f}" y="{by + 12.5}" font-size="12" font-weight="{wt}" fill="{ink}">'
                         f'{val:.1f}</text>')
    if COMING_SOON:
        y = H - 30
        o.append(f'<line x1="24" y1="{y - 22}" x2="{W - 24}" y2="{y - 22}" stroke="{t["grid"]}"/>'
                 f'<text x="24" y="{y + 4}" font-size="12" font-weight="600" letter-spacing="1.2" fill="{t["muted"]}">COMING SOON</text>')
        x = 132
        for name in COMING_SOON:
            w = 20 + 6.9 * len(name)
            o.append(f'<rect x="{x:.0f}" y="{y - 13}" width="{w:.0f}" height="24" rx="12" fill="none" stroke="{t["ruby"]}" '
                     f'stroke-dasharray="4 3"/><text x="{x + w / 2:.0f}" y="{y + 4}" font-size="12" font-weight="600" '
                     f'text-anchor="middle" fill="{t["ruby"]}">{esc(name)}</text>')
            x += w + 10
    o.append("</svg>")
    return "\n".join(o)


SHORT = {"image_kld": "Image input KLD vs llama.cpp (lower is better)", "image_decode": "Decode after an image prompt",
         "image_wall_first": "Image request, first time, s (lower is better)", "image_wall_wide": "Image request, 1280x960 image, s (lower is better)",
         "image_wall_repeat": "Image request, same image again, s (lower is better)",
         "decode_mtp": "Decode with MTP depth 1 (prose)", "mtp_verify_ms": "MTP depth 1 verify a cycle, ms (lower is better)", "decode": "Decode", "decode_batch": "Decode, 4 parallel requests (total)", "server_parallel": "Server, 4 requests at once (total)", "pp512": "Prefill, 512 tokens",
         "pp8192": "Prefill, 8K tokens (sustained)", "pp8": "Prefill, 8 tokens", "pp24": "Prefill, 24 tokens",
         "prefill": "Prefill", "kld": "KLD vs llama.cpp (lower is better)", "server_decode": "Server decode",
         "server_prompt": "Server prompt processing"}


PLAIN = {"decode_q8kv": "Decode, q8_0 KV", "decode_mtp": "Decode with MTP", "decode_mtp_q8kv": "Decode with MTP, q8_0 KV", "decode": "Decode", "decode_batch": "Decode, parallel requests (total)", "server_parallel": "Server, requests at once (total)", "pp512": "Prefill, 512 tokens",
         "pp8192": "Prefill, 8K tokens", "pp8": "Prefill, 8 tokens", "pp24": "Prefill, 24 tokens", "prefill": "Prefill",
         "kld": "KLD", "server_decode": "Server decode", "server_prompt": "Server prompt processing",
         "mtp_verify_ms": "MTP verify a cycle, ms"}


def ctx_label(c):
    c = int(num(c) or 0)
    if c == 0:
        return "empty"
    if c % 32768 == 0:
        return f"{c // 1024}K"
    return str(c) if c < 10000 else f"{round(c / 1000)}K"   # exact below 10K: 1556 and 1585 stay apart


def power_fmt(p):
    return "cap not recorded" if p is None else f"{p:g} W"


def kld_fmt(k):
    return "" if k is None else f"{k:.5f}".rstrip("0")


# metrics where lower is better (times): the ratio column is then fork / Ruby, so above 1 still means Ruby is faster
LOWER = {"mtp_verify_ms", "image_wall_first", "image_wall_wide", "image_wall_repeat", "kld", "image_kld"}


def speed_row(label, v, fv, d, c, k, lower=False, p=None):
    x = (fv / v if lower else v / fv) if fv and v else None
    up = "" if x is None else (f"**{x:.2f}×**" if x >= 1 else f"{x:.2f}×")
    when = f"{d} · `{c}`" if c else d
    return (f"| {label} | **{v:g}** | {'' if fv is None else f'{fv:g}'} | {up} | {kld_fmt(k)} | "
            f"{when} · {power_fmt(p)} |")


def picture(metric, alt):
    return ['<picture>', f'  <source media="(prefers-color-scheme: dark)" srcset="charts/{metric}-dark.svg">',
            f'  <img alt="{alt}" src="charts/{metric}-light.svg" width="100%">', '</picture>', '']


def page(data, rows):
    metrics = [m for m in METRICS if m in data and m not in HIDE] + sorted(m for m in data if m not in METRICS and m not in HIDE)
    models = order({m for d in data.values() for m in d} | {r["model"] for r in rows})
    def head(model):
        return (f"| | Ruby | {BASELINE.get(model, FORK)} | Speed-up | KLD | Measured |\n"
                "|---|--:|--:|--:|--:|---|")
    o = ["# Benchmarks", "",
         "Ruby on one **Instinct MI50 32 GB**, in tokens a second (higher is better). Where a result has a llama.cpp",
         "number, both were measured on the same card and GGUF file, in the same session unless the run's note says otherwise: llama.cpp-gfx906 (llama.cpp with the",
         "[mi50-playground](https://github.com/G0ldd1/mi50-playground) gfx906 kernels) for Qwen, upstream llama.cpp for",
         "the Inkling family. KLD is the mean KL divergence of Ruby's output against a llama.cpp reference (lower is",
         "closer; 0 is identical). The Measured column gives the date, the commit and the GPU power cap.", "",
         "> Generated by [`chart.py`](chart.py) from [`results.csv`](results.csv). Edit the CSV, not this page.", ""]
    if headline_pairs(rows):
        o += picture("headline", "Ruby vs llama.cpp: decode and prefill speed, same card and file")
    o += ["## Latest, per model", ""]
    for model in models:
        mrows = [r for r in rows if r["model"] == model]
        o += [f"### {MODEL_NAMES.get(model, model)}", "", head(model)]
        for m in metrics:
            if model in data[m]:
                days = data[m][model]
                d, (v, fv, c, k, p) = next(reversed(days.items()))
                o.append(speed_row(SHORT.get(m, m), v, fv, d, c, k, m in LOWER, p))
                if fv is None:   # the newest number has no baseline: also show the newest same-session comparison
                    paired = [(dd, e) for dd, e in days.items() if e[1] is not None]
                    if paired:
                        dd, (v2, fv2, c2, k2, p2) = paired[-1]
                        o.append(speed_row(f"{SHORT.get(m, m)}, last comparison", v2, fv2, dd, c2, k2, m in LOWER, p2))
        longc = OrderedDict()
        for r in sorted(mrows, key=lambda r: r["date"]):
            if (num(r.get("ctx")) or 0) > 0 and "(opt-in)" not in (r.get("notes") or ""):   # tables: the default config
                longc[(r["metric"], int(num(r["ctx"])))] = r
        if longc:
            o += ["", "At long context (KLD only where it was measured at that context):", "", head(model)]
            for (m, cx), r in sorted(longc.items(), key=lambda kv: (list(METRICS).index(kv[0][0]) if kv[0][0] in METRICS else 99, kv[0][1])):
                k = num(r.get("kld_mean")) if "kld" in m else None   # a speed row's KLD is the build's, at context 0
                o.append(speed_row(f"{PLAIN.get(m, m)} at {ctx_label(cx)}", num(r["value"]), num(r.get("fork_value")),
                                   r["date"], r.get("commit", ""), k, m in LOWER, num(r.get("power_w"))))
        o += ["", f"<details><summary>All {len(mrows)} runs</summary>", "",
              "| Date | Commit | Metric | Context | Ruby | llama.cpp | KLD | Notes |", "|---|---|---|---|--:|--:|--:|---|"]
        for i, r in sorted(enumerate(mrows), key=lambda ir: (ir[1]["date"], ir[0]), reverse=True):
            fv = num(r.get("fork_value"))
            o.append(f"| {r['date']} | `{r.get('commit', '')}` | {PLAIN.get(r['metric'], r['metric'])} | "
                     f"{ctx_label(r.get('ctx'))} | {num(r['value']):g} | {'' if fv is None else f'{fv:g}'} | "
                     f"{kld_fmt(num(r.get('kld_mean')))} | {(r.get('notes') or '').replace('|', '/')} |")
        o += ["", "</details>", ""]
    o += ["## Method", "",
          "- Idle GPU, 120 s cool-down, one warm-up run, then two measured runs (see [CONTRIBUTING.md](../CONTRIBUTING.md)).",
          "- Long prefill on the MI50 is power-bound, so 8K prefill is reported from the second, warmed-up run.",
          "- MTP numbers use a 128-token prose prompt. Acceptance depends on the text, so other prompts can be slower "
          "(Qwen UD-IQ3_XXS: 55.1 on a code prompt, 50.3 on a 256-token prompt).", ""]
    return "\n".join(o)


def main():
    data = load()
    os.makedirs(OUT, exist_ok=True)
    for metric in [m for m in METRICS if m in data] + sorted(m for m in data if m not in METRICS):
        for theme, t in THEMES.items():
            with open(os.path.join(OUT, f"{metric}-{theme}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(chart(metric, data[metric], t))
        print(f"{metric}: {len(data[metric])} models")
    pairs = headline_pairs(load_all())
    if pairs:
        for theme, t in THEMES.items():
            with open(os.path.join(OUT, f"headline-{theme}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(headline(pairs, t))
        print("headline:", ", ".join(f"{p}: {len(g)}" for p, g in pairs))
    with open(os.path.join(HERE, "history.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page(data, load_all()))


if __name__ == "__main__":
    main()
