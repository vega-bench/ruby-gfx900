#!/usr/bin/env python3
"""Ruby 2.2.2 README cards: v222-{hero,key}-{light,dark}.svg. Every number comes from HERO and KEY below. Sources: bench/2.2.2.md.  python3 assets/v222-cards.py [OUTDIR]"""
import runpy, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
HERO = (("Editing", 349.02, 312.63), ("Code", 233.10, 202.32), ("Chat", 171.97, 151.22), ("All six tasks", 256.52, 223.92))     # 2.2.2, 2.2.1, tok/s
KEY = (("Qwen4 chat after a picture", "0 → 10,073", "", "tokens reused of 10,074"),
       ("Six slots, two 32 GB cards", "41.0 → 30.9", "GB", "estimate per card; now loads"),
       ("Slot free after a disconnect", "0.81", "s", "before: still busy at 20 s"),
       ("Clef-2 schema", "64 → 128", "fields", "options: 128 → 256"))


def helpers():      # the drawing code of the earlier cards; that script draws its own cards when it runs, so those go to a temporary folder
    argv = sys.argv
    with tempfile.TemporaryDirectory() as t:
        sys.argv = ["v2-cards.py", t]
        try:
            return runpy.run_path(str(HERE / "v2-cards.py"))
        finally:
            sys.argv = argv


H = helpers()
esc = H["esc"]


def card(t, tag, title, headline, corner, tiles, foot):
    h, tw, gap, x0 = 250, 214, 12, 28
    o = H["head"](t, h, title, tag)
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">{esc(headline)}</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">{esc(corner)}</text>']
    for i, (label, value, unit, note) in enumerate(tiles):
        x = x0 + i * (tw + gap)
        size = 34 if len(value) < 8 else 27
        o += [f'<rect x="{x}" y="92" width="{tw}" height="118" rx="6" fill="{t["tile"]}"/>',
              f'<text x="{x + 16}" y="120" font-size="13" font-weight="600" fill="{t["ink2"]}">{esc(label)}</text>',
              f'<text x="{x + 16}" y="164" fill="{t["ink"]}"><tspan font-size="{size}" font-weight="700">{esc(value)}</tspan>'
              f'<tspan font-size="15" font-weight="600" fill="{t["ink2"]}" dx="6">{esc(unit)}</tspan></text>',
              f'<text x="{x + 16}" y="192" font-size="12" fill="{t["muted"]}">{esc(note)}</text>']
    return "\n".join(o + [f'<text x="28" y="233" font-size="12" fill="{t["muted"]}">{esc(foot)}</text>', "</svg>"]) + "\n"


def hero(t):
    h, tw, gap, x0 = 250, 214, 12, 28
    top = f"{HERO[0][1]:.0f}"
    o = H["head"](t, h, "Ruby 2.2.2: Qwen4-35B-A3B on one MI50 at 150 W, " + ", ".join(f"{n} {a:.0f} tok/s (2.2.1: {b:.0f})" for n, a, b in HERO), "RUBY 2.2.2")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Qwen4-35B-A3B at up to {top} tok/s on one MI50</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">UD-Q4_K_XL · MI50 32 GB · 150 W · against Ruby 2.2.1</text>']
    for i, (label, new, old) in enumerate(HERO):
        x = x0 + i * (tw + gap)
        o += [f'<rect x="{x}" y="92" width="{tw}" height="118" rx="6" fill="{t["tile"]}"/>',
              f'<text x="{x + 18}" y="120" font-size="13" font-weight="600" fill="{t["ink2"]}">{esc(label)}</text>',
              f'<text x="{x + 18}" y="164" fill="{t["ink"]}"><tspan font-size="40" font-weight="700">{new:.0f}</tspan>'
              f'<tspan font-size="15" font-weight="600" fill="{t["ink2"]}" dx="6">tok/s</tspan></text>',
              f'<text x="{x + 18}" y="192" font-size="12" fill="{t["muted"]}">Ruby 2.2.1: {old:.0f} tok/s</text>',
              f'<text x="{x + 198}" y="120" font-size="14" font-weight="700" text-anchor="end" fill="{t["good"]}">+{100 * (new / old - 1):.0f} %</text>']
    return "\n".join(o + [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">Default settings, MTP depth 4 with the separate 1207 head, one chat. Same replies as 2.2.1.</text>', "</svg>"]) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in H["THEMES"].items():
        (OUT / f"v222-hero-{name}.svg").write_text(hero(t), encoding="utf-8", newline="\n")
        (OUT / f"v222-key-{name}.svg").write_text(card(
            t, "RUBY 2.2.2   /   KEY TAKEAWAYS", "Ruby 2.2.2 key takeaways", "Chats that resume, slots that fit", "Before → 2.2.2", KEY,
            "Each tile is its own test on MI50 32 GB cards. Disconnect: the forced forward_n prompt path, against 2.2.0. Settings: bench/2.2.2.md"), encoding="utf-8", newline="\n")


main()
