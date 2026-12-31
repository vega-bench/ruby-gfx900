"""Offline regression for 99db765. Pass the saved r27-stream directory."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def fingerprint(log):
    # JSON arrays decode as lists, whereas findall with two groups yields tuples.
    return [list(pair) for pair in re.findall(
        r"^decode logits: ([1-9]\d*) rows, hash ([0-9a-f]{16})$", log, re.M)]


def parse_arm(path):
    log = (path / "run.log").read_text()
    checks = re.findall(
        r"^check-n: 0 of ([1-9]\d*) columns differ from decode\(\) \(max \|diff\| 0\) -> PASS$",
        log, re.M)
    stages, wide = Counter(), Counter()
    launches = []
    with (path / "run_kernel_trace.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["Kernel_Name"]
            require("k_q4_r6_hc" not in name and "k_q4_r17_hc" not in name, name)
            if "k_q4_r27_hc" in name:
                match = re.search(r"k_q4_r27_hc<\s*([123]),\s*(false|true)\s*>", name)
                require(match, name)
                width, stage = match.groups()
                groups = 52 if stage == "true" else 32
                require(int(row["Grid_Size_X"]) == groups * int(row["Workgroup_Size_X"]) > 0, row)
                launches.append((row["Queue_Id"], int(row["Dispatch_Id"]), width, stage))
                stages[f"{width}/{stage}"] += 1
            if "k_hc_norm_b" in name:
                width, remainder = divmod(int(row["Grid_Size_Y"]), int(row["Workgroup_Size_Y"]))
                require(not remainder, row)
                if width >= 3:
                    wide[str(width)] += 1
    check_order(sorted(launches))
    return dict(fingerprint=fingerprint(log), check=checks, stages=dict(stages), wide=dict(wide))


def check_order(launches):
    require(len(launches) % 2 == 0, "unpaired launch")
    for a, b in zip(launches[::2], launches[1::2]):
        require(a[0] == b[0] and a[1] < b[1] and a[2] == b[2]
                and (a[3], b[3]) == ("true", "false"), (a, b))


def expected(digest, enabled, limit):
    wide = {"4": 162, "5": 81, "6": 162, "7": 162, "8": 162}
    wide["3"] = 81 if limit == 2 else 1
    stages = {f"{w}/{s}": count for w, count in enumerate((3520, 80, 80), 1)
              for s in ("true", "false") if enabled and w <= limit}
    return dict(fingerprint=[["44", digest]], check=["60"], stages=stages, wide=wide)


def verify(root, row, digest, independent, cutover):
    for prefix, suffix, limit in [("independent", independent, 3), ("cutover2", cutover, 2)]:
        path = root / f"{prefix}-99db765-row-{row}-{suffix}"
        saved = json.loads((path / "evidence.json").read_text())
        require(set(saved) == {"0", "1"}, path)
        for arm, name in enumerate(("off", "on")):
            raw = parse_arm(path / name)
            require(raw == expected(digest, arm, limit), (path, name, raw))
            # The original independent exporter only recorded fallback at width >= 4.
            exported = dict(raw, wide={w: n for w, n in raw["wide"].items() if int(w) > limit})
            require(exported == saved[str(arm)], (path, name, "summary mismatch"))
        print("PASS", path.name, digest, "both arms exact, dispatch verified")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    verify(root, 22, "ae09e5fe6ae009ac", "20261222-231622-339253", "20261223-030659-762700")
    verify(root, 28, "1da3ac346be91c8e", "20261222-231622-754556", "20261223-030659-341995")
