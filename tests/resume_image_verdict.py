"""Validate the complete sequential Layer I transcript before importing any PASS."""
import sys
import re
from pathlib import Path

EXPECTED = ("ref.read ref.codes control.reuse control.same images after.reuse after.same "
            "cont.reuse cont.codes repeat.reuse repeat.same complete").split()


def valid(text):
    lines = text.splitlines()
    if not text.endswith("\n") or len(lines) != len(EXPECTED):
        return False
    for line, name in zip(lines, EXPECTED):
        prefix = "PASS I.resimg." + name + " "
        if not line.startswith(prefix) or not line[len(prefix):].strip() or not line.isprintable():
            return False
        detail = line[len(prefix):]
        if name.endswith((".read", ".reuse")):
            if not re.fullmatch(r"reused/prompt tokens(?: [0-9]+/[1-9][0-9]*){4}", detail):
                return False
        elif name.endswith(".same") and detail != "all 4 replies equal":
            return False
        elif name.endswith(".codes"):
            codes = "1, 2, 3, 4" if name == "ref.codes" else "1, 4, 5"
            if detail != "every reply holds code words " + codes:
                return False
        elif name == "images" and not re.fullmatch(r"4 image requests of [1-9][0-9]* tokens answered", detail):
            return False
    return lines[-1] == "PASS I.resimg.complete all rounds verified"


if __name__ == "__main__":
    sys.exit(0 if valid(Path(sys.argv[1]).read_text()) else 1)
