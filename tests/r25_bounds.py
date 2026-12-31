"""CPU regression for the gfx906 R25 packed row and final output tile."""
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = root / "src/models/qwen4-35b-a3b"
code = (src / "qwen4_r25.hip").read_text()
host = (src / "qwen4_host.inc").read_text()

def require(ok, what):
    if not ok:
        raise ValueError(what)

def routed_offsets(text):
    # Interpret the two packed weight address registers, for all 64 lanes.
    offsets = []
    for lane in range(64):
        regs = {36: 16*lane}
        for line in text.splitlines():
            if "v_lshlrev_b32_e32 v37, 2, %[lane]" in line:
                regs[37] = 4*lane
            add = re.search(r"v_add_u32_e32 v37, (\d+), v(36|37)", line)
            if add:
                regs[37] = regs[int(add[2])] + int(add[1])
            if "global_load_" in line and "%[p]" in line:
                m = re.search(r"global_load_dword(x4)? \S+, v(36|37), %\[p\](?: offset:(\d+))?",line)
                require(m, line)
                start = regs[int(m[2])] + int(m[3] or 0)
                offsets.extend(range(start, start+(16 if m[1] else 4)))
    return sorted(offsets)

asm = code.split("float r25_shared_down",1)[0]
require("v_lshlrev_b32_e32 v36, 4, %[lane]" in asm, "packed stride")
expected = list(range(64*2*210))
require(routed_offsets(asm)==expected, "missing, overlapping or out-of-range Q6_K byte")
require(routed_offsets(asm.replace("26624, v37","26628, v37"))!=expected, "tail mutation escaped")
require("nt >= 2 && nt <= 6 && td == GGML_TYPE_Q6_K" in host, "width fallback")
for token in ("dim3(nt, 32), 576", "slab[9][192]", "out[t*2048 + r*64 + lane]",
              "s_cmp_lt_u32 s56, 34816", "s_add_u32 s56, s56, 4352"):
    require(token in code, token)
for n in range(1,7):
    outputs = [t*2048+r*64+l for t in range(n) for r in range(32) for l in range(64)]
    require(outputs==list(range(n*2048)), "output tail")
print("PASS R25 routed 26880 bytes, corrupt tail rejected, widths 1-6")
