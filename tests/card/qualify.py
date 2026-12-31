#!/usr/bin/env python3
"""qualify.py FEATURE --quant Q --tree DIR [--part LIST] [--dry-run]: one optional kernel switch, off against on, in one build.

FEATURE: r27 (PR 66), r25 (PR 69), penalty (PR 64), q6exact (PR 76), fast (G9_FAST), combined
(all five together: every one's kernels must run, or its soak cannot be shared), all on q4 and q5 (the XL files). quant: the switches of
src/core/fast.h, set by hand, on a file G9_FAST does not know yet (q4m, q3xl, iq4, iq3, iq2), with --with r27,r25,penalty on top. The code
is the one q4 and q5 already proved, so it only asks what the other weight formats change (LIGHT). One card, through gpuq, no speed verdict.
Parts (default: all but kld and soak):
  logits   check-n (every batch width against plain decoding, bit for bit) and one hash over all logits: the arms must agree
  replies  fixed prompts with MTP 4, temperature 0: the same text in every arm; penalised prompts for the penalty switch
  slots    two chats at once: the same text as alone, both seen decoding together
  tools    tests/tools.py --quick (single calls and agent loops): an arm may not fail more often than the first one
  kld      both arms against the frozen reference; runs by itself when the logits differ: on must not be worse than off
  soak     do/soak.py with the switch on, --minutes M; without the kernel counter
Each arm is one warm server. Which kernels ran is counted (observe.so): the switch's own kernels must run with it on, never with it
off. A kernel the workload never reached is a failure, not a pass. Memory is read all along and compared between the arms.
Exit 0 PASS, 1 FAIL, 3 INCOMPLETE. Files: SUMMARY.txt and result.json in ~/LLMs/ruby-card-tests/out/."""
import argparse, os, re, shlex, subprocess, sys, threading, time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import card

KLD = {"q4": ("qwen4-ud-q4kxl", 4), "q5": ("qwen4-ud-q5kxl-q5kxl16", 16),       # reference, chunks
       **{k: ("qwen4-ud-%s-%s16" % (n, n), 16) for k, n in (("q4m", "q4km"), ("q3xl", "q3kxl"), ("iq4", "iq4xs"), ("iq3", "iq3xxs"), ("iq2", "iq2m"))}}
LIGHT = {"q4m": "logits,replies", "q3xl": "logits,replies", "iq4": "logits,replies", "iq2": "logits,replies",
         "iq3": "logits,replies,slots,tools"}       # the file furthest from the XL ones (no packed experts) stands for the others
COMMON = {"G9_TUNE": "", "G9_SPEC_ADAPT": 0, "G9_LOOKUP": 0, "G9_NGRAM": 0, "G9_WARMUP": 1}
PARTS = ("logits", "replies", "slots", "tools", "kld", "soak")
VRAM_ROOM = 64      # MB an arm may use more than the first one before it is reported as a failure (16 GB cards)

# env: the arm's switches. must / must_not: kernels (see card.check_kernels). equal: launched equally often. widths: {kernel: grid x values}
# mtp: True / False: penalised chats must / must not draft
# log: text the program must print; without it the text must not appear when G9_FAST=0 is set
Arm = namedtuple("Arm", "name env must must_not equal widths mtp log", defaults=((), (), (), {}, None, None))
Feature = namedtuple("Feature", "pr binary_has pins arms limit", defaults=(False,))   # limit: the fixed KLD limit holds too
FAST = "g9: faster Qwen4 kernels on"                     # the log line of src/core/fast.h, in the program
Q6 = r"/k_mv_q8_ids2<\(ggml_type\)14\b/"


def fast_env():
    """the switches G9_FAST sets, from its own source"""
    got = re.findall(r'\{"(G9_\w+)", "(\w+)"\}', (card.HERE.parent.parent / "src/core/fast.h").read_text(encoding="utf-8"))
    if len(got) < 10:
        sys.exit("src/core/fast.h: its list of switches was not found")
    return dict(got)


def features(quant, extra=()):
    r11 = r"/k_q4_r11_down<\(ggml_type\)14\b/"
    r27 = [r"/k_q4_r27_hc<%d, %s>/" % (n, s) for n in (1, 2, 3) for s in ("true", "false")]
    q6 = ("k_q6x_router", "k_q6x_gu", "k_q6x_down")
    plain = ("k_q4_router_r5", "k_q4_r6_hc")
    fast = ("k_q4_r11_gu", "k_q4_r11_down", "/k_q4_r(8|19)_prep/", "/k_q4_r(8|20)_combine/")     # R20 up to 2,048 tokens, R8 past them
    f = {
        "r27": Feature(66, "k_q4_r27_hc", dict(G9_FAST=0, G9_R6_HC=0, G9_R17_HC=0, G9_HC_FUSE=1, G9_HC_DM=3, G9_HC_F=1, G9_HC_FN=3, G9_HC_B=1, G9_VERIFY_B=1), [
            Arm("off", dict(G9_R27_HC=0), ("/k_q4_hcf<|k_hcfn</", "k_hc_norm_b"), ("k_q4_r27_hc", "k_q4_r6_hc")),
            Arm("on", dict(G9_R27_HC=1), (*r27, "k_hc_norm_b"), ("k_q4_r6_hc",), tuple(zip(r27[::2], r27[1::2])))]),
        "r25": Feature(69, "k_q4_r25_down", dict(G9_FAST=0, G9_R11_PACK=1, G9_R19_IC=1, G9_MOE_FUSE=1, G9_MOE_MMQ=1, G9_R19_CAP=0, G9_R19_HEAD=0, G9_R6_HC=0,
                                                 G9_R17_HC=0, G9_Q6_FUSE=0), [
            Arm("off", dict(G9_R25_ASM=0), ("k_q4_r11_gu", r11), ("k_q4_r25_down",)),
            Arm("on", dict(G9_R25_ASM=1), ("k_q4_r11_gu", "k_q4_r25_down"), (), (), {"k_q4_r25_down": (1, 2, 3, 4, 5, 6)})]),
        "q6exact": Feature(76, "k_q6x_router", dict(G9_FAST=0, G9_R11_PACK=1, G9_ROUTE1=1, G9_MOE_FUSE=1, G9_MOE_MMQ=1, G9_R5_ROUTER=0, G9_R6_HC=0, G9_Q6_FUSE=0,
                                                    G9_Q6_GU_EXACT=0, G9_R12_Q6_GU=0), [
            Arm("off", dict(G9_Q6_EXACT=0), (Q6,) if quant == "q5" else (), ("k_q6x_",)),
            Arm("on", dict(G9_Q6_EXACT=1), q6, (Q6,), ((q6[0], q6[1]), (q6[0], q6[2])), {q6[0]: tuple(range(1, 9))}) if quant == "q5" else
            Arm("on", dict(G9_Q6_EXACT=1), (), ("k_q6x_",))]),                      # Q4 has no all-Q6 layer: the switch must do nothing
        # nothing set is the default since 2.2.2. R11 takes the packed layers before R3 and R9 can; both XL files are packed throughout
        "fast": Feature(None, FAST, {}, [
            Arm("off", dict(G9_FAST=0), ("/k_q4_gu</", "/k_q4_down</"), ("k_q4_r11_", "k_q4_r9_", "k_q4_r8_", "k_q4_r19_", "k_q4_r20_", *plain)),
            Arm("on", {}, fast, plain, log=FAST),
            Arm("on-unpacked", dict(G9_R11_PACK=0), ("k_q4_r9_gu", "k_q4_down_tile"), ("k_q4_r11_", *plain), log=FAST)], True),
        "penalty": Feature(64, "G9_PEN_MTP", dict(G9_FAST=0, G9_R6_HC=0), [Arm("unset", {}, mtp=True)] + [
            Arm(m + d, dict(G9_PEN_MTP=m, G9_PEN_DRAFT=d), mtp=m == "1") for m in "01" for d in "01"])}
    packed = quant == "q4m"         # only Q4_K_M has layers R11 can pack (gate/up Q4_K or Q5_K, down Q5_K or Q6_K)
    down = "k_q4_r25_down" if "r25" in extra or fast_env().get("G9_R25_ASM") == "1" else "k_q4_r11_down"
    f["quant"] = Feature(None, FAST, dict(G9_FAST=0), [
        Arm("off", dict(G9_PEN_MTP=0), (), (*("k_q4_r%d_" % n for n in (8, 9, 11, 19, 20, 25, 27)), *plain)),
        Arm("on", {**fast_env(), **{k: v for x in extra for k, v in (dict(G9_PEN_MTP=1, G9_PEN_DRAFT=1) if x == "penalty" else f[x].arms[1].env).items()}},
            fast[2:] + (("k_q4_r11_gu", down) if packed else ()), plain if packed else (*plain, "k_q4_r11_", "k_q4_r25_down"))])
    # everything together, on top of the defaults. No pins: setting G9_MOE_FUSE or G9_MOE_MMQ would switch the defaults off
    stack = [f[k].arms[1] for k in ("r27", "r25", "q6exact")]
    env = {**{k: v for x in stack for k, v in x.env.items()}, "G9_PEN_MTP": 1, "G9_PEN_DRAFT": 1}
    must = tuple(dict.fromkeys(m for m in fast + tuple(m for x in stack for m in x.must) if m != "k_q4_r11_down"))     # R25 takes over that kernel
    f["combined"] = Feature("all", ("k_q4_r27_hc", "k_q4_r25_down", "k_q6x_router", FAST, "G9_PEN_MTP"), {}, [
        Arm("off", dict(G9_PEN_MTP=0), fast, ("k_q4_r27_hc", "k_q4_r25_down", "k_q6x_", *plain), log=FAST),
        Arm("on", env, must, tuple(dict.fromkeys(plain + tuple(m for x in stack for m in x.must_not))),
            tuple(e for x in stack for e in x.equal), {k: v for x in stack for k, v in x.widths.items()}, True, FAST)], True)
    return f


CODE = "Write a Python class that parses an INI file by hand, with sections, comments, quoted values and clear error messages. Code only."
REPLIES = [("code", CODE, 384, {}), ("prose", "Describe, in three paragraphs, how a harbour town wakes up on a winter morning.", 256, {}),
           ("json", "Give a JSON object with eight European capitals as keys; each value holds the country, the river and the population in millions. JSON only.", 320, {}),
           ("think", "A train leaves at 14:05 and arrives at 17:50, with two stops of 7 minutes. How long did it move?", 512, {"think": True})]
PEN = dict(repeat_last_n=64)
WORDS = "List the word apple twenty times, separated by spaces, then the word done."
PENALTY = [("neutral", WORDS, 64, dict(PEN, presence_penalty=0, frequency_penalty=0, repeat_penalty=1)),
           ("positive", WORDS, 96, dict(PEN, presence_penalty=0.5, frequency_penalty=1.5, repeat_penalty=1.1)),
           ("negative", WORDS, 64, dict(PEN, presence_penalty=-1.5, frequency_penalty=-2, repeat_penalty=0.8)),
           ("mixed", CODE, 256, dict(PEN, presence_penalty=0.6, frequency_penalty=-0.2, repeat_penalty=1.05)),
           ("window", CODE, 256, dict(repeat_last_n=8, presence_penalty=0.4, frequency_penalty=0.3, repeat_penalty=1.1)),    # tokens leave the window
           ("one-choice", CODE, 128, dict(PEN, temperature=0.65, top_k=1, seed=17, frequency_penalty=0.15, repeat_penalty=1.05))]
HASH = re.compile(r"decode logits: (\d+) rows, hash ([0-9a-f]{16})")


class Memory(threading.Thread):
    """the card's memory in MB, once a second"""
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.run_ = 0, True
        self.start()

    def run(self):
        while self.run_:
            self.peak = max(self.peak, card.vram_mb())
            time.sleep(1)

    def close(self):
        self.run_ = False
        self.join()
        return self.peak


def dispatch(arm, got):
    """what is wrong with the kernels that ran, over the whole arm"""
    def total(want):
        return sum(c for n, (c, _) in got.items() if (re.search(want.strip("/"), n) if want.startswith("/") else card.short(n).startswith(want)))
    bad = card.check_kernels(got, arm.must, arm.must_not)
    bad += ["%s ran %d times, %s %d times" % (a, total(a), b, total(b)) for a, b in arm.equal if total(a) != total(b)]
    for k, want in arm.widths.items():
        have = {g[0] for n, (_, gs) in got.items() if card.short(n).startswith(k) for g in gs}
        if set(want) - have:
            bad.append("%s never ran %s columns wide (ran: %s)" % (k, ", ".join(map(str, sorted(set(want) - have))), sorted(have)))
        if have - set(want):
            bad.append("%s ran at widths it is not meant for: %s" % (k, sorted(have - set(want))))
    return bad


def preset(f, arm, log):
    """the 2.2.2 defaults on or off, by what the program printed"""
    if arm.log and arm.log not in log:
        return ["%s: the program did not say %r" % (arm.name, arm.log)]
    return ["%s: the defaults were on with G9_FAST=0" % arm.name] if {**f.pins, **arm.env}.get("G9_FAST") == 0 and FAST in log else []


def merge(*all_):
    out = {}
    for got in all_:
        for n, (c, g) in got.items():
            c0, g0 = out.get(n, (0, []))
            out[n] = (c0 + c, sorted(set(g0) | set(g)))
    return out


def same_text(s, a, b):
    """'' when equal; else how many tokens they share"""
    if a == b:
        return ""
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return "differs after %d tokens" % len(s.post("/tokenize", {"content": a[:n], "add_special": False})["tokens"])


def two_slots(s, prompts):
    """replies of two chats at once, and whether both were seen decoding"""
    both = False
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(s.chat, p, n, **more) for _, p, n, more in prompts]
        while not all(j.done() for j in jobs):
            state = __import__("json").loads(s.get("/slots", 10))
            both |= sum(bool(x["is_processing"]) for x in state) >= 2
            time.sleep(0.02)
        return [j.result() for j in jobs], both


def serve(a, build, out, f, arm, first):
    """replies, slots and tools on one warm server"""
    env = {**COMMON, **f.pins, **arm.env}
    r, bad, notes = {"texts": {}, "kernels": {}}, [], []
    mem = Memory()
    args = ["--ctx", a.ctx, "--slots", "2", "--mtp", "4", "--mtp-file", a.head, "--alias", "card"]
    with card.Server(build, out, arm.name, card.MODEL[a.quant], args, env, observe=a.observe) as s:
        r["vram_loaded"] = card.vram_mb()
        prompts = {64: PENALTY, "all": REPLIES + PENALTY}.get(f.pr, REPLIES)
        if "replies" in a.part:
            cycles = 0
            for name, prompt, n, more in prompts:
                reply = s.chat(prompt, n, **more)
                r["texts"][name] = card.said(reply)
                acc = reply.get("timings", {}).get("draft_accepted_per_cycle")
                cycles += acc is not None and acc > 0
                if arm.mtp is not None and name != "neutral" and (acc is not None) != arm.mtp:
                    bad.append("%s %s: MTP %s with penalties" % (arm.name, name, "did not run" if arm.mtp else "ran"))
            if not cycles:
                bad.append("%s: no reply accepted a draft, MTP was not exercised" % arm.name)
        if "slots" in a.part:
            pair = prompts[:2]
            alone = [r["texts"].get(p[0]) or card.said(s.chat(p[1], p[2], **p[3])) for p in pair]
            got, both = two_slots(s, pair)
            for p, x, y in zip(pair, alone, got):
                if d := same_text(s, x, card.said(y)):
                    bad.append("%s %s: two chats at once, the text %s" % (arm.name, p[0], d))
            if not both:
                bad.append("%s: the two chats never decoded together" % arm.name)
        if "tools" in a.part:
            log = out / (arm.name + ".tools.txt")
            with open(log, "wb") as t:
                p = subprocess.run([sys.executable, "-B", str(build.tree / "tests/tools.py"), str(s.port), str(out / (arm.name + ".tools.json")), "--quick"],
                                   stdout=t, stderr=subprocess.STDOUT, timeout=1800)
            m = re.search(r"SUM: (\d+) requests, (\d+) FAILED .*?, (\d+) wrong values", log.read_text(errors="replace"))
            if p.returncode or not m:
                bad.append("%s: tools.py did not finish (exit %d)" % (arm.name, p.returncode))
            else:
                r["tools"] = [int(x) for x in m.groups()]
        for name, text in r["texts"].items():
            if first and name in first["texts"] and (d := same_text(s, first["texts"][name], text)):
                bad.append("%s %s: the text %s from %s" % (arm.name, name, d, a.arms[0].name))
        r["vram_end"] = card.vram_mb()
        r["kernels"] = s.kernels()
        log = s.text()
    r["vram_peak"] = mem.close()
    bad += preset(f, arm, log) + ["%s: %s" % (arm.name, x) for x in card.loaded_head(log, a.head)]
    if m := card.BAD_LOG.search(log):
        bad.append("%s: the server log says %r" % (arm.name, m[0]))
    if first:
        if "tools" in r and "tools" in first and (r["tools"][0] != first["tools"][0] or r["tools"][1] > first["tools"][1] or r["tools"][2] > first["tools"][2]):
            bad.append("%s: tools %s, %s had %s (requests, failed, wrong values)" % (arm.name, r["tools"], a.arms[0].name, first["tools"]))
        if r["vram_peak"] > first["vram_peak"] + VRAM_ROOM:
            bad.append("%s: %d MB more card memory than %s" % (arm.name, r["vram_peak"] - first["vram_peak"], a.arms[0].name))
    notes.append("%s: memory %d MB loaded, %d at the end, %d peak%s" % (arm.name, r["vram_loaded"], r["vram_end"], r["vram_peak"],
                                                                      "; tools %d requests, %d failed, %d wrong values" % tuple(r["tools"]) if "tools" in r else ""))
    return r, bad, notes


def kld(a, build, out, f, arm):
    ref, chunks = KLD[a.quant]
    path = (card.LLMS / "gfx906-engine/kld" / (ref + ".kldbase"))
    path = path.resolve() if a.fake else path.resolve(strict=True)
    got = {}
    for mode, extra in (("decode", []), ("prefill", ["--prefill"])):
        rc, text, log, _ = build.run("g9-kld", [card.MODEL[a.quant], path, "--chunks", chunks, *extra], {**COMMON, **f.pins, **arm.env}, out,
                                     "%s.kld-%s" % (arm.name, mode), 900, mounts=[path] if card.LLMS not in path.parents else [])
        m = [re.search(x, text + log) for x in (r"Mean KLD:\s+([0-9.eE+-]+)", r"Same top p:\s+([0-9.]+)", r"RESULT positions\s+(\d+)")]
        if rc not in (0, 2) or not all(m) or int(m[2][1]) != chunks * 255:
            raise RuntimeError("%s %s: g9-kld gave no complete result (exit %d)" % (arm.name, mode, rc))
        got[mode] = (float(m[0][1]), float(m[1][1]))
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feature", choices=sorted(features("q4")))
    ap.add_argument("--quant", choices=tuple(KLD), required=True)
    ap.add_argument("--part", help="default: logits,replies,slots,tools; for the feature quant what LIGHT says")
    ap.add_argument("--with", dest="extra", default="", help="feature quant: further switches to turn on, from r27,r25,penalty")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--minutes", type=float, default=30, help="soak")
    ap.add_argument("--head", default=str(card.HEAD), help="separate MTP head, by default the one ruby pull fetches; none: the one in the model")
    card.add_args(ap)
    a = ap.parse_args()
    if (a.feature == "quant") != (a.quant in LIGHT):
        ap.error("the feature quant goes with %s, every other feature with q4 or q5" % ", ".join(LIGHT))
    a.extra = [x for x in a.extra.split(",") if x]
    if a.extra and (a.feature != "quant" or set(a.extra) - {"r27", "r25", "penalty"}):
        ap.error("--with takes r27, r25 and penalty, for the feature quant")
    plan = (LIGHT.get(a.quant) or "logits,replies,slots,tools").split(",")
    a.part = a.part.split(",") if a.part else plan
    if set(a.part) - set(PARTS):
        ap.error("parts: " + ", ".join(PARTS))
    f = features(a.quant, a.extra)[a.feature]
    a.arms = f.arms
    a.observe = any(x.must or x.must_not for x in f.arms)
    can_kld = bool(a.fake or not a.tree or (a.tree / "build/bin/g9-kld").is_file())   # without it, different logits end as INCOMPLETE
    if "kld" in a.part and not can_kld:
        sys.exit("the part kld needs build/bin/g9-kld")
    build = card.Build(a, ["g9-server", "g9-gen", *(["g9-kld"] if can_kld else [])])
    for x in [f.binary_has] if isinstance(f.binary_has, str) else f.binary_has:
        if not build.holds("g9-server", x):
            sys.exit("this build does not hold %s" % x)
    if not a.fake:
        card.pinned(card.MODEL[a.quant], *([a.head] if a.head != "none" else []))
    print("%s on %s, parts %s\n%s" % (a.feature, a.quant, ",".join(a.part), build.identity()))
    for arm in f.arms:
        print("  %-12s %s" % (arm.name, " ".join("%s=%s" % x for x in {**f.pins, **arm.env}.items())))
        print("  %-12s must run: %s; must not: %s" % ("", ", ".join(arm.must) or "-", ", ".join(arm.must_not) or "-"))
    if a.dry_run:
        return 0
    card.one_card(a)
    out = card.new_out("qualify-%s-%s" % (a.feature, a.quant))
    bad, open_, notes, seen, data = [], [], [], {x.name: [] for x in f.arms}, {"arms": {x.name: {} for x in f.arms}}
    try:
        differ = False
        if "logits" in a.part:
            first = None
            for arm in f.arms:
                rc, text, log, k = build.run("g9-gen", [card.MODEL[a.quant], "-p", CODE * 2, "--check-n", "--temp", "0", "--ctx", "4096", "--mtp", "0"],
                                             {**COMMON, **f.pins, **arm.env, "G9_LOGIT_HASH": 1}, out, arm.name + ".check-n", 600, observe=a.observe)
                bad += preset(f, arm, text + log)
                h, ok = HASH.search(text), re.search(r"check-n: 0 of (\d+) columns differ.*PASS", text)
                seen[arm.name].append(k)
                if rc or not h or not ok:
                    bad.append("%s check-n: exit %d, %s" % (arm.name, rc, next((x for x in text.splitlines() if x.startswith("check-n")), "no result")))
                    continue
                data["arms"][arm.name]["logits"] = list(h.groups())
                notes.append("%s: check-n %s columns, logits %s rows hash %s" % (arm.name, ok[1], *h.groups()))
                first = first or h.groups()
                differ |= first != h.groups()
        if {"replies", "slots", "tools"} & set(a.part):
            first = None
            for arm in f.arms:
                r, b, n = serve(a, build, out, f, arm, first)
                first = first or r
                bad += b
                notes += n
                seen[arm.name].append(r.pop("kernels"))
                data["arms"][arm.name].update(r)
        if a.observe and "logits" in a.part:          # check-n is what reaches every width
            for arm in f.arms:
                got = merge(*seen[arm.name])
                bad += ["%s: %s" % (arm.name, x) for x in dispatch(arm, got)]
                data["arms"][arm.name]["kernels"] = {n: [c, g] for n, (c, g) in sorted(got.items())}
        elif a.observe:
            open_.append("which kernels ran is only checked with the logits part")
        if differ and not can_kld:
            open_.append("KLD: the logits differ and this build has no g9-kld")
            notes.append("the logits are NOT bit-identical between the arms")
        elif differ or "kld" in a.part:
            base = None
            for arm in f.arms:
                k = data["arms"][arm.name]["kld"] = kld(a, build, out, f, arm)
                notes.append("%s: KLD decode %.6f, top-1 %.3f %%; prefill %.6f, %.3f %%" % (arm.name, *k["decode"], *k["prefill"]))
                base = base or k
                for mode in k:
                    if k[mode][0] > base[mode][0] or k[mode][1] < base[mode][1]:
                        bad.append("%s %s: worse than %s against the reference" % (arm.name, mode, f.arms[0].name))
                    if f.limit and (k[mode][0] > 0.01 or k[mode][1] < 95):
                        bad.append("%s %s: over the fixed limit (KLD 0.01, top-1 95 %%)" % (arm.name, mode))
            if differ:
                notes.append("the logits are NOT bit-identical between the arms")
        if "soak" in a.part:
            on = f.arms[-1] if a.feature != "fast" else f.arms[1]
            cmd = [sys.executable, "-B", str(card.LLMS / "gfx906-tooling/do/soak.py"), "run", "--bin", str(build.tree / "build/bin"), "--runtime", build.image,
                   "--model", str(card.MODEL[a.quant]), "--head", a.head if a.head != "none" else str(card.HEAD), *(["--server-arg=--mtp-file", "--server-arg=none"] if a.head == "none" else []), "--minutes", str(a.minutes), "--out", str(out / "soak")]
            cmd += ["--ctx", "61440"] if a.quant == "q5" else []      # four chats of 77824 don't fit beside Q5 on one card
            cmd += [x for k, v in {**f.pins, **on.env}.items() for x in ("--env", "%s=%s" % (k, v))]
            if a.fake:
                print(shlex.join(cmd))
            elif rc := subprocess.run(cmd, timeout=a.minutes * 60 + 2700).returncode:
                bad.append("soak: exit %d, see %s" % (rc, out / "soak"))
            if not a.fake:
                bad += ["soak: " + x for x in card.loaded_head("".join(p.read_text(errors="replace") for p in (out / "soak").rglob("server.log")), a.head)]
            notes.append("soak: %g minutes with %s" % (a.minutes, on.name))
        for p in PARTS[:4]:
            if p not in a.part:
                (open_ if p in plan else notes).append("part " + p + ("" if p in plan else ": not run here, shown on q4, q5 and iq3"))
        if a.feature in ("penalty", "combined"):
            notes.append("not covered here: that G9_PEN_DRAFT changes the draft side only (the PR's own tests/penalty_q4.py and g9-sampler-test)")
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, open_, notes, {"feature": a.feature, "pr": f.pr, "quant": a.quant, "build": build.identity(), "model": str(card.MODEL[a.quant]), **data})


if __name__ == "__main__":
    sys.exit(main())
