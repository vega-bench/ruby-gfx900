"""resume_image.py PORT IMGDIR [--lines N] [--seed N] [--text-only] [--save FILE] [--same-as FILE]: chat resume on slots
that have read an image. For an idle, freshly started Qwen server with a projector, 2 or more slots and chat resume
(SLOTS=2 MMPROJ=... G9_CHAT_RESUME_MB=8192, CTX 16384 or more a slot). Prints PASS|FAIL I.resimg.check detail.

More long text chats than slots, each with code words planted at four depths, all requests at temperature 0, one at a time:
  ref      every chat read in full: the reference replies, which must hold the code words (the prompts can be answered)
  control  every chat again, before any image: restored (a slot's own checkpoint or chat resume), reply = ref
  images   two image requests a slot, each a new chat, so the least recently used slot takes it: every slot has now read
           an image. The image comes early and a text longer than the chats follows, so the slot's pool position table
           holds image-shifted positions over all the rows a chat will restore
  after    every chat again: reply = ref, and read from host RAM (timings.cache_n = prompt tokens - 1). The first of
           them goes to the slot that read the last image but one; 2.2.1 read every one of them in full again
  cont     every chat continued (its reply, more notes, a question about old and new code words): reused at least up
           to the first prompt's end, and the reply holds the code words
  repeat   every continued chat again: restored at its last token, reply = cont's

What equal replies prove: ref, control, after and repeat stop reading at the same token (the prompt's last but one, where
the prompt checkpoint is), so the restored rows are a copy of the rows the reply was first written from and only the
last token and the reply are computed again: there greedy text has no legitimate reason to differ, and a difference
after the images but not in control is the image's doing. The reply is long enough to complete the pool the restore
point cuts. cont has no such reference in one run (reading its prompt in full would cut the prefill elsewhere, and
Qwen4's greedy text can follow the last bits of a batched prefill), so it is judged on its code words; for its text run
twice on fresh servers with the same --seed, first --text-only --save F (text requests in place of the images: the
same slots, the same restores, no image), then --same-as F: every reply must be equal. Not proven: that every slot read
an image (the server does not say which slot ran a request; it follows from the least-recently-used rule), and that a
wrong pool position would change the text (it moves one block's indexer key, which only matters once the prompt is
past the dense range, top_k + pool - 1 rows: raise --lines if the model's is larger than a chat)."""
import argparse, base64, json, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("img")
ap.add_argument("--lines", type=int, default=480)       # notes a chat: about 18 tokens each
ap.add_argument("--seed", type=int, default=int(time.time()) % 900000 + 100000)   # in every prompt's first line: nothing kept from an earlier run matches
ap.add_argument("--text-only", action="store_true"); ap.add_argument("--save"); ap.add_argument("--same-as")
ap.add_argument("--workers", type=int, default=1, help="concurrent text requests per wave")
ap.add_argument("--pool", type=int, help="require aligned and cut prefixes after images")
a = ap.parse_args()
if a.lines < 40 or a.workers < 1 or (a.pool is not None and a.pool < 2):
    ap.error("invalid lines, workers or pool")
if a.save and a.same_as:
    ap.error("use separate fresh servers to save and compare")
B = "http://127.0.0.1:%s" % a.port
fails = 0
def say(ok, c, d=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), "I.resimg." + c, d, flush=True)
def chat(msgs, max_tokens=200):
    b = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=900) as f: j = json.load(f)
    choice, np, cn = j["choices"][0], j["usage"]["prompt_tokens"], j["timings"]["cache_n"]
    text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip() or choice["finish_reason"] != "stop":
        raise ValueError("empty or unfinished reply")
    if type(np) != int or type(cn) != int or not 0 <= cn < np:
        raise ValueError("invalid prompt/cache counters")
    return text, np, cn
WORDS = ("amber", "birch", "cedar", "delta", "ember", "flint", "grove")
def code(i, k): return "%s-%d" % (WORDS[(i + 2 * k) % 7], (a.seed * (k + 3) + 7919 * i + 131 * k) % 9000 + 1000)
def note(i, k): return "Note %d.%d: shelf %d holds %d boxes of %s." % (i, k, (k * 7 + i) % 97, (k * 13 + i) % 51,
                                                                     ("nails", "screws", "bolts", "washers", "hinges")[(k + i) % 5])
def notes(i, k0, k1, plant): return "\n".join(note(i, k) + (" Code word %d of ledger %d is %s." % (plant[k], i, code(i, plant[k])) if k in plant else "")
                                              for k in range(k0, k1))
im = lambda f: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(a.img + "/" + f, "rb").read()).decode()}}
txt = lambda t: {"type": "text", "text": t}
from concurrent.futures import ThreadPoolExecutor
with urllib.request.urlopen(B + "/slots", timeout=30) as response:
    slots = json.load(response)
if not isinstance(slots, list) or len(slots) < 2 or a.workers > len(slots):
    ap.error("require at least two slots and enough for all workers")
K = len(slots)

def requests(prompts):
    if a.workers == 1:
        yield from map(chat, prompts)
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for start in range(0, len(prompts), a.workers):
                yield from pool.map(chat, prompts[start:start+a.workers])

M = K + 2
n = [a.lines + 7 * i for i in range(M)]   # a different length a chat: the restore point cuts a pool at different rows
plant = [{n[i] // 20: 1, n[i] * 7 // 20: 2, n[i] * 13 // 20: 3, n[i] - 6: 4} for i in range(M)]
P = [[{"role": "user", "content": "Ledger %d-%d.\n%s\n\nGive code words 1, 2, 3 and 4 of this ledger on one line, separated by commas. "
       "Then copy notes %d.%d, %d.%d and %d.%d exactly, one a line." % (a.seed, i, notes(i, 0, n[i], plant[i]), i, 3, i, n[i] // 2, i, n[i] - 2)}]
     for i in range(M)]
has = lambda reply, i, ks: all(code(i, k) in reply for k in ks)
out, ntok = {}, {}
def round_(name, prompts, want=None, full=False, least=None, codes=None):
    """each prompt once: replies; checks them against `want`, their code words, and the tokens reused"""
    got, diff, cold, miss, d = [], [], [], [], []
    offsets = set()
    for i, (r, np_, cn) in enumerate(requests(prompts)):
        if a.pool: offsets.add(cn % a.pool)
        got.append(r); d.append("%d/%d" % (cn, np_))
        if want and r != want[i]: diff.append(i)
        if codes and not has(r, i, codes): miss.append(i)
        if full and cn != 0: cold.append(i)
        if not full and cn < (least[i] if least else np_ - 1): cold.append(i)
        ntok.setdefault(name, []).append(np_)
    if a.pool and name == "after":
        say(0 in offsets and len(offsets) > 1, "boundary", "cache remainders %s" % sorted(offsets))
    out[name] = got
    reuse = "reused/prompt tokens " + " ".join(d)
    if full: say(not cold, name + ".read", reuse + ("; chats %s were not read in full: not a new --seed on this server?" % cold if cold else ""))
    else: say(not cold, name + ".reuse", reuse + ("; chats %s were read again" % cold if cold else ""))
    if want: say(not diff, name + ".same", "all %d replies equal" % len(got) if not diff else
                 "chats %s differ; chat %d: %r, expected %r" % (diff, diff[0], got[diff[0]][:120], want[diff[0]][:120]))
    if codes: say(not miss, name + ".codes", "every reply holds code words %s" % ", ".join(map(str, codes)) if not miss else
                  "chats %s lack one; chat %d: %r" % (miss, miss[0], got[miss[0]][:160]))
    return got
try:
    ref = round_("ref", P, full=True, codes=(1, 2, 3, 4))
    round_("control", P, want=ref)
    tail = a.lines + 7 * M + 100   # longer than every chat with its continuation
    empty = []
    for k in range(2 * K):
        head = "Picture request %d-%d. Look at this." % (a.seed, k)
        body = notes(90 + k, 0, tail, {}) + "\n\nIgnore the notes. What does the picture at the start show? One sentence."
        c = [txt(head + " (No picture this time.)\n" + body)] if a.text_only else [txt(head), im(("shapes.png", "chart.png")[k % 2]), txt(body)]
        r, np_, cn = chat([{"role": "user", "content": c}], 60)
        if not r.strip(): empty.append(k)
    say(not empty, "images", "%d %s requests of %d tokens%s" % (2 * K, "text (--text-only: no image is read)" if a.text_only else "image", np_,
                                                              "; empty replies to %s" % empty if empty else " answered"))
    round_("after", P, want=ref)
    Q = [P[i] + [{"role": "assistant", "content": ref[i]}, {"role": "user", "content": "More of ledger %d-%d.\n%s\n\nGive code words 1, 4 and 5 "
         "of this ledger on one line, separated by commas. Then copy note %d.%d exactly." % (a.seed, i, notes(i, n[i], n[i] + 40, {n[i] + 20: 5}), i, n[i] + 31)}]
         for i in range(M)]
    cont = round_("cont", Q, least=[x - 1 for x in ntok["ref"]], codes=(1, 4, 5))
    round_("repeat", Q, want=cont)
except Exception as e:
    say(False, "requests", "a request failed: %r" % e)
def complete(data):
    return (isinstance(data, dict) and set(data) == {"ref", "control", "after", "cont", "repeat"}
            and all(isinstance(v, list) and len(v) == M and
                    all(isinstance(t, str) and t.strip() for t in v) for v in data.values()))

if fails or not complete(out):
    raise SystemExit(1)
if a.same_as:
    with open(a.same_as, encoding="utf-8") as f:
        old = json.load(f)
    say(complete(old) and old == out, "same-as", "exact reference including continued replies")
    if fails:
        raise SystemExit(1)
if a.save:
    with open(a.save, "x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
say(True, "complete", "all rounds verified")
