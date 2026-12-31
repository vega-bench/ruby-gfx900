"""ruby transcript: keep a conversation (its messages and tools) in a file, and have a server read it again later.

This is the text, not the KV cache: after a restart the server reads every token again. What it saves is waiting for that
on your next question. Ruby-Harness keeps its own conversations (ruby-harness -c); this is for other clients' requests."""
import json
import os
import re
import stat
import sys

from .common import KitError, Server, add_server_args, clean, confirm, in_container, num, write_file

LIMIT = 64 << 20
KEEP = ("model", "messages", "tools", "chat_template_kwargs")
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


def folder(make=False):
    d = os.path.join(os.environ.get("RUBY_STATE") or os.path.join(os.path.expanduser("~"), ".local", "state", "ruby"), "transcripts")
    if make:
        if in_container() and not os.environ.get("RUBY_STATE"):
            raise KitError("this runs in a container, whose files are gone afterwards: mount a folder and name it with RUBY_STATE")
        os.makedirs(d, mode=0o700, exist_ok=True)
    if os.name == "posix" and os.path.isdir(d):
        st = os.lstat(d)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise KitError("%s must be a folder of yours that nobody else can read (chmod 700)" % d)
    return d


def path_of(name, make=False):
    if not SLUG.match(name):
        raise KitError("a transcript's name is letters, digits, _ . - (at most 64)")
    return os.path.join(folder(make), name + ".json")


def parse(text):
    """a request body (JSON), or a Ruby-Harness session (JSON lines), as {messages, tools, ...}."""
    try:
        d = json.loads(text)
    except RecursionError:
        raise KitError("nested too deeply")
    except ValueError:
        try:
            rows = [json.loads(x) for x in text.splitlines() if x.strip()]
        except (ValueError, RecursionError):
            raise KitError("neither a JSON request nor JSON lines")
        d = {"messages": [r for r in rows if isinstance(r, dict) and "role" in r]}
    if isinstance(d, list):
        d = {"messages": d}
    m = d.get("messages") if isinstance(d, dict) else None
    if not isinstance(m, list) or not m or not all(isinstance(x, dict) and x.get("role") in ("system", "developer", "user", "assistant", "tool") for x in m):
        raise KitError("no messages in it (want {\"messages\": [{\"role\": ..., \"content\": ...}, ...]}, as sent to /v1/chat/completions)")
    d = {k: d[k] for k in KEEP if k in d}
    if not isinstance(d.get("tools", []), list) or not isinstance(d.get("chat_template_kwargs", {}), dict) or not isinstance(d.get("model", ""), str):
        raise KitError("tools, chat_template_kwargs or model have the wrong shape")
    return d


def read(path):
    with (sys.stdin.buffer if path == "-" else open(path, "rb")) as f:
        b = f.read(LIMIT + 1)
    if len(b) > LIMIT:
        raise KitError("larger than %d MB" % (LIMIT >> 20))
    return parse(b.decode("utf-8", "replace"))


def words(m):
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "[%s]" % p.get("type")) if isinstance(p, dict) and isinstance(p.get("text", ""), str) else "" for p in c)
    if m.get("tool_calls"):
        c = (c or "") + " [tool call]"
    return clean(c or "", 100)


def run(a, rb):
    if a.action == "list":
        d = folder()
        for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if n.endswith(".json"):
                print("%-30s %8.1f KB" % (n[:-5], os.path.getsize(os.path.join(d, n)) / 1000))
        return 0
    if not a.name:
        raise KitError("which transcript? ruby transcript %s NAME" % a.action)
    if a.action == "save":
        if not a.file:
            raise KitError("give the request to keep: ruby transcript save NAME REQUEST.json (- reads standard input)")
        d, p = read(a.file), path_of(a.name, True)
        if os.path.exists(p) and not confirm("%s exists. Replace it (a copy is kept)?" % a.name, a.yes):
            return 1
        write_file(p, json.dumps(d, ensure_ascii=False) + "\n")
        print("Kept %d messages and %d tools in %s. It holds the whole conversation as plain text, anything secret in it included." % (
            len(d["messages"]), len(d.get("tools", [])), p))
        return 0
    p = path_of(a.name)
    if not os.path.isfile(p):
        raise KitError("no transcript %s (ruby transcript list)" % a.name)
    d = read(p)
    if a.action == "show":
        if a.json:
            print(json.dumps(d, indent=2, ensure_ascii=True))
            return 0
        for i, m in enumerate(d["messages"]):
            print("%4d %-9s %s" % (i + 1, m["role"], words(m)))
        return 0
    S = Server(a.url, a.key_env)
    d["model"] = S.model(a.model)[0]
    d.update(max_tokens=1, stream=False, temperature=0)
    r = S.json("/v1/chat/completions", d, timeout=3600)
    t = r.get("timings") if isinstance(r, dict) else None
    n, c, ms = num(t, "prompt_n", default=0), num(t, "cache_n", default=0), num(t, "prompt_ms", default=0)
    print("%s has read %s: %d tokens in %.1f s, %d were still there." % (S.url, a.name, n, ms / 1000, c))
    print("A client that now sends the same messages and tools, plus a new one, waits only for the new part, until another request takes the slot.")
    return 0


def add(sub, common):
    p = sub.add_parser("transcript", help="keep a conversation's messages in a file, and have a server read them again (not a KV cache)")
    p.add_argument("action", choices=["save", "list", "show", "restore"])
    p.add_argument("name", nargs="?")
    p.add_argument("file", nargs="?", help="save: the request body as JSON, or a Ruby-Harness session; - is standard input")
    p.add_argument("--model", help="restore: the model's name when the server has several")
    p.add_argument("--json", action="store_true", help="show: the whole request")
    p.add_argument("--yes", action="store_true", help="do not ask")
    add_server_args(p)
