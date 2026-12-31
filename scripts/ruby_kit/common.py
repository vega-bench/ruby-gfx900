"""What the tools share: the HTTP client, safe text, file writes with a backup, the cards' live readings."""
import datetime
import difflib
import http.client
import json
import math
import os
import re
import stat
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

GB = 1e9
MAX_REPLY = 16 << 20
URL = "http://127.0.0.1:8080"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")


class KitError(Exception):
    """a problem to tell the user in one line."""


def clean(s, most=300):
    """text from a file or a server, safe to print: no control, escape or direction characters, bounded."""
    s = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in str(s)[:most * 4])
    return s if len(s) <= most else s[:most - 3] + "..."


def k(ctx):
    return "%dK" % (ctx // 1024) if ctx % 1024 == 0 else str(ctx)


def num(d, *path, default=None):
    """a finite number at d[path...], else default: a server's JSON is not trusted to have the right shape."""
    for p in path:
        d = d[p] if isinstance(d, dict) and p in d else d[p] if isinstance(d, list) and isinstance(p, int) and p < len(d) else None
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) else default


def in_container():
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def confirm(question, yes):
    if yes:
        return True
    if not sys.stdin or not sys.stdin.isatty():
        print("Not done: this needs an answer. Run it in a terminal, or add --yes.")
        return False
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


# --------------------------------------------------------------------------------------------------------------- files

def read_small(path, most=4 << 20):
    """a small regular file as text. KitError when it is not one."""
    with open(path, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise KitError("%s is not a regular file" % path)
        b = f.read(most + 1)
    if len(b) > most:
        raise KitError("%s is larger than %d MB" % (path, most >> 20))
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise KitError("%s is not UTF-8 text" % path)


def write_file(path, text, mode=0o600, backup=True):
    """replace path in one step, keeping its permissions and a dated copy of what was there. Returns the copy's path.
    A link is followed, so a dotfile kept elsewhere stays a link."""
    path = os.path.realpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = None
    if os.path.lexists(path):
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            raise KitError("%s is not a regular file" % path)
        mode = stat.S_IMODE(st.st_mode)
        if backup:
            stamp, n = datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), 0
            while True:
                old = "%s.ruby-backup-%s%s" % (path, stamp, "-%d" % n if n else "")
                try:
                    fd = os.open(old, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), mode)
                    break
                except FileExistsError:
                    n += 1
            with open(path, "rb") as src, os.fdopen(fd, "wb") as dst:
                dst.write(src.read())
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".ruby-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "posix":
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return old


SECRET = re.compile(r"(key|token|secret|password|passwd|authorization|credential|cookie|bearer)", re.I)
VALUE = re.compile(r"""^(\s*[-+ ]?\s*["']?[\w.-]+["']?\s*[:=]\s*)(.+?)(,?\s*)$""")
KEYISH = re.compile(r"\b(sk-[\w-]{8,}|hf_\w{8,}|gh[pousr]_\w{8,}|xox\w-[\w-]{8,}|AIza[\w-]{8,}|eyJ[\w-]{8,}[\w.-]*)")


def redact(line):
    """a line of a config file with anything that may be a key hidden. "none", "$VAR", "{env:VAR}", numbers stay."""
    line = KEYISH.sub("<hidden>", line)
    m = VALUE.match(line)
    if m and SECRET.search(m[1]):
        v = m[2].strip("\"' ")
        if not re.fullmatch(r"none|\$\{?\w+\}?|\{env:\w+\}|\d*|true|false|null|[\[{]", v) and not re.search(r"env_key|key_env|token_limit|max_?tokens", m[1], re.I):
            return m[1] + "<hidden>" + m[3]
    return line


def diff(old, new, name):
    """a unified diff with keys hidden."""
    d = difflib.unified_diff(old.splitlines(), new.splitlines(), name + " (now)", name + " (new)", lineterm="", n=2)
    return "\n".join(clean(redact(x), 400) for x in d)


# -------------------------------------------------------------------------------------------------------------- server

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):
        return None


def check_url(url):
    """scheme://host[:port][/path] without a trailing slash or /v1."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    if re.search(r"[\x00-\x20\x7f]", url):                 # urlsplit drops some of these in silence
        raise KitError("not a server address: %s" % clean(url, 80))
    try:
        u = urllib.parse.urlsplit(url)
        u.port
    except ValueError:
        raise KitError("not a server address: %s" % clean(url, 80))
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment or \
            not re.fullmatch(r"[\w.:\[\]/-]+", u.netloc + u.path):
        raise KitError("not a server address (want http://HOST:PORT, no key or login in it)")
    url = url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


class Server:
    """a Ruby server. The key comes from an environment variable, goes only to this address and is never printed."""

    def __init__(self, url=None, key_env=None):
        self.url = check_url(url or os.environ.get("RUBY_URL") or URL)
        if key_env and not ENV_NAME.match(key_env):
            raise KitError("--key-env wants the NAME of an environment variable, not the key itself")
        self.key_env = key_env or ("RUBY_API_KEY" if os.environ.get("RUBY_API_KEY") else None)
        self.key = os.environ.get(self.key_env, "") if self.key_env else ""
        if key_env and not self.key:
            raise KitError("the environment variable %s is not set" % key_env)
        if self.key and not re.fullmatch(r"[!-~]+", self.key):
            raise KitError("the key in %s has characters a header cannot carry" % self.key_env)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def open(self, path, body=None, timeout=10):
        h = {"User-Agent": "ruby-kit"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        try:
            return self.opener.open(urllib.request.Request(self.url + path, data, h), timeout=timeout)
        except urllib.error.HTTPError as e:
            with e:
                try:
                    msg = json.loads(e.read(1 << 16)).get("error")
                    msg = msg.get("message", "") if isinstance(msg, dict) else msg
                except (ValueError, OSError, AttributeError):
                    msg = ""
            err = KitError("%s%s answered HTTP %d%s" % (self.url, path, e.code, ": " + clean(self.hide(msg)) if msg else ""))
            if e.code == 401:
                err = KitError("%s wants an API key: put it in an environment variable and give its name with --key-env" % self.url)
            err.status = e.code
            raise err
        except (OSError, http.client.HTTPException) as e:
            err = KitError("no answer from %s (%s)" % (self.url, clean(getattr(e, "reason", None) or e, 120)))
            err.status = 0
            raise err

    def hide(self, s):
        return str(s).replace(self.key, "<hidden>") if self.key else str(s)

    def text(self, path, body=None, timeout=10):
        with self.open(path, body, timeout) as r:
            try:
                b = r.read(MAX_REPLY + 1)
            except (OSError, http.client.HTTPException) as e:
                raise KitError("%s%s stopped in the middle (%s)" % (self.url, path, clean(e, 80)))
        if len(b) > MAX_REPLY:
            raise KitError("%s%s sent more than %d MB" % (self.url, path, MAX_REPLY >> 20))
        return self.hide(b.decode("utf-8", "replace"))

    def json(self, path, body=None, timeout=10):
        t = self.text(path, body, timeout)
        try:
            return json.loads(t)
        except (ValueError, RecursionError):
            raise KitError("%s%s did not answer with JSON (is this a Ruby server?)" % (self.url, path))

    def model(self, want=None):
        """(id, context, vision) of the model served, or of want when several are."""
        d = self.json("/v1/models")
        rows = [m for m in (d.get("data") if isinstance(d, dict) else None) or [] if isinstance(m, dict) and isinstance(m.get("id"), str)]
        chat = [m for m in rows if str((m.get("meta") or {}).get("kind", "chat") if isinstance(m.get("meta"), dict) else "chat") == "chat"
                and (m.get("ruby") or {}).get("type", "chat") == "chat"]
        pick = [m for m in chat if m["id"] == want] if want else chat
        if not pick:
            raise KitError("%s serves no %s; it has: %s" % (self.url, "model %r" % want if want else "chat model",
                                                          ", ".join(clean(m["id"], 80) for m in rows) or "none"))
        m = pick[0]
        if not NAME.match(m["id"]) and not re.fullmatch(r"[\w.:/@+ -]{1,200}", m["id"]):
            raise KitError("the server's model name has characters a config file should not hold; start it with --alias NAME")
        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
        ctx = num(m, "n_ctx") or num(meta, "n_ctx") or num(m, "ruby", "ctx") or 0
        return m["id"], int(ctx), bool(meta.get("vision") or "vision" in (m.get("capabilities") or [])), len(chat)


def parse_metrics(text):
    """{name: value} of a Prometheus page's plain samples."""
    out = {}
    for line in text.splitlines()[:5000]:
        f = line.split()
        if len(f) == 2 and re.fullmatch(r"[A-Za-z_][\w:]*", f[0]):
            try:
                v = float(f[1])
            except ValueError:
                continue
            if math.isfinite(v):
                out[f[0]] = v
    return out


# --------------------------------------------------------------------------------------------------------------- cards

def _int(p):
    try:
        with open(p) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def card_live(card):
    """what a card reports now: {used, total, bar (bytes), cap_w, cap_default_w, edge_c, junction_c}; missing ones are None."""
    d = card.get("sysfs")
    out = dict.fromkeys(("used", "total", "bar", "cap_w", "cap_default_w", "edge_c", "junction_c"))
    if not d:
        return out
    out["used"], out["total"] = _int(d + "/mem_info_vram_used"), _int(d + "/mem_info_vram_total")
    out["bar"] = _int(d + "/mem_info_vis_vram_total")
    try:
        hw = sorted(os.listdir(d + "/hwmon"))
    except OSError:
        hw = []
    if hw:
        h = "%s/hwmon/%s/" % (d, hw[0])
        for key, f, div in (("cap_w", "power1_cap", 1e6), ("cap_default_w", "power1_cap_default", 1e6),
                            ("edge_c", "temp1_input", 1e3), ("junction_c", "temp2_input", 1e3)):
            v = _int(h + f)
            out[key] = v / div if v is not None else None
    return out


def add_server_args(p):
    p.add_argument("--url", help="the server (default $RUBY_URL, else %s)" % URL)
    p.add_argument("--key-env", metavar="VAR", help="the environment variable that holds the server's API key (default RUBY_API_KEY)")
