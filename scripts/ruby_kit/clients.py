"""ruby client NAME: point a coding agent at a Ruby server. Shows the change, asks, keeps a copy; never touches logins or keys."""
import json
import os
import re
import shutil

from .common import KitError, Server, add_server_args, confirm, diff, in_container, read_small, write_file


class Job:
    """what a client needs: path (the file), text (its new content), old (its present one or None), start (how to run it), notes."""

    def __init__(self, path, text, start, notes=()):
        self.path, self.text, self.start, self.notes = os.path.abspath(path), text, start, list(notes)
        self.old = read_small(self.path) if os.path.exists(self.path) else None


class S:
    """the settings of the server for a client: url, model, ctx, out (most reply tokens), vision, key (variable name or None)."""


def home(*p):
    return os.path.join(os.path.expanduser("~"), *p)


def load_json(path):
    """a JSON config as (dict, None), {} when there is none; KitError when it is not plain JSON (comments would be lost)."""
    if not os.path.exists(path):
        return {}
    try:
        d = json.loads(read_small(path) or "{}")
    except ValueError as e:
        raise KitError("%s is not plain JSON (%s). Ruby does not rewrite a file with comments; add the provider by hand (docs/clients.md)" % (path, e))
    if not isinstance(d, dict):
        raise KitError("%s does not hold a JSON object" % path)
    return d


def sub(d, key, path):
    v = d.setdefault(key, {})
    if not isinstance(v, dict):
        raise KitError("%s: %r is not an object; not touched" % (path, key))
    return v


def dump(d):
    return json.dumps(d, indent=2, ensure_ascii=False) + "\n"


def pi(s, path):
    path = path or os.path.join(os.environ.get("PI_CODING_AGENT_DIR") or home(".pi", "agent"), "models.json")
    d = load_json(path)
    p = sub(sub(d, "providers", path), "ruby", path)
    p.update(baseUrl=s.url + "/v1", api="openai-completions", apiKey="$" + s.key if s.key else "none")
    p.setdefault("compat", {"supportsDeveloperRole": False, "supportsStore": False, "maxTokensField": "max_tokens"})
    p["models"] = [m for m in p.get("models", []) if not isinstance(m, dict) or m.get("id") != s.model] if isinstance(p.get("models"), list) else []
    p["models"].insert(0, {"id": s.model, "name": s.model + " (Ruby)", "reasoning": True, "input": ["text", "image"] if s.vision else ["text"],
                           "contextWindow": s.ctx, "maxTokens": s.out, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}})
    return Job(path, dump(d), "pi --provider ruby --model %s" % s.model)


def opencode(s, path):
    base = os.path.join(os.environ.get("XDG_CONFIG_HOME") or home(".config"), "opencode")
    if not path:
        path = os.path.join(base, "opencode.json")
        if os.path.exists(path + "c"):
            raise KitError("%sc is there (JSON with comments), which Ruby does not rewrite; add the provider by hand (docs/clients.md)" % path)
    d = load_json(path)
    d.setdefault("$schema", "https://opencode.ai/config.json")
    p = sub(sub(d, "provider", path), "ruby", path)
    p.update(npm="@ai-sdk/openai-compatible", name="Ruby")
    o = sub(p, "options", path)
    o["baseURL"] = s.url + "/v1"
    o["apiKey"] = "{env:%s}" % s.key if s.key else "none"
    m = {"name": s.model, "limit": {"context": s.ctx, "output": s.out}}
    if s.vision:
        m.update(attachment=True, modalities={"input": ["text", "image"], "output": ["text"]})
    sub(p, "models", path)[s.model] = m
    return Job(path, dump(d), "opencode --model ruby/%s" % s.model)


def toml(v):
    return json.dumps(v, ensure_ascii=False)


def codex(s, path):
    path = path or os.path.join(os.environ.get("CODEX_HOME") or home(".codex"), "ruby.config.toml")
    lines = ["# written by ruby client codex: codex --profile ruby reads this file on top of config.toml",
             "model = " + toml(s.model), 'model_provider = "ruby"', "model_context_window = %d" % s.ctx,
             "model_auto_compact_token_limit = %d" % (s.ctx * 8 // 10), 'web_search = "disabled"', "",
             "[model_providers.ruby]", 'name = "Ruby"', "base_url = " + toml(s.url + "/v1"), 'wire_api = "responses"',
             "requires_openai_auth = false", "supports_websockets = false"] + (["env_key = " + toml(s.key)] if s.key else [])
    return Job(path, "\n".join(lines) + "\n", "codex --profile ruby", ["config.toml and your ChatGPT login are not touched"])


def claude(s, path):
    path = path or os.path.join(os.environ.get("CLAUDE_CONFIG_DIR") or home(".claude"), "ruby-settings.json")
    path = os.path.abspath(path)
    env = {"ANTHROPIC_BASE_URL": s.url, "ANTHROPIC_DEFAULT_HAIKU_MODEL": s.model, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    notes = ["settings.json and your login are not touched; plain claude still uses your account"]
    if not s.key:
        env["ANTHROPIC_AUTH_TOKEN"] = "none"             # else Claude Code would send the account's token to this server
    if s.ctx >= 100000:
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(max(100000, s.ctx * 85 // 100))   # its least is 100000
    else:
        notes.append("Claude Code's own prompt and tools take about 25K tokens and it compacts at 100K or more; with %d tokens long tasks will overflow" % s.ctx)
    start = "claude --settings %s" % (json.dumps(path) if " " in path else path)
    if s.key:
        start = ("$env:ANTHROPIC_AUTH_TOKEN = $env:%s; %s" if os.name == "nt" else 'ANTHROPIC_AUTH_TOKEN="$%s" %s') % (s.key, start)
        notes.append("start it exactly like this: without ANTHROPIC_AUTH_TOKEN set, Claude Code would send your account's token to the server")
    return Job(path, dump({"model": s.model, "env": env}), start, notes)


def hermes(s, path):
    if s.ctx < 64000:
        raise KitError("Hermes wants a context of 64,000 tokens or more; this server has %d" % s.ctx)
    path = path or os.path.join(os.environ.get("HERMES_HOME") or (os.path.join(os.environ.get("LOCALAPPDATA", ""), "hermes") if os.name == "nt" else home(".hermes")), "config.yaml")
    keys = [("provider", "custom"), ("base_url", s.url + "/v1"), ("default", s.model), ("context_length", s.ctx)] + ([("key_env", s.key)] if s.key else [])
    if os.path.exists(path):
        raise KitError("%s is there already, and Ruby does not rewrite YAML. Run these instead:\n%s" % (
            path, "\n".join("  hermes config set model.%s %s" % (a, b) for a, b in keys)))
    return Job(path, "model:\n" + "".join("  %s: %s\n" % (a, b if isinstance(b, int) else json.dumps(b)) for a, b in keys), "hermes")


CLIENTS = {"pi": pi, "opencode": opencode, "codex": codex, "claude-code": claude, "hermes": hermes}
PROGRAM = {"claude-code": "claude"}


def verify(name, text):
    """the new text parses in its own format."""
    if name in ("pi", "opencode", "claude-code"):
        json.loads(text)
    elif name == "codex":
        try:
            import tomllib
        except ImportError:
            return
        tomllib.loads(text)


def run(a, rb):
    s = S()
    server = Server(a.url, a.key_env)
    s.url, s.key = server.url, server.key_env if server.key else None
    if a.model and a.ctx:
        s.model, s.ctx, s.vision = a.model, a.ctx, a.vision
        if not re.fullmatch(r"[\w.:/@+ -]{1,200}", s.model):
            raise KitError("--model has characters a config file should not hold")
    else:
        s.model, ctx, vis, n = server.model(a.model)
        s.ctx, s.vision = a.ctx or ctx, vis or a.vision
        if not s.ctx:
            raise KitError("the server does not say how long %s's context is (not loaded yet?): give --ctx" % s.model)
        if n > 1 and not a.model:
            print("note: the server has %d chat models; this uses %s (--model picks another)" % (n, s.model))
    if s.ctx < 2048:
        raise KitError("--ctx %d is too short" % s.ctx)
    s.out = min(32768, s.ctx // 4)
    j = CLIENTS[a.name](s, os.path.expanduser(a.path) if a.path else None)
    verify(a.name, j.text)
    print("%s -> %s, %s, %d tokens%s" % (a.name, s.url, s.model, s.ctx, ", key from $%s" % s.key if s.key else ""))
    if not shutil.which(PROGRAM.get(a.name, a.name)):
        print("note: %s is not installed here (or not on PATH)" % PROGRAM.get(a.name, a.name))
    if j.old == j.text:
        print("%s already says this." % j.path)
    else:
        print(diff(j.old or "", j.text, j.path))
        if a.dry_run:
            print("(dry run: nothing written)")
        elif in_container() and not a.path:
            raise KitError("this runs in a container, whose home folder is gone afterwards: copy the lines above into the file on your "
                           "machine, run scripts/ruby.py from a checkout there, or mount a folder and give --path")
        elif confirm("Write %s%s?" % (j.path, " (a copy of the old one is kept)" if j.old is not None else ""), a.yes):
            old = write_file(j.path, j.text)
            print("Wrote %s%s" % (j.path, "; the old one is %s" % old if old else ""))
        else:
            return 1
    print("Start: " + j.start)
    for n in j.notes:
        print("note: " + n)
    return 0


def add(sub_, common):
    p = sub_.add_parser("client", help="set up pi, OpenCode, Codex, Claude Code or Hermes for a Ruby server")
    p.add_argument("name", choices=sorted(CLIENTS))
    add_server_args(p)
    p.add_argument("--model", help="the model's name (default: what the server serves)")
    p.add_argument("--ctx", type=int, help="its context (default: the server's)")
    p.add_argument("--vision", action="store_true", help="the model reads images (default: what the server says)")
    p.add_argument("--path", help="another config file")
    p.add_argument("--dry-run", "-n", action="store_true", help="show the change, write nothing")
    p.add_argument("--yes", action="store_true", help="do not ask")
