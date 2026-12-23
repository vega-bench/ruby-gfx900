"""The built-in tools, and the approval hook: tools not marked safe ask y/N first (with a diff for file changes);
with -p (no one to ask) they are refused. --root keeps the file tools in one folder and drops run_command unless
--allow-run."""
import difflib, json, os, re, subprocess

from .ui import CYAN, DIM, PINK, ask_yes, c

SKIP = ("node_modules", "__pycache__", "venv", ".venv")


def walk(path):   # the files under path, without hidden folders and the usual caches
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP)
        for name in sorted(files): yield os.path.join(root, name)


def register(h):
    def diff(path, old, new):   # shown before write_file / edit_file ask
        try:
            with open(h.resolve(path), encoding="utf-8") as f: before = f.read()
        except (OSError, UnicodeDecodeError): before = ""
        after = before.replace(old, new, 1) if old is not None else new
        lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(), path, path, lineterm="", n=2))[2:]
        paint = lambda l: c(PINK, l) if l.startswith("-") else c(CYAN, l) if l.startswith("+") else c(DIM, l)
        more = "\n    ... %d more lines" % (len(lines) - 60) if len(lines) > 60 else ""
        return "\n".join("    " + paint(l) for l in lines[:60]) + more

    @h.tool(safe=True)
    def list_dir(path: str = "."):
        """List the files and folders in a directory (folders end with /).
        path: directory, default ."""
        d = h.resolve(path)
        names = sorted(n + ("/" if os.path.isdir(os.path.join(d, n)) else "") for n in os.listdir(d))
        return "\n".join(names[:300]) + ("\n... %d more" % (len(names) - 300) if len(names) > 300 else "") or "(empty)"

    @h.tool(safe=True)
    def read_file(path: str):
        """Read a text file.
        path: file path"""
        with open(h.resolve(path), encoding="utf-8", errors="replace") as f: text = f.read(40001)
        return text[:40000] + ("\n... (cut at 40000 characters)" if len(text) > 40000 else "")

    @h.tool(safe=True)
    def search(pattern: str, path: str = "."):
        """Search files under a directory for a regular expression, like grep -rn.
        pattern: regular expression
        path: directory or file, default ."""
        try: rx = re.compile(pattern)
        except re.error: rx = re.compile(re.escape(pattern))
        hits, top = [], h.resolve(path)
        for p in ([top] if os.path.isfile(top) else walk(top)):
            try:
                if os.path.getsize(p) > 2_000_000: continue
                with open(p, encoding="utf-8") as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line): hits.append("%s:%d: %s" % (os.path.relpath(p), i, line.strip()[:200]))
            except (UnicodeDecodeError, OSError): continue
            if len(hits) >= 100: return "\n".join(hits) + "\n... (first 100 matches)"
        return "\n".join(hits) or "no matches"

    @h.tool(preview=lambda a: diff(a.get("path", ""), None, a.get("content", "")))
    def write_file(path: str, content: str):
        """Create or overwrite a text file.
        path: file path
        content: the whole new file"""
        p = h.resolve(path)
        if os.path.dirname(p): os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f: f.write(content)
        return "wrote %d characters to %s" % (len(content), path)

    @h.tool(preview=lambda a: diff(a.get("path", ""), a.get("old", ""), a.get("new", "")))
    def edit_file(path: str, old: str, new: str):
        """Read the file first, then replace one exact piece of text. old must occur exactly once: include a few lines around the change.
        path: keep relative paths relative to the working directory, without a leading slash
        old: the exact text to replace, whitespace included
        new: the text to put in its place"""
        p = h.resolve(path)
        with open(p, encoding="utf-8") as f: text = f.read()
        n = text.count(old) if old else 0
        if n != 1: raise ValueError("old occurs %d times in %s; it must occur exactly once" % (n, path))
        with open(p, "w", encoding="utf-8") as f: f.write(text.replace(old, new))
        return "edited %s (%+d lines)" % (path, new.count("\n") - old.count("\n"))

    if not h.root or h.cfg.get("allow_run"):
        # Preview the final arguments after module hooks, with terminal controls escaped.
        @h.tool(preview=lambda args: json.dumps(args, ensure_ascii=True))
        def run_command(command: str):
            """Run a shell command and return its exit code and output.
            command: the command line"""
            try: r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120, cwd=h.root)
            except subprocess.TimeoutExpired: return "timed out after 120 s"
            return "exit code %d\n%s" % (r.returncode, (r.stdout + r.stderr)[-20000:])

    def approve(h, name, args):
        t = h.tools[name]
        if t["safe"]: return None
        if h.interactive and t["preview"]: print(t["preview"](args))
        if h.interactive and ask_yes("  allow %s?" % name): return None
        return {"block": "denied: the user did not allow this call"}
    h.on("before_tool", approve, last=True)
