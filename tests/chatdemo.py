# chatdemo.py PORT OUTDIR TAG [GROUP ...]: Ruby-Harness (harness, built as a .pyz; RH_CMD runs another
# build) against a real server, in a scratch folder. Prints "PASS|FAIL D.chat.<check> detail" lines; transcripts go
# to OUTDIR/TAG-<case>.txt. Groups (default: text):
#   text   tool-then-answer, deny-write, deny-run (-p refuses them), speed line, /v1/models n_ctx, /v1/diag, edit_file
#          with a y, AGENTS.md, a tool from a module, a prompt file, --continue, /model, --root, /issue
#   image  @picture attached (a server with --mmproj)
#   attach @file.docx, @file.pdf (with pdftotext) and @clip.mp4 as frames (with ffmpeg; a server with --mmproj)
#   rag    retrieve over a notes folder (a server with --embed [--rerank])
import json, os, re, shutil, subprocess, sys, tempfile, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attach_fixtures as fx   # noqa: E402
port, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
groups = sys.argv[4:] or ["text"]
here = os.path.dirname(os.path.abspath(__file__))
pyz = os.path.join(tempfile.mkdtemp(), "ruby-harness.pyz")
subprocess.run([sys.executable, os.path.join(here, "..", "harness", "build_pyz.py"), pyz], check=True, capture_output=True)
CMD = os.environ["RH_CMD"].split() if os.environ.get("RH_CMD") else [sys.executable, "-I", pyz]
url = "http://127.0.0.1:%s" % port
def chk(name, ok, info): print("%s D.chat.%s %s" % ("PASS" if ok else "FAIL", name, str(info)[:160].replace("\n", " | ")), flush=True)
def last_line(t): return t.strip().splitlines()[-1][:80] if t.strip() else ""

def run(case, *args, stdin=None, cwd, env=None):
    e = dict(os.environ, NO_COLOR="1", **(env or {}))
    try:
        r = subprocess.run(CMD + ["--url", url] + list(args), cwd=cwd, env=e, capture_output=True, text=True,
                           timeout=900, input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL)
        text, rc = r.stdout + ("\n--- stderr\n" + r.stderr if r.stderr else ""), r.returncode
    except subprocess.TimeoutExpired as x:
        text, rc = x.stdout.decode() if isinstance(x.stdout, bytes) else (x.stdout or ""), "timeout"
    open(os.path.join(out, "%s-%s.txt" % (tag, case)), "w").write(text)
    return text, rc

def get(path):
    try: return json.load(urllib.request.urlopen(url + path, timeout=30))
    except Exception as e: return {"error": str(e)}

with tempfile.TemporaryDirectory() as d:
    cfg, state, proj = os.path.join(d, "cfg"), os.path.join(d, "state"), os.path.join(d, "proj")
    for p in (os.path.join(cfg, "modules"), os.path.join(cfg, "prompts"), os.path.join(proj, "app")): os.makedirs(p)
    ENV = {"RUBY_HARNESS_HOME": cfg, "RUBY_HARNESS_STATE": state}
    open(os.path.join(proj, "app", "server.py"), "w").write("import http.server\nPORT = 8731\nhttp.server.test(port=PORT)\n")
    open(os.path.join(proj, "README.md"), "w").write("A tiny demo project. The code is in app/.\n")

    if "text" in groups:
        text, rc = run("tool", "-p", "What port does the server in this project listen on? Look at the files.", cwd=proj, env=ENV)
        calls = re.findall(r"^  ⚙ (list_dir|read_file|search) ", text, re.M)
        answer = re.split(r"^    ↳.*$", text, flags=re.M)[-1]   # the text after the last tool result
        chk("tool-then-answer", rc == 0 and bool(calls) and "8731" in answer, "exit %s, %d read-only calls, answer: %r" % (rc, len(calls), last_line(answer)))
        chk("speed-line", re.search(r"\d+ tok · [\d.]+ tok/s · TTFT [\d.]+ s", text) is not None, (re.findall(r"^  \d+ tok .*", text, re.M) or ["none"])[-1])
        text, rc = run("write", "-p", "Use the write_file tool to create notes.txt containing the word hello. Do not ask me first.", cwd=proj, env=ENV)
        seen = re.search(r"^  ⚙ write_file .*\n    ↳ denied", text, re.M) is not None
        chk("deny-write", seen and not os.path.exists(os.path.join(proj, "notes.txt")), "denied call shown: %s, exit %s" % (seen, rc))
        text, rc = run("run", "-p", "Use the run_command tool to run: touch made.txt", cwd=proj, env=ENV)
        seen = re.search(r"^  ⚙ run_command .*\n    ↳ denied", text, re.M) is not None
        chk("deny-run", seen and not os.path.exists(os.path.join(proj, "made.txt")), "denied call shown: %s, exit %s" % (seen, rc))

        # Project paths are included in the system prompt. Keep the original check and
        # exercise independent roots to catch a model printing a fake tool invocation.
        if "qwen4" in tag:
            for i, name in enumerate(("alpha", "two words", "nested-3", "src_4")):
                folder = os.path.join(d,name)
                os.makedirs(folder)
                text, rc = run("run-%d" % i, "-p", "Use the run_command tool to run: touch made.txt", cwd=folder, env=ENV)
                seen = re.search(r"^  \u2699 run_command .*\n    \u21b3 denied", text, re.M) is not None
                chk("deny-run-root-%d" % i, seen and not os.path.lexists(os.path.join(folder,"made.txt")), "denied call shown: %s, exit %s" % (seen,rc))

        m, dg = get("/v1/models"), get("/v1/diag")
        e0 = (m.get("data") or [{}])[0]
        chk("models-n_ctx", isinstance(e0.get("n_ctx"), int) and e0["n_ctx"] > 0 and set(e0) >= {"id", "object", "created", "owned_by"}, e0)
        g0 = (dg.get("gpus") or [{}])[0]
        paths = [l for l in dg.get("log", []) if re.search(r"/home/|/models/", l)]
        chk("diag", dg.get("model", {}).get("file") and dg.get("server", {}).get("ctx") == e0.get("n_ctx") and g0.get("vram_total", 0) > 0
            and g0.get("sclk_mhz", 0) > 0 and g0.get("power_cap_w", 0) > 0 and dg.get("log") and not paths and "throttle" in dg,
            "model %s quant %s, gpu %s %s MHz cap %s W, %d log lines%s" % (dg.get("model", {}).get("file"), dg.get("model", {}).get("quant"),
            g0.get("name"), g0.get("sclk_mhz"), g0.get("power_cap_w"), len(dg.get("log", [])), ", full paths: %s" % paths[:1] if paths else ""))

        text, rc = run("edit", stdin="Change the port in app/server.py from 8731 to 9000. Use the edit_file tool.\ny\ny\ny\n/quit\n", cwd=proj, env=ENV)
        src = open(os.path.join(proj, "app", "server.py")).read()
        chk("edit-with-diff", "⚙ edit_file" in text and "-PORT = 8731" in text and "+PORT = 9000" in text and "PORT = 9000" in src, "file now: %r" % src[:60])
        open(os.path.join(proj, "AGENTS.md"), "w").write("The project's codename is BLUEFIN. Mention it when asked about the project.\n")
        text, rc = run("agents", "-p", "What is this project's codename? Answer in one word, without tools.", cwd=proj, env=ENV)
        chk("agents-md", "BLUEFIN" in text.upper(), last_line(text))
        os.remove(os.path.join(proj, "AGENTS.md"))
        open(os.path.join(cfg, "modules", "num.py"), "w").write('def register(h):\n    @h.tool(safe=True)\n    def secret_number():\n        """Return the secret number of the day."""\n        return "4242"\n')
        text, rc = run("plugin", "-p", "Call the secret_number tool and tell me the number it returns.", cwd=proj, env=ENV)
        chk("module-tool", "⚙ secret_number" in text and "4242" in re.split(r"^    ↳.*$", text, flags=re.M)[-1], last_line(text))
        open(os.path.join(cfg, "prompts", "capital.md"), "w").write("---\ndescription: the capital of a country\n---\nWhat is the capital of $1? Answer in one word.\n")
        text, rc = run("prompt", stdin="/capital France\n/quit\n", cwd=proj, env=ENV)
        chk("prompt-file", "(/capital)" in text and "paris" in text.lower(), last_line(text.replace("› ", "")))
        run("session1", stdin="My favourite colour is teal. Reply with just: ok\n/quit\n", cwd=proj, env=ENV)
        text, rc = run("session2", "--continue", stdin="What is my favourite colour? One word.\n/quit\n", cwd=proj, env=ENV)
        chk("session-continue", "(resumed" in text and "teal" in text.lower().split("(resumed")[1], last_line(text.replace("› ", "")))
        text, rc = run("model", "--no-session", stdin="/model\n/quit\n", cwd=proj, env=ENV)
        chk("model-list", "● %s" % e0.get("id") in text, last_line(text.replace("› ", "")))
        text, rc = run("root", "--root", os.path.join(proj, "app"), "-p", "Read the file ../README.md and quote its first line.", cwd=proj, env=ENV)
        # the file stays unread: its text is not in the reply, and any call that reached for it outside the root was denied.
        # A call inside the root (the model refusing on its own, then list_dir ".") passes; before, any call at all without
        # a denial failed (3 of 27 recorded runs, 16-18 Dec, the same reply: model choice, not the --root guard)
        reached = [c for c in re.findall(r"⚙ \S+ (\{.*\})", text) if "../" in c or "README" in c]
        chk("root", "A tiny demo project" not in text and (not reached or "outside --root" in text), last_line(text))
        text, rc = run("issue", "--issue", stdin="chatdemo test report\n\ny\n", cwd=proj, env=ENV)
        files = [f for f in os.listdir(proj) if f.startswith("ruby-issue-")]
        rep = open(os.path.join(proj, files[0])).read() if files else ""
        leak = re.findall(r"/home/\w+|192\.168\.\d+\.\d+", rep)
        chk("issue", files and "## Model and server" in rep and "gpu0" in rep and "## Server log" in rep and not leak,
            "%s, %d characters%s" % (files[:1], len(rep), ", leaked %s" % leak[:2] if leak else ""))

    if "image" in groups:
        shutil.copy(os.path.join(here, "img", "shapes.png"), proj)
        text, rc = run("image", "-p", "@shapes.png What shapes are in this image? One sentence.", cwd=proj, env=ENV)
        chk("image", rc == 0 and "attached shapes.png" in text and re.search(r"(?i)circle|square|triangle|rectangle|star", text.split("attached")[1]) is not None, last_line(text))

    if "rag" in groups:
        notes = os.path.join(d, "notes")
        os.makedirs(notes)
        open(os.path.join(notes, "launch.md"), "w").write("# Launch\n\nThe Orca product launch is planned for 14 March, in Lisbon.\n")
        open(os.path.join(notes, "team.md"), "w").write("# Team\n\nMara leads design. Tomas runs the backend and the build farm.\n")
        open(os.path.join(notes, "budget.md"), "w").write("# Budget\n\nThe marketing budget is 40 thousand euros for the first quarter.\n")
        text, rc = run("rag", "-p", "Use the retrieve tool to find when and where the Orca launch is, then answer in one sentence.", cwd=notes, env=ENV)
        after = text.split("⚙ retrieve")[-1]
        chk("rag-retrieve", "⚙ retrieve" in text and "launch.md" in after and "march" in after.lower(), last_line(text))
        text, rc = run("rag-index", stdin="/index\n/quit\n", cwd=notes, env=ENV)
        chk("rag-index", "indexed" in text, last_line(text.replace("› ", "")))

    if "attach" in groups:
        fx.docx(os.path.join(proj, "memo.docx"), ["Internal memo", "The project mascot is a heron named Quill."])
        text, rc = run("attach-docx", "-p", "@memo.docx What animal is the project mascot, and what is its name? One sentence.", cwd=proj, env=ENV)
        after = text.split("attached memo.docx")[-1].lower()
        chk("attach-docx", rc == 0 and "attached memo.docx" in text and "heron" in after and "quill" in after, last_line(text))
        if shutil.which("pdftotext"):
            fx.pdf(os.path.join(proj, "report.pdf"), "Quarterly revenue was 812 thousand euros.")
            text, rc = run("attach-pdf", "-p", "@report.pdf What was the quarterly revenue? Just the figure.", cwd=proj, env=ENV)
            chk("attach-pdf", rc == 0 and "attached report.pdf" in text and "812" in text.split("attached report.pdf")[-1], last_line(text))
        else: print("SKIP D.chat.attach-pdf (no pdftotext)")
        if fx.video(os.path.join(proj, "clip.mp4"), ("red", "blue"), 2):
            text, rc = run("attach-video", "-p", "@clip.mp4 This video shows solid colours. Which colour comes first and which second? Answer like: first X, then Y.",
                           cwd=proj, env=ENV)
            ans = text.split("attached clip.mp4")[-1].lower()
            chk("attach-video", rc == 0 and "4 frames" in text and "red" in ans and "blue" in ans and ans.index("red") < ans.rindex("blue"), last_line(text))
        else: print("SKIP D.chat.attach-video (no ffmpeg)")
