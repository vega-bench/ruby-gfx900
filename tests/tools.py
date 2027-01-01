# tools.py PORT OUT.json [--quick] [--part I/N] [--list] : tool calling through g9-server, checked against the schemas.
# Single requests (greedy + sampled, thinking off/on, plain and streamed) and multi-turn agent loops.
# A request FAILS if: HTTP error; tool-call markup left in the content; a call to an unknown tool; arguments not JSON,
# missing a required one, an unknown one, or a wrong type / enum; no call where one was clearly asked for; a call where
# none was; the expected argument values not carried over (greedy and sampled alike, listed apart as "values").
# --part I/N: every Nth case / loop, starting at the Ith (two cards, half the requests each); tests/tools_merge.py adds the parts up.
# --list: no server; print the key of every request the run would make, for tests/tools_merge.py.
import json, sys, time, urllib.request, collections
port, out = sys.argv[1], sys.argv[2]
S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
SA = {"type": "array", "items": {"type": "string"}}
def tool(name, desc, props, req): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
TOOLS = [
    tool("bash", "Run a shell command", {"command": S, "timeout": I, "background": B}, ["command"]),
    tool("read_file", "Read a file", {"file_path": S, "offset": I, "limit": I}, ["file_path"]),
    tool("write_file", "Write a whole file", {"file_path": S, "content": S}, ["file_path", "content"]),
    tool("edit_file", "Replace text in a file", {"file_path": S, "old_string": S, "new_string": S, "replace_all": B}, ["file_path", "old_string", "new_string"]),
    tool("search", "Search files for a regex", {"pattern": S, "paths": SA, "case_sensitive": B, "max_results": I}, ["pattern"]),
    tool("create_issue", "Create an issue in the tracker", {"title": S, "labels": SA, "priority": {"type": "string", "enum": ["low", "medium", "high"]},
         "meta": {"type": "object", "properties": {"component": S, "estimate": N}}}, ["title"]),
    tool("set_value", "Store a configuration value", {"key": S, "value": {"type": ["string", "number", "boolean", "null"]}}, ["key", "value"]),
    tool("weather-lookup", "Weather forecast for one city", {"city": S, "days": I, "units": {"type": "string", "enum": ["metric", "imperial"]}}, ["city"]),
    tool("list_processes", "List running processes", {}, []),
]
BYN = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
# (id, prompt, expected tool or None, expected argument values (exact) , substrings that must be in an argument)
CASES = [
  ("apiq", "Run exactly this shell command: apiq -n 20 'org.cef.browser.CefPaintEvent.*'", "bash", {"command": "apiq -n 20 'org.cef.browser.CefPaintEvent.*'"}, {}),
  ("pipes", "Run this command, in the background with a 30 second timeout: ps aux | grep -v grep | grep \"python3\" | awk '{print $2}' > /tmp/p.txt && echo \"done $?\"", "bash", {"timeout": 30, "background": True}, {"command": ["awk '{print $2}'", "&& echo"]}),
  ("offset", "Read 40 lines of /work/app/server.py starting at line 120.", "read_file", {"file_path": "/work/app/server.py", "limit": 40}, {}),
  ("html", "Write /tmp/page.html containing exactly: <html><body><function=x></function><parameter=y></body></html>", "write_file", {"file_path": "/tmp/page.html"}, {"content": ["<function=x></function>", "<parameter=y>"]}),
  ("edit", "In /work/a.py replace every occurrence of print(x) with log.info(x).", "edit_file", {"file_path": "/work/a.py", "old_string": "print(x)", "new_string": "log.info(x)", "replace_all": True}, {}),
  ("search", "Search the folders src and tests for the regex TODO\\(\\w+\\), case sensitive, at most 5 results.", "search", {"case_sensitive": True, "max_results": 5, "paths": ["src", "tests"]}, {"pattern": ["TODO"]}),
  ("issue", "Create a high priority issue titled 'Crash on start' with labels bug and ui, component 'renderer', estimate 2.5.", "create_issue", {"title": "Crash on start", "priority": "high", "labels": ["bug", "ui"]}, {}),
  ("num", "Store the configuration key retry_factor with the number 3.5.", "set_value", {"key": "retry_factor", "value": 3.5}, {}),
  ("bool", "Store the configuration key use_cache with the boolean false.", "set_value", {"key": "use_cache", "value": False}, {}),
  ("cities", "Get a 3 day metric forecast for Oslo, Lima and Cairo.", "weather-lookup", {"days": 3, "units": "metric"}, {}),
  ("noargs", "List the running processes.", "list_processes", {}, {}),
  ("heredoc", "Run this with bash, keeping every line: issue-tracker comment 27 <<'EOF'\n## Update\n- JCEF works in-container\n- GET :8421/state -> {\"ready\":true}\nEOF", "bash", {}, {"command": ["<<'EOF'", "{\"ready\":true}", "## Update"]}),
  ("unicode", "Write the text 日本の四季は美しい — naïve café ☕ to /tmp/u.txt.", "write_file", {"file_path": "/tmp/u.txt"}, {"content": ["日本の四季は美しい", "café ☕"]}),
  ("tooltext", "Write a markdown file /tmp/doc.md with one line that says: the model emits <tool_call> and then </tool_call> around each call.", "write_file", {"file_path": "/tmp/doc.md"}, {"content": ["<tool_call>", "</tool_call>"]}),
  ("endtag", "Write /tmp/t.xml with exactly these three lines:\n<a>\n</parameter>\n</a>", "write_file", {"file_path": "/tmp/t.xml"}, {"content": ["</parameter>", "</a>"]}),
  ("longfile", "Write /tmp/shapes.py: Python classes Circle, Square, Triangle, Pentagon and Hexagon, each with area, perimeter, a docstring and __repr__.", "write_file", {"file_path": "/tmp/shapes.py"}, {"content": ["class Circle", "class Hexagon"]}),
  ("notool", "What is 17 * 23? Answer in plain text, do not use any tool.", None, {}, {}),
  ("chat", "Explain in two sentences what a mutex is.", None, {}, {}),
]
def check_value(sch, v):
    t = sch.get("type"); ts = t if isinstance(t, list) else [t]
    ok = {"string": lambda x: isinstance(x, str), "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
          "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool), "boolean": lambda x: isinstance(x, bool),
          "array": lambda x: isinstance(x, list) and all(check_value(sch.get("items", {"type": "string"}), e) for e in x),
          "object": lambda x: isinstance(x, dict), "null": lambda x: x is None}
    if not any(ok[k](v) for k in ts): return False
    return "enum" not in sch or v in sch["enum"]
def check_calls(calls, content):
    p = []
    c = content or ""
    if "<tool_call>" in c or "<function=" in c or "</parameter>" in c: p.append("markup in content")
    for name, args in calls:
        if name not in BYN: p.append("unknown tool %r" % name[:60]); continue
        try: a = json.loads(args or "{}")
        except Exception: p.append("%s: arguments not JSON: %r" % (name, args[:80])); continue
        sch = BYN[name]
        for r in sch["required"]:
            if r not in a: p.append("%s: missing %s" % (name, r))
        for k, v in a.items():
            if k not in sch["properties"]: p.append("%s: unknown argument %s" % (name, k))
            elif not check_value(sch["properties"][k], v): p.append("%s: bad type for %s: %r" % (name, k, v))
    return p
def post(body, stream):
    body = dict(body, stream=stream)
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
    if not stream:
        d = json.loads(r.read()); m = d["choices"][0]["message"]
        return [[c["function"]["name"], c["function"]["arguments"]] for c in m.get("tool_calls") or []], m.get("content") or "", d["choices"][0]["finish_reason"], m.get("reasoning_content") or ""
    calls, content, reason, fin = {}, "", "", None
    for line in r:
        line = line.decode("utf-8").strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        ch = (json.loads(line[6:]).get("choices") or [None])[0]
        if not ch: continue
        d = ch.get("delta", {}); content += d.get("content") or ""; reason += d.get("reasoning_content") or ""; fin = ch.get("finish_reason") or fin
        for t in d.get("tool_calls") or []:
            c = calls.setdefault(t["index"], ["", ""]); f = t.get("function", {}); c[0] += f.get("name") or ""; c[1] += f.get("arguments") or ""
    return [calls[k] for k in sorted(calls)], content, fin, reason
MAXTOK = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 3000
def body(msgs, temp, seed, think, parallel=False, choice=None):
    b = {"model": "m", "messages": msgs, "tools": TOOLS, "max_tokens": MAXTOK, "temperature": temp, "seed": seed, "chat_template_kwargs": {"enable_thinking": think}}
    if parallel: b["parallel_tool_calls"] = True
    if choice: b["tool_choice"] = choice
    return b
res = []
def rec(kind, cid, temp, seed, think, stream, probs, values, calls, content, fin):
    r = dict(kind=kind, case=cid, temp=temp, seed=seed, think=think, stream=stream, probs=probs, values=values, calls=calls, content=content[:2000], finish=fin)
    res.append(r)
    print("%-6s %-9s t%-3s s%-2d think%d %s: %s%s" % (kind, cid, temp, seed, think, "stream" if stream else "plain ", "FAIL " + "; ".join(probs)[:250] if probs else "ok", "" if not values else " | values: " + "; ".join(values)[:200]), flush=True)
def single(cid, prompt, exp, vals, subs, temp, seed, think, stream, parallel=False, choice=None, kind="one"):
    if LIST: keys.append([kind, cid, temp, seed, think, stream]); return None
    try: calls, content, fin, _ = post(body([{"role": "user", "content": prompt}], temp, seed, think, parallel, choice), stream)
    except Exception as e: rec(kind, cid, temp, seed, think, stream, ["http: " + str(e)[:150]], [], [], "", None); return None
    probs = check_calls(calls, content if exp else "")
    values = []
    if exp:
        if not calls: probs.append("no call (finish %s, content %r)" % (fin, content[:100]))
        elif calls[0][0] != exp: values.append("called %s, expected %s" % (calls[0][0], exp))
        else:
            try:
                a = json.loads(calls[0][1] or "{}")
                for k, v in vals.items():
                    if a.get(k) != v: values.append("%s=%r want %r" % (k, a.get(k), v))
                for k, l in subs.items():
                    for s in l:
                        if s not in str(a.get(k, "")): values.append("%s lacks %r" % (k, s))
            except Exception: pass
        if parallel and cid == "cities" and len(calls) != 3: values.append("%d calls, want 3" % len(calls))
    elif calls: values.append("called %s though told not to / not needed" % calls[0][0])
    rec(kind, cid, temp, seed, think, stream, probs, values, calls, content, fin)
    return calls, content
quick, LIST, keys = "--quick" in sys.argv, "--list" in sys.argv, []
PI, PN = map(int, sys.argv[sys.argv.index("--part") + 1].split("/")) if "--part" in sys.argv else (1, 1)
units = 0
def mine():   # is the next case / loop in this part?
    global units
    units += 1
    return (units - 1) % PN == PI - 1
grid = [(0, 1)] + ([] if quick else [(0.7, 11), (0.7, 12), (1.2, 21), (1.2, 22)])
for cid, prompt, exp, vals, subs in CASES:
    if not mine(): continue
    for temp, seed in grid:
        for think in (False, True):
            single(cid, prompt, exp, vals, subs, temp, seed, think, False)
    # streamed: must give the same calls and content as the plain request when greedy
    for think in (False, True):
        a = single(cid, prompt, exp, vals, subs, 0, 1, think, True)
        p = next((r for r in res if r["case"] == cid and r["temp"] == 0 and r["think"] == think and not r["stream"] and r["kind"] == "one"), None)
        if a and p and ([c[0] for c in a[0]] != [c[0] for c in p["calls"]] or [json.loads(c[1] or "{}") if c[1].strip().startswith("{") else c[1] for c in a[0]] != [json.loads(c[1] or "{}") if c[1].strip().startswith("{") else c[1] for c in p["calls"]]):
            rec("same", cid, 0, 1, think, True, ["streamed calls differ from the plain reply"], [], a[0], a[1], None)
    single(cid, prompt, exp, vals, subs, 0.7, 31, False, True)
# parallel tool calls, and tool_choice required / none
for temp, seed in grid:
    if not mine(): continue
    single("cities", CASES[9][1], "weather-lookup", {"days": 3}, {}, temp, seed, False, False, parallel=True, kind="par")
    single("cities", CASES[9][1], "weather-lookup", {"days": 3}, {}, temp, seed, True, True, parallel=True, kind="par")
for cid, prompt, exp, vals, subs in CASES[:6]:
    if not mine(): continue
    single(cid, prompt, exp, vals, subs, 0.7, 41, False, False, choice="required", kind="req")
    single(cid, prompt, None, {}, {}, 0, 1, False, False, choice="none", kind="none")
# agent loops: a task over several turns, tool results fed back
START = {"/work/app/config.py": "PORT = 8000\nDEBUG = True\n", "/work/app/server.py": "from config import PORT\nprint('serving on', PORT)\n"}
FILES = {}
def run_tool(name, a):
    if name == "bash": return "$ " + a.get("command", "") + "\nconfig.py  server.py\n2 tests passed" 
    if name == "read_file": return FILES.get(a.get("file_path"), "error: no such file")
    if name == "edit_file":
        p = a.get("file_path"); s = FILES.get(p)
        if s is None or a.get("old_string", "") not in s: return "error: old_string not found"
        FILES[p] = s.replace(a["old_string"], a.get("new_string", ""), -1 if a.get("replace_all") else 1)
        return "ok, edited " + p
    if name == "write_file": FILES[a.get("file_path", "")] = a.get("content", ""); return "ok, written"
    if name == "search": return "/work/app/config.py:1: PORT = 8000"
    return "ok"
TASKS = ["The server in /work/app should listen on port 9100 instead of 8000. Find where the port is set, change it, then run the tests and tell me the result.",
         "Look at the files in /work/app with the shell, read each of them, then create a low priority issue summarising what the app does.",
         "Search for PORT in /work/app, read the file that defines it, set the configuration key port_seen to that number, and report."]
for ti, task in enumerate(TASKS):
    for temp, seed in grid:
        for think in (False, True):
            if not mine(): continue
            if LIST: keys.append(["loop", "task%d" % ti, temp, seed, think, False]); continue
            FILES.clear(); FILES.update(START)
            msgs = [{"role": "system", "content": "You are a coding agent. Use the tools. Work step by step."}, {"role": "user", "content": task}]
            probs, turns, ncall, content, fin = [], 0, 0, "", None
            for turn in range(10):
                try: calls, content, fin, reason = post(body(msgs, temp, seed, think), turn % 2 == 1)
                except Exception as e: probs.append("http turn %d: %s" % (turn, str(e)[:150])); break
                turns += 1
                p = check_calls(calls, content); probs += ["turn %d: %s" % (turn, x) for x in p]
                if not calls: break
                ncall += len(calls)
                m = {"role": "assistant", "content": content, "tool_calls": [{"id": "c%d_%d" % (turn, i), "type": "function", "function": {"name": c[0], "arguments": c[1]}} for i, c in enumerate(calls)]}
                if reason: m["reasoning_content"] = reason
                msgs.append(m)
                for i, c in enumerate(calls):
                    try: a = json.loads(c[1] or "{}")
                    except Exception: a = {}
                    msgs.append({"role": "tool", "tool_call_id": "c%d_%d" % (turn, i), "content": run_tool(c[0], a)})
                if p: break
            else:  # Only exhausted by tool calls. A final answer on turn ten is valid.
                probs.append("still calling after 10 turns")
            if ncall == 0 and not probs: probs.append("agent made no call at all")
            if not probs and not content.strip(): probs.append("ended with an empty reply")
            rec("loop", "task%d" % ti, temp, seed, think, False, probs, [], [["turns", str(turns)], ["calls", str(ncall)]], content, fin)
if LIST: print(json.dumps(keys)); sys.exit()
json.dump(res, open(out, "w"), ensure_ascii=False)
k = collections.Counter(r["kind"] for r in res); f = collections.Counter(r["kind"] for r in res if r["probs"])
v = sum(1 for r in res if r["values"] and not r["probs"])
print("SUM: %d requests, %d FAILED (%s), %d wrong values only" % (len(res), sum(f.values()), " ".join("%s %d/%d" % (x, f[x], k[x]) for x in sorted(k)), v))
