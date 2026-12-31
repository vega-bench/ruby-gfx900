#!/usr/bin/env python3
"""Six single-chat requests at temperature 0 on a g9-server: code, file rewrite, tool call, JSON, prose, maths with thinking.

  bench/bench6.py URL LABEL OUT.json [API_KEY_FILE]

One warm-up request, then two passes of the six requests; only the second pass counts. Speed is the server's own decode
rate (timings.predicted_per_second); the total is the second pass's tokens over its decode time. Each reply's SHA-256 is
printed so that two builds can be compared; "reply" is the same without the ids the server makes up for tool calls. The prompts are in French, as run for the Qwen4 "server bench, 6 tasks"
figures (g9-server --ctx 147456 --chat-resume 8192 --sys-checkpoint, UD-Q5_K_XL + MTP head)."""
import glob, hashlib, json, sys, time, urllib.request

base, label, out = sys.argv[1], sys.argv[2], sys.argv[3]
KEY = open(sys.argv[4]).read().strip() if len(sys.argv) > 4 else ""

def src_file():  # first 170 lines of a stdlib file, for the rewrite task
    for pat in ("/usr/lib/python3*/colorsys.py", "/usr/lib/python3*/textwrap.py"):
        f = sorted(glob.glob(pat))
        if f:
            return "\n".join(open(f[0], errors="ignore").read().splitlines()[:170])
    return ""

TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Écrit un fichier sur le disque (contenu complet).",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]}}}]

# (name, prompt, max_tokens, thinking, tools); the prompts are in French, as run
TESTS = [
    ("code", "Écris en Python un module complet de cache LRU thread-safe avec expiration (TTL) par entrée, "
             "avec docstrings, puis des tests unittest qui couvrent l'expiration et l'éviction.", 900, False, None),
    ("rewrite", "Voici un fichier Python. Réécris-le en entier, à l'identique, en ajoutant seulement des annotations "
                "de type à toutes les fonctions. Renvoie uniquement le fichier complet.\n\n```python\n" + src_file() + "\n```", 1800, False, None),
    ("tool", "Crée le fichier src/config.lua : un module Lua qui lit un fichier de configuration INI "
             "(sections, clés, valeurs, commentaires ; et ;) et renvoie une table. Utilise l'outil write_file.", 1000, False, TOOLS),
    ("json", "Génère un tableau JSON de 15 produits fictifs de quincaillerie avec les champs id, nom, prix, "
             "categorie, stock et fournisseur. Réponds uniquement avec le JSON.", 900, False, None),
    ("prose", "Explique en français, en six paragraphes, comment fonctionne le décodage spéculatif dans les "
              "grands modèles de langage et pourquoi il ne change pas les réponses.", 700, False, None),
    ("maths", "Combien de nombres entiers entre 1 et 10 000 sont divisibles par 3 ou par 5 mais pas par 7 ? "
              "Donne le raisonnement puis le résultat.", 2500, True, None),
]

def ask(prompt, n, think, tools):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "stream": False}
    if not think:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        body["tools"] = tools
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - t0
    m = r["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "") + "\n" + json.dumps(m.get("tool_calls") or [], ensure_ascii=False)
    calls = [{k: v for k, v in c.items() if k != "id"} for c in m.get("tool_calls") or []]   # the server makes the ids up
    same = json.dumps([m.get("reasoning_content") or "", m.get("content") or "", calls], ensure_ascii=False)
    return r.get("timings") or {}, r.get("usage") or {}, txt, same, wall

ask("Bonjour", 8, False, None)  # warm-up
res = {}
for rep in (1, 2):
    for name, p, n, think, tools in TESTS:
        tm, us, txt, same, wall = ask(p, n, think, tools)
        tps = tm.get("predicted_per_second") or 0
        k = f"{name}#{rep}"
        res[k] = {"tps": tps, "n": tm.get("predicted_n") or us.get("completion_tokens"), "wall": wall,
                  "sha": hashlib.sha256(txt.encode()).hexdigest()[:16],
                  "reply": hashlib.sha256(same.encode()).hexdigest()[:16], "timings": tm}
        extra = ""
        if tm.get("draft_n"):
            extra = f" | drafts accepted {100 * (tm.get('draft_n_accepted') or 0) / tm['draft_n']:.0f}%"
        print(f"{label:8} {k:10} {res[k]['n']:>5} tokens | {tps:6.1f} t/s | {wall:5.1f} s | sha {res[k]['sha']} | reply {res[k]['reply']}{extra}", flush=True)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
p2 = [v for k, v in res.items() if k.endswith("#2")]  # second pass only
print(f"{label}: total {sum(v['n'] for v in p2) / sum(v['n'] / v['tps'] for v in p2):.1f} t/s")
