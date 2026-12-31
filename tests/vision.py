# vision.py PORT OUT.json: four fixed image requests at temperature 0 (one image; two images with a plural question;
# an image after a long text; an image before a long text). Writes the replies; prints FAIL lines for empty replies or
# replies holding markers. The gate compares OUT.json with the previous release's.
import base64, json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
U = "http://127.0.0.1:%s/v1/chat/completions" % port
D = sys.argv[3]   # folder with the test pictures (tests/img)
im = lambda f: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(D + "/" + f, "rb").read()).decode()}}
txt = lambda t: {"type": "text", "text": t}
long = " ".join(["The committee met again on Tuesday to review the budget for the new library wing, and the minutes record a long discussion."] * 60)
CASES = {
  "one": [im("shapes.png"), txt("What shapes are in this image? One sentence.")],
  "two": [im("shapes.png"), im("chart.png"), txt("Describe each of these two images in one sentence each.")],
  "after-long": [txt(long + "\n\nNow look at this image."), im("chart.png"), txt("What kind of chart is it? One sentence.")],
  "before-long": [im("shapes.png"), txt(long + "\n\nIgnore the text above. What colours are the shapes in the image? One sentence.")],
}
BAD = ["<|", "message|>", "<think>", "</think>", "<tool_call", "</parameter>"]
res = {}
for k, c in CASES.items():
    try:
        b = {"messages": [{"role": "user", "content": c}], "temperature": 0, "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
        a = r["choices"][0]["message"].get("content") or ""
    except Exception as e:
        a = ""; print("FAIL E.%s error %s" % (k, str(e)[:150]))
    res[k] = a
    if not a.strip() or any(x in a for x in BAD): print("FAIL E.%s.reply %r" % (k, a[:100]))
    else: print("PASS E.%s.reply %d characters" % (k, len(a)))
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
