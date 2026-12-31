#!/usr/bin/env python3
"""A stand-in for g9-server, for the router checks in tests/models_test.py (no GPU).

Takes g9-server's arguments; exits 1 like g9-server when the model file is missing. After FAKE_LOAD_S seconds (default
0.5) it serves /health, /v1/models and /v1/chat/completions (streamed: FAKE_CHUNKS chunks, FAKE_CHUNK_S apart). The
reply's content is JSON saying what it was started with: alias, HIP_VISIBLE_DEVICES, G9_SPLIT, ctx, pid.
"""
import http.server
import json
import os
import sys
import time

a = sys.argv[1:]
mode = "chat"
if a[0].startswith("--"):            # no chat model: --embed / --rerank only (g9-rag.h rag_main)
    mode = "embed" if "--embed" in a else "rerank"
    bad = [x for x in a if x.startswith("--") and x not in ("--embed", "--rerank", "--embed-ctx", "--host", "--port",
                                                            "--api-key", "--api-key-file")]
    if bad:
        print("g9-server: %s: with no chat model only --embed, --rerank, --embed-ctx, --host, --port ..." % bad[0], file=sys.stderr)
        sys.exit(1)
    model = a[a.index("--" + mode) + 1]
else:
    model = a[0]


def opt(k, d=None):
    return a[a.index(k) + 1] if k in a else d


port, alias = int(opt("--port", "8080")), opt("--alias", os.path.basename(model))
if not os.path.isfile(model):
    print("g9-server: %s: no such file" % model, file=sys.stderr)
    sys.exit(1)
print("fake g9-server: loading %s (HIP_VISIBLE_DEVICES=%s G9_SPLIT=%s)" % (model, os.environ.get("HIP_VISIBLE_DEVICES"),
      os.environ.get("G9_SPLIT")), file=sys.stderr, flush=True)
time.sleep(float(os.environ.get("FAKE_LOAD_S", "0.5")))
info = {"alias": alias, "hip": os.environ.get("HIP_VISIBLE_DEVICES"), "split": os.environ.get("G9_SPLIT"),
        "ctx": opt("--ctx"), "pid": os.getpid(), "vram_limit": os.environ.get("G9_VRAM_LIMIT_GB"), "mode": mode,
        "embed_ctx": opt("--embed-ctx"), "keyed": sorted(k for k in os.environ if k.startswith("G9_RESPONSES_"))}


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *x):
        pass

    def js(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/health"):
            return self.js({"status": "ok"})
        if self.path == "/v1/models":
            return self.js({"object": "list", "data": [{"id": alias, "object": "model", "n_ctx": int(opt("--ctx", 0)) or 90112}]})
        if self.path == "/props":
            return self.js(info)
        self.js({"error": {"message": "not found"}}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        content = json.dumps(dict(info, got_model=body.get("model"), auth=self.headers.get("Authorization"), path=self.path))
        rag = self.path in ("/v1/embeddings", "/v1/rerank", "/rerank", "/reranking", "/v1/reranking")
        if rag or mode != "chat":
            if not rag or (mode == "embed") != (self.path == "/v1/embeddings"):
                return self.js({"error": {"message": "not enabled", "type": "not_supported_error"}}, 501)
            return self.js({"object": "list", "model": alias, "data": [{"index": 0, "info": json.loads(content)}]})
        if not body.get("stream"):
            return self.js({"id": "x", "object": "chat.completion", "model": alias,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        n, dt = int(os.environ.get("FAKE_CHUNKS", "3")), float(os.environ.get("FAKE_CHUNK_S", "0.05"))
        try:
            for i in range(n):
                d = {"id": "x", "object": "chat.completion.chunk", "model": alias,
                     "choices": [{"index": 0, "delta": {"content": content if i == 0 else " %d" % i}}]}
                s = ("data: %s\n\n" % json.dumps(d)).encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(s), s))
                self.wfile.flush()
                time.sleep(dt)
            s = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(s), s))
        except (BrokenPipeError, ConnectionResetError):
            print("fake g9-server: client hung up", file=sys.stderr, flush=True)


print("g9-server: %s on http://127.0.0.1:%d (fake)" % (alias, port), file=sys.stderr, flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
