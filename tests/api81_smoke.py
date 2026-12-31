"""One loopback server, one client per suite. No startup, shell, tool execution or redirects."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import runpy


class Client:
    def __init__(self, port, key=""):
        if not 1 <= port <= 65535:
            raise ValueError("bad loopback port")
        self.port = port
        self.key = key
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)

    def request(self, method, path, body=None, headers=None):
        if not path.startswith("/") or path.startswith("//") or "://" in path:
            raise ValueError("local paths only")
        h = {"Content-Type": "application/json"} if body is not None else {}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        h.update(headers or {})
        self.conn.request(method, path, None if body is None else json.dumps(body), h)
        with self.conn.getresponse() as response:
            data = response.read()
            return response.status, json.loads(data) if data else None

    def expect(self, method, path, body=None, status=200, headers=None):
        code, value = self.request(method, path, body, headers)
        if code != status:
            raise AssertionError(f"{method} expected HTTP {status}, got {code}")
        return value


def codex(client):
    path = "/v1/responses/input_tokens"
    body = {"model": "ruby", "store": False, "instructions": "Use concise replies.",
            "input": [{"role": "user", "content": "Start."},
                      {"role": "developer", "content": "Review changes."},
                      {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch",
                       "input": "*** Begin Patch\n*** Add File: fixture.txt\n+hello\n*** End Patch\n"},
                      {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"},
                      {"role": "user", "content": "Summarize."}],
            "tools": [{"type": "custom", "name": "apply_patch"}]}
    if client.key:
        client.expect("POST", path, body, 401, {"Authorization": "Bearer invalid-fixture"})
    count = client.expect("POST", path, body)
    if count.get("object") != "response.input_tokens" or count["input_tokens"] <= 0:
        raise AssertionError("missing token count")
    client.expect("POST", path, dict(body, tools=body["tools"]*2), status=400)
    # A named function must not be silently redirected to a freeform tool.
    choice = {"type": "function", "name": "apply_patch"}
    client.expect("POST", path, dict(body, tool_choice=choice), status=400)


def select(features):
    selected = {}
    for slug in features.split(","):
        if not re.fullmatch("[a-z][a-z0-9_]*", slug) or slug in selected:
            raise ValueError("invalid or duplicate API feature")
        if slug == "codex":
            selected[slug] = codex
        else:
            file = Path(__file__).with_name("api81_" + slug + "_smoke.py")
            if not file.is_file() or file.is_symlink():
                raise ValueError(f"missing smoke module for {slug}")
            selected[slug] = runpy.run_path(str(file))["run"]
    return selected


def suite(port, features):
    selected = select(features)
    client = Client(port, os.getenv("RUBY_API_KEY", ""))
    failures = []
    try:
        for slug, run in selected.items():
            try:
                if run(client) is False:
                    raise AssertionError("returned false")
            except Exception as exc:
                failures.append(f"{slug} ({type(exc).__name__})")
                client.conn.close()
        if failures:
            raise AssertionError("failed modules " + ", ".join(failures))
        return ",".join(selected)
    finally:
        client.conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--features", default="codex")
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.dry_run:
        print("Selected", ",".join(select(opts.features)))
    else:
        print("PASS", suite(opts.port, opts.features))
