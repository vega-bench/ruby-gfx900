"""Opt-in WebSocket smoke for the coordinator's already running local server."""

import os
from pathlib import Path
import subprocess


def run(client):
    root = Path(__file__).resolve().parent.parent
    binary = Path(os.environ.get("RUBY_WS_TEST_BIN", root / "build/bin/g9-responses-ws-test"))
    subprocess.run([str(binary), "--live", str(client.port)], check=True, timeout=90)
