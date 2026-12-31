#!/usr/bin/env python3
"""tests/image.py IMAGE SRCROOT OUTDIR: layer B, what is inside the image. Prints PASS|FAIL check detail lines."""
import os, subprocess, sys

img, root, out = sys.argv[1], sys.argv[2], sys.argv[3]


def say(ok, check, detail=""):
    print(("PASS" if ok else "FAIL"), f"B.{check}", str(detail)[:160], flush=True)


def sh(cmd):
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "sh", img, "-c", cmd], capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout + r.stderr


rc, ls = sh("ls /usr/local/bin; echo ---; ls /usr/local/tune 2>&1")
open(os.path.join(out, "B-ls.txt"), "w").write(ls)
bins, _, tunes = ls.partition("---")
for b in ("g9-server", "g9-gen", "g9-info", "ruby-entrypoint"):
    say(b in bins.split(), f"bin.{b}", "present" if b in bins.split() else "missing")
want = sorted(f for f in os.listdir(os.path.join(root, "tune")) if f.endswith(".tune")) if os.path.isdir(os.path.join(root, "tune")) else []
have = tunes.split()
missing = [f for f in want if f not in have]
say(not missing and len(want) > 0, "tune-tables", f"{len(want) - len(missing)} of {len(want)} from the source tree" + (f"; missing {missing[:3]}" if missing else ""))
for b in ("g9-server", "g9-gen", "g9-info"):   # with no arguments each prints its usage line: the binary starts and its libraries load
    rc, o = sh(f"{b} 2>&1 | head -3")
    say("usage" in o.lower(), f"{b}-starts", o.strip().splitlines()[0][:100] if o.strip() else "no output")
for b in ("ffmpeg", "ffprobe"):   # video input (docs/video.md) decodes through them
    rc, o = sh(f"{b} -version 2>&1 | head -1")
    say(rc == 0 and o.startswith(b + " version"), f"{b}-present", o.strip()[:80] if o.strip() else "missing")
rc, o = sh("ruby --help 2>&1 | head -3")   # model management (docs/models.md)
say(rc == 0 and "pull" in o, "ruby-cli", o.strip().splitlines()[0][:100] if o.strip() else "no output")
rc, o = sh("""set -e
ruby-entrypoint --version
ruby-entrypoint serve --help | grep -q -- --console-port
cd /usr/local/lib/ruby
python3 -B -c 'import ruby_router, ruby_ops; from ruby_kit import console, console_doctor, console_install, console_profiles, playground, monitor, plan224, update'
for asset in index.html app.css app.js gem.svg install.js playground.js profiles.js; do test -s "ruby_kit/web/$asset"; done""")
say(rc == 0 and "Ruby " in o, "console", "router, web assets and CLI present" if rc == 0 else o[:100])
rc, o = sh("ruby-entrypoint 2>&1; echo rc=$?")
say("set MODEL" in o, "entrypoint-no-model", "explains MODEL" if "set MODEL" in o else o[:100])
rc, o = sh('echo "$RUBY_VERSION|$RUBY_COMMIT"; ruby-entrypoint --version')   # what /v1/diag and bug reports name (docker build --build-arg)
ver, _, commit = o.strip().split("\n")[0].partition("|")
say(rc == 0 and ver not in ("", "dev") and commit not in ("", "unknown") and "Ruby " + ver in o, "version", o.strip().replace("\n", " ")[:100])
for cmd in ("ruby-harness", "chat"):   # Ruby-Harness and its alias: installed, starts, explains a missing server
    rc, o = sh(f"{cmd} --version 2>&1; PORT=1 {cmd} -p hi 2>&1")
    say(o.startswith("ruby-harness 2.") and "cannot reach http://127.0.0.1:1" in o, cmd, "starts, explains a missing server" if "cannot reach" in o else o[:100])
r = subprocess.run(["docker", "image", "inspect", img, "--format", "{{index .Config.Labels \"org.opencontainers.image.source\"}}"], capture_output=True, text=True)
say("github.com" in r.stdout, "label-source", r.stdout.strip())
