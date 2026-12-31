"""Admin console installer. Registry changes take effect at the next router startup."""

import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib import parse, request

import ruby

from . import gguf, library
from .common import KitError, NAME, clean, write_file

MAX_SCAN = 10000
CHUNK = 1 << 20
STATE_LOCK = threading.Lock()
GGUF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]*\.gguf\Z", re.I)
COMPAT_ERRORS = (
    KitError,
    gguf.GGUFError,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    OverflowError,
    IndexError,
    RuntimeError,
    AttributeError,
    HTTPException,
)


class InstallError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.payload = {"error": {"code": code, "message": message}}


def fail(status, code, message):
    raise InstallError(status, code, message)


def bad_request():
    fail(400, "invalid_install_request", "Check the model selection and installation options.")


def unsafe():
    fail(
        409,
        "unsafe_file",
        "A model or registry path is linked, inaccessible or uses an unsupported file type.",
    )


def info(path, *, directory=False, missing=False):
    try:
        st = path.lstat()
    except FileNotFoundError:
        if missing:
            return None
        raise
    mode = stat.S_ISDIR if directory else stat.S_ISREG
    if not mode(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        unsafe()
    if not directory and st.st_nlink != 1:
        unsafe()
    return st


def directory(path):
    for part in (*reversed(path.parents), path):
        info(part, directory=True)
    return path


def locations(server):
    root = Path(os.path.abspath(server.router.mdir))
    registry = Path(os.path.abspath(server.router.registry_path))
    if server.source == "simulation":
        demo = getattr(server, "install_demo_dir", None)
        if not demo or Path(os.path.abspath(demo)) != root or registry.parent != root:
            fail(403, "simulation_read_only", "Local registration needs a disposable demo model folder.")
    directory(root)
    directory(registry.parent)
    info(registry, missing=True)
    return root, registry


def load_registry(path):
    if info(path, missing=True) is None:
        return {"version": 1, "models": {}, "verified": {}}
    with path.open(encoding="utf-8") as stream:
        registry = json.load(stream)
    for key in ("models", "verified"):
        if not isinstance(registry.setdefault(key, {}), dict):
            raise ValueError("Invalid registry structure")
    registry.setdefault("version", 1)
    return registry


def paths_in_use(root, registry):
    files = set()
    for entry in registry["models"].values():
        file = entry.get("file")
        if isinstance(file, str):
            files.add(os.path.normcase(os.path.realpath(root / file)))
    return files


def check_name(server, registry, name):
    with server.router.cond:
        live = tuple(server.router.alias) + tuple(server.router.backends)
    if name.lower() in {item.lower() for item in (*registry["models"], *live)}:
        fail(409, "model_exists", "That model ID is already in use. Choose another ID.")


def local_items(root, registry):
    used = paths_in_use(root, registry)
    items, checked, limited, depth_limited = {}, 0, False, False
    pending = [(root, 0)]
    while pending and not limited:
        parent, depth = pending.pop()
        directory(parent)
        with os.scandir(parent) as entries:
            for item in entries:
                checked += 1
                if checked > MAX_SCAN:
                    limited = True
                    break
                if item.name.startswith("."):
                    continue
                path = parent / item.name
                try:
                    if item.is_dir(follow_symlinks=False):
                        if depth < 4:
                            info(path, directory=True)
                            pending.append((path, depth + 1))
                        else:
                            depth_limited = True
                        continue
                    filename = item.name.lower()
                    if not filename.endswith(".gguf") or filename.startswith(("mtp-", "mmproj")):
                        continue
                    shard = gguf.PART.search(filename)
                    if shard and int(shard[1]) != 1:
                        continue
                    st = info(path)
                    if os.path.normcase(os.fspath(path)) in used:
                        continue
                    with path.open("rb") as stream:
                        if stream.read(4) != b"GGUF":
                            continue
                    label = path.relative_to(root).as_posix()
                    token = hashlib.sha256(os.fsencode(label)).hexdigest()
                    items[token] = (path, {"id": token, "file": clean(label), "bytes": st.st_size})
                    if len(items) >= 250:
                        limited = True
                        break
                except (InstallError, OSError):
                    continue
    return items, limited or depth_limited


def check_shards(path):
    """Check file types before the CLI GGUF reader follows split names."""
    if info(path, missing=True) is None:
        return
    header = gguf.File(os.fspath(path))
    count = header.meta.get("split.count", 1)
    shard = gguf.PART.search(path.name)
    if type(count) is int and 1 < count <= gguf.MAX_PARTS and shard and int(shard[2]) == count:
        for part in range(2, count + 1):
            info(path.with_name(f"{path.name[: shard.start()]}-{part:05d}-of-{count:05d}.gguf"), missing=True)


def check_heads(parent):
    with os.scandir(parent) as entries:
        for index, item in enumerate(entries):
            if index >= MAX_SCAN:
                fail(422, "folder_limit", "The model folder has too many entries to check its companions.")
            if item.name.startswith("mtp-") and item.name.endswith(".gguf"):
                path = parent / item.name
                info(path)
                # A malformed optional head would be ignored by the CLI as well.
                try:
                    check_shards(path)
                except gguf.GGUFError:
                    continue


def register(server, body):
    if set(body) != {"action", "id", "name", "kind"}:
        bad_request()
    token, name, kind = (body[k] for k in ("id", "name", "kind"))
    if (
        not isinstance(token, str)
        or not re.fullmatch(r"[a-f0-9]{64}", token)
        or not isinstance(name, str)
        or not NAME.fullmatch(name)
        or kind not in (None, "embed", "rerank")
    ):
        bad_request()
    if not server.management_lock.acquire(blocking=False):
        fail(409, "busy", "Another management operation is in progress.")
    try:
        root, registry_path = locations(server)
        registry = load_registry(registry_path)
        check_name(server, registry, name)
        item = local_items(root, registry)[0].get(token)
        if item is None:
            fail(404, "local_model_missing", "Scan again and select an available local GGUF.")
        path = item[0]
        directory(path.parent)
        check_shards(path)
        check_heads(path.parent)
        _, _, catalog = library.matching_catalog(ruby, os.fspath(path))
        for file in library.companion_paths(os.fspath(path), {}, catalog, ruby, os.fspath(root)).values():
            companion = Path(file)
            if companion.parent != path.parent or not GGUF_NAME.fullmatch(companion.name):
                unsafe()
            check_shards(companion)
        args = SimpleNamespace(
            name=name, model=os.fspath(path), kind=kind, mmproj=None, mtp_head=None, lookup=None,
            no_vision=False, no_mtp_head=False, yes=False
        )
        library.register(args, ruby, os.fspath(root), registry, os.fspath(registry_path))
    except COMPAT_ERRORS:
        fail(
            422,
            "registration_failed",
            "Registration failed. Check the GGUF, its companions and the selected model type on the host.",
        )
    finally:
        server.management_lock.release()
    return 201, {"model": name, "restart_required": True}


def catalog():
    return [
        {
            "id": key,
            "title": item["title"],
            "quants": list(item["quants"]),
            "vision": bool(item.get("mmproj")),
            "mtp": bool(item.get("mtp_head") and not item["mtp_head"].get("placeholder")),
        }
        for key, item in ruby.load_manifest()["models"].items()
    ]


def plan(server, body):
    model, quant, name, vision, mtp = (body[k] for k in ("model", "quant", "name", "vision", "mtp"))
    if (
        not isinstance(name, str)
        or not NAME.fullmatch(name)
        or not isinstance(model, str)
        or not isinstance(quant, str)
        or type(vision) is not bool
        or type(mtp) is not bool
    ):
        bad_request()
    manifest = ruby.load_manifest()
    if model not in manifest["models"] or quant not in manifest["models"][model]["quants"]:
        bad_request()
    # The router already knows its cards. Preview never probes or contacts a service.
    cards = server.router.cards
    try:
        selection = ruby.plan_pull(manifest, model, cards, quant=quant, vision=vision, mtp_head=mtp)
    except ValueError:
        fail(422, "catalog_fit", "This catalog quant has no matching plan for the router's configured cards.")
    files = selection["files"]
    seen = set()
    for file in files:
        filename = file["name"]
        if (
            not GGUF_NAME.fullmatch(filename)
            or filename.lower() in seen
            or not re.fullmatch(r"[a-fA-F0-9]{64}", file["sha256"])
            or type(file["size"]) is not int
            or file["size"] <= 0
        ):
            fail(422, "catalog_file", "The selected catalog entry has an unsupported file description.")
        seen.add(filename.lower())
    return selection


def examine(root, files):
    rows = []
    for file in files:
        st = info(root / file["name"], missing=True)
        status = "missing" if st is None else "present" if st.st_size == file["size"] else "conflict"
        rows.append({"file": file["name"], "bytes": file["size"], "status": status})
    return rows


def state(server):
    # Initialized lazily, including for the disposable fixture.
    if not hasattr(server, "_install_state"):
        server._install_state = SimpleNamespace(previews={}, job=None)
    return server._install_state


def preview(server, body):
    if set(body) != {"action", "model", "quant", "name", "vision", "mtp"}:
        bad_request()
    selection = plan(server, body)
    root, registry_path = locations(server)
    check_name(server, load_registry(registry_path), body["name"])
    rows = examine(root, selection["files"])
    total = sum(row["bytes"] for row in rows if row["status"] == "missing")
    enabled = server.source == "router" and not any(row["status"] == "conflict" for row in rows)
    ticket = None
    if enabled:
        ticket = secrets.token_urlsafe(24)
        with STATE_LOCK:
            previews = state(server).previews
            if len(previews) >= 16:
                del previews[next(iter(previews))]
            previews[ticket] = (time.monotonic() + 300, selection, body["name"], rows)
    return 200, {"ticket": ticket, "files": rows, "download_bytes": total}


class CatalogRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_url(url):
    parsed = parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.port not in (None, 443)
        or not re.fullmatch(
            r"huggingface\.co|cdn-lfs(?:-[a-z0-9-]+)?\.(?:hf|huggingface)\.co|cas-bridge\.xethub\.hf\.co",
            parsed.hostname or "",
        )
    ):
        fail(502, "catalog_destination", "The catalog server redirected to an unsupported download host.")


def fetch(file, staged, progress):
    # Explicitly pinned to the public catalog host. No request or CLI endpoint overrides.
    repo, rev = file["repo"], file["revision"]
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch(r"[a-fA-F0-9]{40,64}", rev)
        or any(part in ("", ".", "..") for part in file["path"].split("/"))
    ):
        fail(422, "catalog_source", "The catalog file needs a pinned download source.")
    url = "https://huggingface.co/" + repo + "/resolve/" + rev + "/" + parse.quote(file["path"])
    opener = request.build_opener(request.ProxyHandler({}), CatalogRedirect())
    digest, size = hashlib.sha256(), 0
    with opener.open(url, timeout=30) as stream, staged.open("xb") as out:
        while chunk := stream.read(CHUNK):
            size += len(chunk)
            if size > file["size"]:
                break
            out.write(chunk)
            digest.update(chunk)
            progress(size)
        if size != file["size"] or digest.hexdigest() != file["sha256"]:
            fail(422, "verification_failed", "A catalog file did not match its expected size and checksum.")
        out.flush()
        os.fsync(out.fileno())


def fingerprint(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def verify(path, file):
    before = info(path)
    if before.st_size != file["size"] or ruby.sha256_file(os.fspath(path)) != file["sha256"]:
        fail(409, "file_conflict", "An existing file differs from the catalog. Check it on the host.")
    if fingerprint(info(path)) != fingerprint(before):
        fail(409, "file_changed", "A model file changed during verification. Preview and try again.")
    return fingerprint(before)


def update(job, **fields):
    with STATE_LOCK:
        job.update(fields)


def install(server, job, selection, name, expected):
    try:
        root, registry_path = locations(server)
        check_name(server, load_registry(registry_path), name)
        files = selection["files"]
        if examine(root, files) != expected:
            fail(409, "file_changed", "The model folder changed after preview. Preview and try again.")
        remaining = job["download_bytes"]
        if remaining and shutil.disk_usage(root).free < remaining + 10**9:
            fail(409, "disk_space", "There is insufficient free space for the download and a 1 GB reserve.")
        staged, verified, done = {}, {}, 0
        with tempfile.TemporaryDirectory(prefix=".ruby-install-", dir=root) as work:
            for file, row in zip(files, expected):
                filename = file["name"]
                update(job, file=filename, stage="downloading" if row["status"] == "missing" else "verifying")
                if row["status"] == "missing":
                    temp = Path(work) / filename
                    fetch(file, temp, lambda count: update(job, received_bytes=done + count))
                    staged[filename] = temp
                    done += file["size"]
                else:
                    verified[filename] = verify(root / filename, file)
                update(job, files_done=len(staged) + len(verified))
            update(job, stage="registering", file=None)
            with server.management_lock, ruby.registry_lock(registry_path):     # the commands write this file too
                directory(root)
                directory(registry_path.parent)
                registry = load_registry(registry_path)
                check_name(server, registry, name)
                check_heads(root)
                for file in files:
                    filename = file["name"]
                    dest = root / filename
                    current = info(dest, missing=True)
                    if (filename in staged and current is not None) or (
                        filename in verified
                        and (current is None or fingerprint(current) != verified[filename])
                    ):
                        fail(
                            409,
                            "file_changed",
                            "A model file changed during installation. Preview and try again.",
                        )
                for filename, temp in staged.items():
                    try:
                        os.link(temp, root / filename)
                    except FileExistsError:
                        fail(
                            409, "file_changed", "A file appeared during installation. Preview and try again."
                        )
                    temp.unlink()
                for file in files:
                    st = info(root / file["name"])
                    registry["verified"][file["name"]] = {
                        "size": st.st_size,
                        "mtime": int(st.st_mtime),
                        "sha256": file["sha256"],
                    }
                entry = ruby.registry_entry(selection)
                registry["models"][name] = entry
                write_file(
                    os.fspath(registry_path), json.dumps(registry, indent=2, allow_nan=False) + "\n", 0o644
                )
        update(job, stage="complete", file=None, restart_required=True)
    except InstallError as error:
        update(job, stage="failed", file=None, **error.payload)
    except COMPAT_ERRORS:
        update(
            job,
            stage="failed",
            file=None,
            error={
                "code": "install_failed",
                "message": "Installation failed. Check free space, file permissions and catalog connectivity on the host.",
            },
        )


def start_download(server, body):
    if server.source != "router":
        fail(403, "simulation_offline", "Catalog downloads are disabled in simulation.")
    if (
        set(body) != {"action", "ticket", "confirm"}
        or body["confirm"] is not True
        or not isinstance(body["ticket"], str)
    ):
        bad_request()
    with STATE_LOCK:
        current = state(server)
        if current.job and current.job["stage"] not in ("complete", "failed"):
            fail(409, "busy", "A catalog installation is already in progress.")
        choice = current.previews.pop(body["ticket"], None)
        if choice is None or choice[0] < time.monotonic():
            fail(409, "expired_preview", "Preview this selection again before confirming.")
        _, selection, name, rows = choice
        job = {
            "stage": "preparing",
            "model": name,
            "file": None,
            "received_bytes": 0,
            "files_done": 0,
            "files_total": len(rows),
            "download_bytes": sum(row["bytes"] for row in rows if row["status"] == "missing"),
        }
        current.job = job
        thread = threading.Thread(target=install, args=(server, job, selection, name, rows), daemon=True)
        try:
            thread.start()
        except RuntimeError:
            current.job = None
            raise
        return 202, {"job": dict(job)}


def handle(server, body):
    """Dispatch one authenticated, same-origin admin POST."""
    try:
        if not isinstance(body, dict):
            bad_request()
        action = body.get("action")
        if action == "register":
            return register(server, body)
        if action == "preview":
            return preview(server, body)
        if action == "download":
            return start_download(server, body)
        if set(body) == {"action"}:
            if action == "catalog":
                return 200, {"models": catalog(), "offline": server.source != "router"}
            if action == "discover":
                root, registry = locations(server)
                items, limited = local_items(root, load_registry(registry))
                return 200, {
                    "files": sorted((row for _, row in items.values()), key=lambda row: row["file"]),
                    "limited": limited,
                }
            if action == "status":
                with STATE_LOCK:
                    job = state(server).job
                    return 200, {"job": dict(job) if job else None}
        bad_request()
    except InstallError as error:
        return error.status, error.payload
    except COMPAT_ERRORS:
        return 422, {
            "error": {
                "code": "install_unavailable",
                "message": "The model folder, registry or catalog could not be read on the host.",
            }
        }
