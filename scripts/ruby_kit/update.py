"""Host-only replacement for explicitly managed, local Docker deployments.

No image pulls, shell evaluation, container deletion or Docker access from the web console.
"""
import copy
import http.client
import json
import os
import re
import secrets
import socket
import time

from .common import KitError

LABEL = "io.ruby.managed"
SOURCE = "org.opencontainers.image.source"
REPO = "https://github.com/G0ldd1/ruby-gfx906"
DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,199}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
# Deployment defaults belong to the new image. Explicit container overrides survive.
VOLATILE = {"RUBY_VERSION", "RUBY_COMMIT"}


class LocalSocket(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect("/var/run/docker.sock")


class Docker:
    def request(self, verb, path, payload=None, missing=False):
        conn = LocalSocket("localhost", timeout=60)
        try:
            data = None if payload is None else json.dumps(payload).encode()
            conn.request(verb, path, data, {"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read((4 << 20) + 1)
            if res.status == 404 and missing:
                return None
            if not 200 <= res.status < 300 or len(raw) > 4 << 20:
                raise KitError("Docker refused the operation (HTTP %d). Check the local container state." % res.status)
            return json.loads(raw) if raw else {}
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise KitError("Cannot confirm local Docker state. Inspect the container before retrying.") from exc
        finally:
            conn.close()

    def inspect(self, name):
        return self.request("GET", "/containers/" + name + "/json", missing=True)

    def image(self, digest):
        if not DIGEST.fullmatch(digest):
            raise KitError("Specify the full local image ID, sha256 followed by 64 lowercase hex digits.")
        info = self.request("GET", "/images/" + digest + "/json")
        if info.get("Id") != digest or (info["Config"].get("Labels") or {}).get(SOURCE) != REPO:
            raise KitError("Expected a local Ruby image. Check its source and immutable image ID.")
        return info["Config"]

    def resolve(self, image):
        """the full ID of a local image given by name; an ID stays as it is"""
        if DIGEST.fullmatch(image):
            return image
        if not IMAGE.fullmatch(image) or ".." in image:
            raise KitError("Name a local image, for example ghcr.io/g0ldd1/ruby-gfx906:latest.")
        info = self.request("GET", "/images/" + image + "/json", missing=True)
        if info is None:
            raise KitError("No local image " + image + ". Get it with docker pull first.")
        return info["Id"]

    def change(self, item, operation):
        self.request("POST", "/containers/" + item + "/" + operation)

    def create(self, name, config):
        return self.request("POST", "/containers/create?name=" + name, config)["Id"]

    def wait(self, ident, port, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            info = self.inspect(ident)
            if not info or not info["State"]["Running"]:
                break
            if info["State"].get("Health", {}).get("Status", "healthy") == "healthy":
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    c.request("GET", "/health")
                    response = c.getresponse()
                    if response.status == 200 and json.loads(response.read(65536)).get("status") == "ok":
                        return
                except (OSError, http.client.HTTPException, ValueError, AttributeError):
                    pass
                finally:
                    c.close()
            time.sleep(1)
        raise KitError("The replacement did not become healthy.")


def managed(current, name):
    if not current or current.get("Name") != "/" + name:
        raise KitError("Use the exact container name.")
    cfg, host = current["Config"], current["HostConfig"]
    labels = cfg.get("Labels") or {}
    ports = host.get("PortBindings") or {}
    binding = ports.get("8080/tcp") or []
    if (labels.get(LABEL) != "1" or any(k.startswith("com.docker.compose.") for k in labels)
            or host.get("AutoRemove") or host.get("Privileged") or host.get("NetworkMode") not in ("bridge", "default")
            or host.get("VolumesFrom") or host.get("Links") or current.get("State", {}).get("Paused")
            or set(ports) != {"8080/tcp"} or len(binding) != 1 or binding[0].get("HostIp") != "127.0.0.1"
            or not str(binding[0].get("HostPort", "")).isdigit() or not 0 < int(binding[0]["HostPort"]) <= 65535
            or any(m.get("Type") != "bind" or m.get("Destination") == "/var/run/docker.sock"
                   for m in current.get("Mounts", []))):
        raise KitError("Automatic replacement requires a managed, persistent bridge container with bind mounts "
                       "and one loopback port for 8080. Recreate other deployments with their original launch settings.")
    return int(binding[0]["HostPort"])


def replacement(old, source, dest, digest):
    before, cfg = source, old["Config"]
    def env(c):
        return dict(item.split("=", 1) for item in c.get("Env") or [] if "=" in item)
    old_env, settings = env(before), env(cfg)
    overrides = [k + "=" + v for k, v in settings.items() if k not in VOLATILE and old_env.get(k) != v]
    if cfg.get("Entrypoint") != source.get("Entrypoint") or dest.get("Entrypoint") != source.get("Entrypoint"):
        raise KitError("Entrypoint changed. Review the deployment manually.")
    # Docker inherits new image defaults for omitted fields.
    values = {k: copy.deepcopy(cfg[k]) for k in ("Cmd", "User", "WorkingDir", "Healthcheck", "StopSignal",
              "StopTimeout", "ExposedPorts", "Tty", "OpenStdin", "StdinOnce", "AttachStdin", "AttachStdout",
              "AttachStderr", "Domainname") if k in cfg and cfg[k] != before.get(k)}
    labels = {k: v for k, v in cfg["Labels"].items() if k == LABEL or (before.get("Labels") or {}).get(k) != v}
    values.update(Image=digest, Labels=labels, Env=overrides, HostConfig=copy.deepcopy(old["HostConfig"]))
    if cfg.get("Hostname") and cfg["Hostname"] != old["Id"][:12]:
        values["Hostname"] = cfg["Hostname"]
    return values


def update(client, name, digest=None, *, rollback=False, apply=False, drained=False, timeout=180):
    if not NAME.fullmatch(name):
        raise KitError("Use a short Docker container name.")
    if apply and not drained:
        raise KitError("Drain the deployment first. Confirm that no client is using it with --drained.")
    old = client.inspect(name)
    port = managed(old, name)
    if not old["State"]["Running"]:
        raise KitError("Expected a running managed container.")
    prior = name + ".previous"
    previous = client.inspect(prior)
    source = client.image(old["Image"])
    if rollback:
        if managed(previous, prior) != port or previous["State"]["Running"]:
            raise KitError("Rollback requires the stopped previous deployment on the same port.")
        digest = previous["Image"]
        client.image(digest)
        config = None
    else:
        if previous:
            raise KitError("A previous deployment already exists. Keep or rename it before another upgrade.")
        if digest == old["Image"]:
            raise KitError("This image is already running.")
        target = client.image(digest)
        config = replacement(old, source, target, digest)
    summary = {"previous": old["Image"], "target": digest, "port": port, "mode": "rollback" if rollback else "update",
               "bind_mounts": len(old.get("Mounts", [])), "changed_defaults": [], "applied": False}
    if config:
        summary["changed_defaults"] = [k for k in ("Cmd", "User", "WorkingDir", "Healthcheck", "StopSignal")
                                       if k not in config and source.get(k) != target.get(k)]
    if not apply:
        return summary
    # a new or changed health check starts nothing differently, and the replacement has to pass it
    if set(summary["changed_defaults"]) - {"Healthcheck"}:
        raise KitError("Image startup defaults changed. Review them and recreate manually.")
    identity = old["Id"]
    if (client.inspect(name) or {}).get("Id") != identity:
        raise KitError("The container changed during preview. Start again.")
    backup = name + ".superseded-" + secrets.token_hex(4) if rollback else prior
    new_id = previous["Id"] if rollback else None
    moved = False
    client.change(identity, "stop?t=30")
    try:
        client.change(identity, "rename?name=" + backup)
        moved = True
        if rollback:
            client.change(new_id, "rename?name=" + name)
        else:
            new_id = client.create(name, config)
        client.change(new_id, "start")
        client.wait(new_id, port, timeout)
    except (KitError, OSError) as error:
        try:
            if new_id:
                failed = client.inspect(new_id)
                if failed and failed["Name"] == "/" + name:
                    if failed["State"]["Running"]:
                        client.change(new_id, "stop?t=30")
                    client.change(new_id, "rename?name=" + (prior if rollback else name + ".failed-" + secrets.token_hex(4)))
            if moved:
                client.change(identity, "rename?name=" + name)
            client.change(identity, "start")
            client.wait(identity, port, timeout)
        except (KitError, OSError) as second:
            raise KitError("Recovery needs manual attention. Inspect the original container by ID " + identity) from second
        raise KitError("Replacement failed. The original deployment was restored and passed its health check.") from error
    return dict(summary, applied=True, retained=backup)


def add(sub, common):
    p = sub.add_parser("update", help="preview an offline local Docker update or rollback on the host")
    p.add_argument("container")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="a local Ruby image: its name, or its ID (sha256:...)")
    group.add_argument("--rollback", action="store_true")
    p.add_argument("--apply", action="store_true", help="replace the managed deployment")
    p.add_argument("--drained", action="store_true", help="confirm traffic is stopped before applying")


def run(a, rb):
    if os.path.exists("/.dockerenv") or not hasattr(socket, "AF_UNIX") or os.environ.get("DOCKER_HOST") not in (None, "", "unix:///var/run/docker.sock"):
        raise KitError("Run this command on the Linux Docker host with its local socket.")
    client = Docker()
    result = update(client, a.container, a.image and client.resolve(a.image), rollback=a.rollback, apply=a.apply, drained=a.drained)
    print(json.dumps(result, indent=2))
    return 0
