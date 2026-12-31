"""Offline Docker adapter tests. Never create a Docker connection."""
import json
from pathlib import Path
import sys
import unittest
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ruby_kit import update as u

OLD = "sha256:" + "a" * 64
NEW = "sha256:" + "b" * 64


class FakeDocker:
    def __init__(self):
        self.host = {"Binds": ["/private:/models"], "NetworkMode":"bridge",
                     "Devices":[{"PathOnHost":"/dev/kfd"}], "GroupAdd":["video"],
                     "PortBindings":{"8080/tcp":[{"HostIp":"127.0.0.1","HostPort":"8022"}]}}
        self.instances = {"old":{"Name":"/ruby","HostConfig":self.host, "State":{"Running":True},
            "Id":"old","Image":OLD, "Mounts":[{"Type":"bind","Destination":"/models"}],
            "Config":{"Env":["RUBY_VERSION=old", "API_KEY=secret-canary","CTX=10240"],"Labels":{u.LABEL:"1"},
                      "Cmd":["serve"],"Entrypoint":["ruby-entrypoint"]}}}
        self.writes = []
        self.bad = set()
        self.target = {"Entrypoint":["ruby-entrypoint"],"Env":["RUBY_VERSION=new"]}

    def image(self, digest):
        return self.target if digest == NEW else {"Entrypoint":["ruby-entrypoint"],"Env":["RUBY_VERSION=old"]}

    def inspect(self, name):
        return deepcopy(self.instances.get(name) or next((v for v in self.instances.values() if v["Name"] == "/" + name), None))

    def change(self, key, action):
        self.writes.append(action)
        if action.startswith("rename"):
            self.instances[key]["Name"] = "/" + action.split("=")[1]
        else:
            self.instances[key]["State"]["Running"] = action == "start"

    def create(self, name, cfg):
        self.writes.append("create")
        self.instances["new"] = {"Name":"/"+name,"State":{"Running":False},"Id":"new","Image":cfg["Image"],
                                 "Config":cfg,"HostConfig":cfg["HostConfig"]}
        return "new"

    def wait(self, key, port, timeout):
        assert port == 8022
        if key in self.bad:
            raise u.KitError("bad health")


class TestUpdates(unittest.TestCase):
    def setUp(self):
        self.client = FakeDocker()

    def test_preview_and_drain(self):
        output = json.dumps(u.update(self.client, "ruby", NEW))
        for private in ("canary", "/private", "API_KEY"):
            self.assertNotIn(private, output)
        with self.assertRaises(u.KitError):
            u.update(self.client, "ruby", NEW, apply=True)
        self.assertFalse(self.client.writes)

    def test_upgrade_rollback(self):
        d = self.client
        u.update(d, "ruby", NEW, apply=True, drained=True)
        cur = d.inspect("ruby")
        self.assertEqual(cur["HostConfig"], d.host)
        self.assertEqual(cur["Config"]["Cmd"], ["serve"])
        self.assertEqual(cur["Config"]["Env"], ["API_KEY=secret-canary","CTX=10240"])
        self.assertEqual(cur["Image"], NEW)
        self.assertFalse(d.inspect("ruby.previous")["State"]["Running"])
        u.update(d, "ruby", rollback=True, apply=True, drained=True)
        self.assertEqual(d.inspect("ruby")["Image"], OLD)
        self.assertTrue(d.inspect("ruby")["State"]["Running"])

    def test_no_replace_unknown_configuration(self):
        for field in ("Privileged", "AutoRemove", "Links"):
            d = FakeDocker()
            d.host[field] = True
            with self.assertRaises(u.KitError):
                u.update(d, "ruby", NEW, apply=True, drained=True)
            self.assertFalse(d.writes)

    def test_changed_entrypoint_and_defaults(self):
        for key in ("Entrypoint","Cmd","User","WorkingDir","StopSignal"):
            d = FakeDocker()
            d.instances["old"]["Config"].pop("Cmd",None)
            d.target[key] = "changed"
            with self.assertRaises(u.KitError):
                u.update(d, "ruby", NEW, apply=True, drained=True)
            self.assertFalse(d.writes)

    def test_image_with_a_new_health_check(self):
        self.client.target["Healthcheck"] = {"Test": ["CMD", "ruby-healthcheck"]}
        self.assertEqual(u.update(self.client, "ruby", NEW)["changed_defaults"], ["Healthcheck"])
        u.update(self.client, "ruby", NEW, apply=True, drained=True)
        self.assertEqual(self.client.inspect("ruby")["Image"], NEW)

    def test_image_by_name(self):
        class Local(u.Docker):
            def request(self, verb, path, payload=None, missing=False):
                return {"Id": NEW} if path == "/images/ghcr.io/g0ldd1/ruby-gfx906:latest/json" else None
        self.assertEqual(Local().resolve("ghcr.io/g0ldd1/ruby-gfx906:latest"), NEW)
        self.assertEqual(Local().resolve(NEW), NEW)
        for bad in ("nothing:here", "../containers/x", "a b", "x?y=1", ""):
            with self.assertRaises(u.KitError):
                Local().resolve(bad)

    def test_failed_health_restores_original(self):
        self.client.bad.add("new")
        with self.assertRaisesRegex(u.KitError, "restored"):
            u.update(self.client, "ruby", NEW, apply=True, drained=True)
        self.assertEqual(self.client.inspect("ruby")["Image"], OLD)
        self.assertTrue(self.client.inspect("ruby")["State"]["Running"])

    def test_failed_recovery_is_not_success(self):
        self.client.bad.update(["old","new"])
        with self.assertRaisesRegex(u.KitError, "manual attention"):
            u.update(self.client, "ruby", NEW, apply=True, drained=True)


if __name__ == "__main__":
    unittest.main()
