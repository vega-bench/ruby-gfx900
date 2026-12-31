"""The 2.2.4 audit's findings in the commands, planner, router and harness. CPU only: no model, download or device."""
import contextlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "harness")]
import kit_test as kit  # noqa: E402
import ruby  # noqa: E402
import ruby_router as rr  # noqa: E402
from ruby_harness import attach, core, providers, rag  # noqa: E402
from ruby_kit import common, configure, fit, planner  # noqa: E402


def add_many(registry, who):
    for i in range(25):
        ruby.update_registry(registry, lambda reg: reg["models"].update({"%s-%d" % (who, i): {"file": "x.gguf"}}))


class Offline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_", "ROCR_", "HIP_", "CUDA_"))}
        self.enterContext(patch.dict(os.environ, clean, clear=True))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("no child processes")))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("no network")))


class Registry(Offline):
    def setUp(self):
        super().setUp()
        self.registry = self.tmp / "models.json"
        self.common = ["--models-dir", str(self.tmp), "--registry", str(self.registry), "--vram", "32"]
        (self.tmp / "mine.gguf").write_bytes(b"placeholder")

    def names(self):
        return set(ruby.load_registry(str(self.registry))["models"])

    def test_pull_keeps_what_other_commands_did_meanwhile(self):
        self.assertEqual(kit.call("add", "gone", "mine.gguf", *self.common)[0], 0)

        def slow_download(f, dest, *_, **__):
            for command in (("add", "personal", "mine.gguf"), ("remove", "gone")):
                if command[1] not in self.names() or command[0] == "remove":
                    self.assertEqual(kit.call(*command, *self.common)[0], 0)
            Path(dest).write_bytes(b"fixture")
            return f["sha256"]
        with patch.object(ruby, "download", side_effect=slow_download) as download:
            code, text = kit.call("pull", "qwen3-embedding", *self.common)
        self.assertEqual((code, download.called), (0, True), text)
        self.assertEqual(self.names(), {"qwen3-embedding", "personal"})

    def test_configure_save_keeps_other_entries_and_refuses_a_stale_answer(self):
        path = kit.write_gguf(str(self.tmp / "dense.gguf"), *kit.dense())

        def answer(add, name):
            def ask(*_):
                self.assertEqual(kit.call("add", name, "mine.gguf", *add)[0], 0)
                return True
            return ask
        self.assertEqual(kit.call("configure", path, *self.common, "--save", "one")[0], 0)
        with patch.object(configure, "confirm", answer(self.common, "other")):
            self.assertEqual(kit.call("configure", path, *self.common, "--save", "one")[0], 0)
        self.assertEqual(self.names(), {"one", "other"})
        with patch.object(configure, "confirm", answer(self.common, "one")):
            code, text = kit.call("configure", path, *self.common, "--save", "one")
        self.assertNotEqual(code, 0, text)
        self.assertEqual(ruby.load_registry(str(self.registry))["models"]["one"]["source"], "added")

    def test_two_processes_lose_nothing(self):
        spawn = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
        jobs = [spawn.Process(target=add_many, args=(str(self.registry), who)) for who in ("a", "b", "c")]
        with patch.dict(os.environ):
            for job in jobs:
                job.start()
            for job in jobs:
                job.join(60)
        self.assertEqual([job.exitcode for job in jobs], [0, 0, 0])
        self.assertEqual(len(self.names()), 75)

    def test_a_failed_write_leaves_the_old_file(self):
        ruby.update_registry(str(self.registry), lambda reg: reg["models"].update(a={"file": "x"}))
        before = self.registry.read_bytes()
        with self.assertRaises(TypeError):
            ruby.update_registry(str(self.registry), lambda reg: reg["models"].update(b={"file": object()}))
        self.assertEqual(self.registry.read_bytes(), before)
        self.assertEqual({p.name for p in self.tmp.iterdir()}, {"models.json", "models.json.lock", "mine.gguf"})


class Planner(Offline):
    def command(self, *args):
        path = kit.write_gguf(str(self.tmp / "dense.gguf"), *kit.dense())
        return kit.call("configure", path, "--vram", "32", "--models-dir", str(self.tmp),
                        "--registry", str(self.tmp / "registry.json"), *args)

    def test_context_limits(self):
        for value in ("-1", "1", "4095", str((1 << 22) + 1)):
            for extra in ((), ("--preset", "chat")):
                code, text = self.command("--ctx", value, "--save", "bad", *extra)
                self.assertNotEqual(code, 0, (value, extra, text))
                self.assertFalse((self.tmp / "registry.json").exists(), value)
        self.assertEqual(self.command("--ctx", "4096")[0], 0)
        automatic, text = self.command("--ctx", "0")
        self.assertEqual((automatic, text), self.command())
        self.assertEqual(self.command("--ctx", "0", "--preset", "chat"), self.command("--preset", "chat"))

    def test_a_full_card_is_not_an_empty_one(self):      # fixed in a59ca09c
        for used, want in ((16 << 30, 0), (0, None)):
            card = {"index": 0, "vram": 16 << 30}
            with patch.object(configure, "card_live", return_value={"used": used, "total": 16 << 30}):
                configure.cards_now([card], True)
            self.assertEqual(planner.free(card), (16 << 30) - int(0.2 * common.GB) if want is None else want)

    def test_tensor_split_counts_each_card(self):
        path = kit.write_gguf(str(self.tmp / "t.gguf"), *kit.dense(gdn="Q4_K"))
        loaded = planner.Loaded(path)
        whole = fit.plan(loaded.m, loaded.c, "q8_0", 1, True)
        first, second = fit.tensor_plans(loaded.m, loaded.c, "q8_0", 1, True)
        self.assertLess(first.weights, 0.6 * whole.weights)
        head = next(fit.mat_bytes(t) for t in loaded.m.tensors if t.name == "output.weight")
        self.assertEqual(first.weights - second.weights, head)
        self.assertEqual(first.per_token - first.per_token_all, second.per_token - second.per_token_all)
        self.assertEqual(2 * first.per_token, whole.per_token)
        self.assertGreater(first.max_ctx(int(16e9)), whole.max_ctx(int(16e9)))    # a pair of 16 GB cards holds what one cannot
        code, text = kit.call("configure", path, "--vram", "16,16", "--layout", "tensor", "--ctx", "65536", "--slots", "1",
                              "--models-dir", str(self.tmp), "--registry", str(self.tmp / "registry.json"))
        self.assertEqual(code, 0, text)

    def test_host_kv_needs_the_sparse_attention(self):
        path = kit.write_gguf(str(self.tmp / "q4.gguf"), *kit.moe("IQ2_S"))
        self.assertEqual(planner.Loaded(path).c.qsa_from, 2052)

    def test_projector_with_no_vision(self):             # fixed in 8641505f
        code, text = self.command("--mmproj", "projector.gguf", "--no-vision")
        self.assertIn(code, (0, 1, 2), text)
        self.assertNotIn("Traceback", text)


class RouterSelection(Offline):
    def router(self, *names):
        def entry(file):
            return {"file": file, "ctx": 4096, "title": "Shared", "vram": {"weights_gb": 11, "buffers_gb": 1, "kv_kib": 64}}
        cards = [{"index": 0, "label": "stub", "vram": 16 * ruby.GB}]
        with patch.object(rr.Router, "_free_port", side_effect=lambda p: p):
            return rr.Router({"models": {n: entry("%d.gguf" % i) for i, n in enumerate(names)}}, str(self.tmp), cards, "stub", str(self.tmp))

    def test_names_that_differ_in_case(self):
        for names in (("MyModel", "mymodel"), ("mymodel", "MyModel")):
            r = self.router(*names)
            for name in names:
                self.assertEqual((r.resolve(name), r.resolve(name + ":latest")), (name, name))
            self.assertIsNone(r.resolve("MYMODEL"))
        r = self.router("MyModel", "other")
        self.assertEqual([r.resolve(n) for n in ("mymodel", "MYMODEL:latest", "shared", "OTHER", "1.gguf", "none")],
                         ["MyModel", "MyModel", "MyModel", "other", "other", None])

    def test_load_and_unload_name_a_model(self):
        for path in ("/ruby/load", "/ruby/unload"):
            for body, want in ((b"", 400), (b"{}", 400), (b'{"model": null}', 400), (b'{"model": ""}', 400), (b'{"model": " "}', 400),
                               (b'{"model": 3}', 400), (b"[]", 400), (b'{"model": "none"}', 404), (b'{"model": "MyModel"}', 200)):
                h = object.__new__(rr.Handler)
                h.path, h.router, h.models_admin_enabled, h.console_enabled = path, self.router("MyModel"), False, False
                h.accept_body, h.read_body = lambda: True, lambda body=body: body
                h.send_json = h.error = lambda status, *_: status
                h.operational_error = lambda error: error.status
                h.router.unload, h.router.release = Mock(return_value=True), Mock()
                h.router.acquire = Mock(return_value=h.router.backends["MyModel"])
                with self.subTest(path=path, body=body):
                    self.assertEqual(h.do_POST(), want)
                    self.assertEqual(h.router.unload.call_count + h.router.acquire.call_count, int(want == 200))

    def clocked(self, r, on_wait):
        now = [0.0]

        def wait(seconds):
            now[0] += seconds
            self.assertLess(now[0], 2000, "unbounded wait")
            on_wait(now[0])
        clock = Mock(time=lambda: now[0], monotonic=lambda: now[0], sleep=lambda s: None)
        self.enterContext(patch.object(rr, "time", clock))
        self.enterContext(patch.object(r.cond, "wait", wait))
        return now

    def test_the_queue_limit_does_not_include_a_load_that_never_began(self):
        r = self.router("busy", "wanted")
        b = r.backends["busy"]
        b.cards, b.state, b.need, b.inflight, b.proc = [0], "ready", 12.6, 1, Mock(poll=Mock(return_value=None))
        r.queue_timeout, r.load_timeout = 1, 900
        now = self.clocked(r, lambda _: None)
        with self.assertRaises(rr.ruby_ops.RequestError):
            r.acquire("wanted")
        self.assertLessEqual(now[0], 1.01)

    def test_a_slow_load_another_client_started_is_waited_for(self):
        r = self.router("wanted")
        b = r.backends["wanted"]
        b.state, r.busy, b.proc = "loading", True, Mock(poll=Mock(return_value=None))
        r.queue_timeout, r.load_timeout = 1, 900

        def loaded(now):
            if 800 <= now < 900:
                b.state, r.busy = "ready", False
        now = self.clocked(r, loaded)
        self.assertIs(r.acquire("wanted"), b)
        self.assertGreaterEqual(now[0], 800)
        b.state, r.busy = "loading", True
        now[0] = 900.0
        r.load_timeout = 5
        with self.assertRaises(rr.ruby_ops.RequestError):
            r.acquire("wanted")
        self.assertLessEqual(now[0], 906.01)

    def test_one_pause_for_several_unloads(self):
        r = self.router("a", "b", "wanted")
        with patch.object(rr.time, "sleep") as sleep, patch.object(r, "_kill"):
            r._stop(r.backends["a"], settle=False)
            r._stop(r.backends["b"])
        self.assertEqual(sleep.call_count, 1)

    def test_an_unload_waits_until_the_memory_is_back(self):
        """the driver took 1.0 s for some models and longer for others (28 Dec): the next model saw a card that was still full"""
        r, b = self.router("a"), None
        b = r.backends["a"]
        r.cards[0]["sysfs"] = "/card"
        for after, least, most in ((3.0, 3.0, 3.5), (0.1, 0.1, 0.5), (99, 1.0, 1.2), (None, 1.0, 1.0)):
            now = [0.0]

            def sleep(s):
                now[0] += s

            def used(cards):
                return None if after is None else int(20e9 if now[0] < after else 1e9) if after != 3.0 else int(20e9 - 19e9 * min(1, now[0] / after))
            b.cards, b.need, b.state = [0], 19.0, "ready"
            with patch.object(rr, "time", Mock(time=lambda: now[0], monotonic=lambda: now[0], sleep=sleep)), patch.object(r, "_kill"), patch.object(r, "_vram", used):
                r._stop(b)
            self.assertGreaterEqual(now[0] + 1e-6, least, after)
            self.assertLessEqual(now[0] - 1e-6, most, after)
            self.assertEqual(b.state, "unloaded")

    def test_vram_in_use_is_read_from_the_card(self):
        r = self.router("a")
        self.assertIsNone(r._vram([0]))
        d = self.tmp / "card"
        d.mkdir()
        (d / "mem_info_vram_used").write_text("123456\n")
        r.cards[0]["sysfs"] = str(d)
        self.assertEqual(r._vram({0}), 123456)
        self.assertIsNone(r._vram([]))


class Harness(Offline):
    def setUp(self):
        super().setUp()
        state = str(self.tmp / "state")
        for module in (core, rag):
            self.enterContext(patch.object(module, "STATE", state))
        self.enterContext(patch.object(core, "CONFIG", str(self.tmp / "config")))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("no HTTP")))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.chdir(self.tmp))

    def harness(self, provider="OpenAI", **cfg):
        h = core.Harness(dict(url="http://fixture.invalid", model="chat", **cfg))
        h.provider = getattr(providers, provider)(h)
        h.messages = [{"role": "system", "content": "test"}, {"role": "user", "content": "hello"}]
        return h

    def saved(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(folder):
            h = self.harness()
            h.new_session()
            h.save()
            return h.session

    def seen(self, folder):
        with contextlib.chdir(folder):
            return self.harness().sessions()

    def test_folders_do_not_share_conversations(self):
        deep = self.tmp / "a" / ("x" * 90)
        for one, two in ((self.tmp / "project-one", self.tmp / "project" / "one"), (deep / "same", self.tmp / "b" / ("x" * 90) / "same")):
            first, second = self.saved(one), self.saved(two)
            self.assertNotEqual(first, second)
            self.assertEqual((self.seen(one), self.seen(two)), ([first], [second]))

    def test_old_conversations_stay_with_their_folder(self):
        one, two = self.tmp / "project-one", self.tmp / "project" / "one"
        one.mkdir()
        two.mkdir(parents=True)
        shared = Path(core.STATE, "sessions", core.old_slug(str(one)))
        shared.mkdir(parents=True)
        (shared / "20260101-000000.jsonl").write_text(json.dumps({"cwd": str(one), "model": "m"}) + "\n")
        (shared / "20260102-000000.jsonl").write_text(json.dumps({"cwd": str(two), "model": "m"}) + "\n")
        (shared / "20260103-000000.jsonl").write_text("damaged")
        self.assertEqual([Path(p).name for p in self.seen(one)], ["20260101-000000.jsonl"])
        self.assertEqual([Path(p).name for p in self.seen(two)], ["20260102-000000.jsonl"])

    @staticmethod
    def stream(*rows, done=False):
        return b"".join(b"data: " + (r if isinstance(r, bytes) else json.dumps(r).encode()) + b"\n\n" for r in rows) + (b"data: [DONE]\n\n" if done else b"")

    def openai(self, delta, finish=None):
        return {"choices": [{"delta": delta, "finish_reason": finish}]}

    def answer(self, provider, *streams):
        h = self.harness(provider, max_steps=len(streams))
        h.run_tool = Mock(return_value="unused")
        with patch.object(providers, "http", side_effect=[io.BytesIO(s) for s in streams]):
            return h, h.answer()

    def test_an_interrupted_reply_is_not_kept_or_acted_on(self):
        text = self.openai({"content": "partial"})
        tool = self.openai({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "probe", "arguments": "{}"}}]})
        start = {"type": "message_start", "message": {}}
        block = {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c", "name": "probe"}}
        for provider, stream in (("OpenAI", self.stream(text)), ("OpenAI", self.stream(tool)), ("OpenAI", b""),
                                 ("OpenAI", self.stream(text, b'{"choices": [', self.openai({}, "stop"), done=True)),
                                 ("Anthropic", self.stream(start, block)), ("Anthropic", self.stream(start))):
            h = self.harness(provider)
            h.run_tool, before = Mock(), list(h.messages)
            with self.subTest(provider=provider, stream=stream), patch.object(providers, "http", return_value=io.BytesIO(stream)):
                with self.assertRaises(core.ServerError):
                    h.answer()
                h.run_tool.assert_not_called()
                self.assertEqual(h.messages, before)

    def test_a_complete_reply(self):
        text = self.openai({"content": "all"})
        for stream in (self.stream(text, self.openai({}, "stop"), done=True), self.stream(text, self.openai({}, "stop")), self.stream(text, done=True)):
            self.assertEqual(self.answer("OpenAI", stream)[1], "all")
        rows = ({"type": "message_start", "message": {}}, {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "all"}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}, {"type": "message_stop"})
        self.assertEqual(self.answer("Anthropic", self.stream(*rows))[1], "all")

    def test_no_tool_runs_after_a_length_stop(self):
        tool = self.openai({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "probe", "arguments": '{"a": 1'}}]})
        end = self.stream(self.openai({"content": "ok"}), self.openai({}, "stop"), done=True)
        h, text = self.answer("OpenAI", self.stream(tool, self.openai({}, "length"), done=True), end)
        self.assertEqual((text, h.run_tool.call_count, h.messages[-2]["role"]), ("ok", 0, "tool"))
        self.assertIn("not run", h.messages[-2]["content"])
        h, _ = self.answer("OpenAI", self.stream(tool, self.openai({}, "tool_calls"), done=True), end)
        self.assertEqual(h.run_tool.call_count, 1)

    def test_a_blank_cell_keeps_its_column(self):
        def cell(ref, value):
            return '<c%s t="inlineStr"><is><t>%s</t></is></c>' % (' r="%s"' % ref if ref else "", value)
        rows = [cell("A1", "Item") + cell("B1", "Sold") + cell("C1", "Returned"), cell("A2", "Cat") + cell("C2", 7), cell("B3", 1), cell("AA4", "far"),
                cell("", "x") + cell("", "y")]
        with zipfile.ZipFile("stock.xlsx", "w") as z:
            z.writestr("xl/worksheets/sheet1.xml", '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>%s</sheetData></worksheet>'
                       % "".join("<row>%s</row>" % r for r in rows))
        self.assertEqual(attach.read_document("stock.xlsx").split("\n")[1:],
                         ["Item\tSold\tReturned", "Cat\t\t7", "\t1", "\t" * 26 + "far", "x\ty"])

    def search(self, folder, vectors, model="same"):
        def http(url, path, body, headers):
            self.assertEqual(path, "/v1/embeddings")
            items = [body["input"]] if isinstance(body["input"], str) else body["input"]
            return io.StringIO(json.dumps({"data": [{"index": i, "embedding": vectors[x]} for i, x in enumerate(items)]}))
        with patch.object(rag, "http", side_effect=http):
            h = self.harness(root=str(folder), embed_model=model)
            rag.register(h)
            h.emit("connect")
            return h.tools["retrieve"]["fn"]("cat").splitlines()[0]

    def test_vectors_of_another_model_are_not_reused(self):
        docs = self.tmp / "docs"
        docs.mkdir()
        for word in ("cat", "dog"):
            (docs / (word + ".txt")).write_text(word)
        old, swapped, wider = ({"cat": c, "dog": d} for c, d in (([1, 0], [0, 1]), ([0, 1], [1, 0]), ([0, 0, 1], [1, 0, 0])))
        self.assertEqual(self.search(docs, old, "old"), "cat.txt:1")
        self.assertEqual(self.search(docs, swapped, "new"), "cat.txt:1")
        self.assertEqual(self.search(docs, wider, "new"), "cat.txt:1", "another width under the same name")

    def test_a_damaged_or_foreign_index_is_made_anew(self):
        one, two = self.tmp / "p-one", self.tmp / "p" / "one"
        vectors = {"cat": [1, 0], "dog": [0, 1], "two": [1, 0]}
        for folder, word in ((one, "cat"), (two, "two")):
            folder.mkdir(parents=True)
            (folder / (word + ".txt")).write_text(word)
        self.assertEqual((self.search(one, vectors), self.search(two, vectors), self.search(one, vectors)), ("cat.txt:1", "two.txt:1", "cat.txt:1"))
        for path in Path(core.STATE, "index").iterdir():
            path.write_text("[{")
        self.assertEqual(self.search(one, vectors), "cat.txt:1")


class Stops(unittest.TestCase):
    def test_every_engine_uses_the_shared_stop_search(self):
        """stop strings that overlap: the earliest one in the text ends the reply, whatever the order they were sent in. The
        search itself is tested in g9-stream-test; Flint and Glimmer had a loop of their own that took the first in the list"""
        for f in ("g9-server.cpp", "g9-server-glimmer.inc", "g9-server-plug.inc"):
            s = (ROOT / "tools" / f).read_text()
            self.assertNotRegex(s, r"for \(auto & \w+ : (j\.)?r\.stop\) *\{", f)
            self.assertIn("trim_new_stop(", s, f)


if __name__ == "__main__":
    unittest.main()
