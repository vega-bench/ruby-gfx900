"""Offline driver tests. A real connection must never be opened."""
from pathlib import Path
from unittest.mock import patch
import runpy
import unittest

module = runpy.run_path(str(Path(__file__).with_name("api81_smoke.py")))


class Offline(unittest.TestCase):
    def test_modules(self):
        for names in ("codex,codex", "../bad", "", "not_a_real_feature"):
            with self.assertRaises(ValueError):
                module["select"](names)

    def test_paths(self):
        client = module["Client"](8080)
        for path in ("//elsewhere", "https://elsewhere/", "not-a-path"):
            with self.assertRaises(ValueError):
                client.request("GET", path)

    @patch("http.client.HTTPConnection")
    def test_single_client(self, factory):
        with patch.dict("os.environ", {"RUBY_API_KEY": "fixture"}):
            reply = factory.return_value.getresponse.return_value.__enter__.return_value
            from unittest.mock import PropertyMock
            type(reply).status = PropertyMock(side_effect=[401, 200, 400, 400])
            reply.read.return_value = b'{"object":"response.input_tokens","input_tokens":25}'
            self.assertEqual(module["suite"](8080, "codex"), "codex")
            factory.assert_called_once()
            self.assertEqual(factory.return_value.request.call_count, 4)
            factory.return_value.close.assert_called_once()

    @patch("http.client.HTTPConnection")
    def test_missing_verdict(self, factory):
        factory.return_value.getresponse.side_effect = OSError("fixture")
        with self.assertRaisesRegex(AssertionError, "codex"):
            module["suite"](8080, "codex")


if __name__ == "__main__":
    unittest.main()
