"""Build the actual #96 Docker argv without starting Docker or accessing a GPU."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import card


class Mounts(unittest.TestCase):
    def test_adapter_paths(self):
        build = SimpleNamespace(tree=Path("/work"), image="test", fake=None,
                                programs={"server": Path("/work/server")})
        root = Path("/mnt/models/adapters")
        model = Path("/mnt/models/base/model.gguf")
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_gid=44)):
            cmd, _ = card.Build.command(build, "server", [model, root / "stack", root / "pi.gguf"],
                                        {}, "check", Path("/out"), mounts=[str(root)])
        self.assertEqual([cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--mount"],
                         [f"type=bind,source={p},target={p},readonly" for p in (root, model.parent)])


if __name__ == "__main__":
    unittest.main()
