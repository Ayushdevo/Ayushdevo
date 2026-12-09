import tempfile
import unittest
from pathlib import Path

from check_links import check_local_links


class TestLocalLinks(unittest.TestCase):
    def test_encoded_relative_and_root_paths_with_fragments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Project Guide.md").touch()
            (root / "docs").mkdir()
            (root / "docs/index.md").write_text(
                "[guide](/Project%20Guide.md#start) [parent](../Project%20Guide.md?raw=1) "
                "[external](//example.org/) [anchor](#local) [broken](missing.md)",
                encoding="utf-8",
            )
            self.assertEqual(check_local_links(root), ["docs/index.md -> missing.md"])
