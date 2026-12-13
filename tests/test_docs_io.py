"""The docs and release commands may not pass on unreadable sources."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class DocsIoTest(unittest.TestCase):
    def test_docs_and_release_reject_invalid_utf8(self):
        source = Path(__file__).resolve().parents[1] / "src"
        env = {**os.environ, "PYTHONPATH": str(source)}
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            broken = root / "broken.md"
            broken.write_bytes(b"not UTF-8: \xff\n")
            for command in ("check-docs", "release"):
                with self.subTest(command=command):
                    result = subprocess.run(
                        [sys.executable, "-m", "kinesis.cli", command],
                        cwd=root, env=env, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("could not read UTF-8: broken.md", result.stderr)
            broken.write_text("valid UTF-8\n", encoding="utf-8")
            green = subprocess.run(
                [sys.executable, "-m", "kinesis.cli", "release"],
                cwd=root, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(green.returncode, 0, green.stdout + green.stderr)


if __name__ == "__main__":
    unittest.main()
