"""The advertised Make release target must emit a real Kinesis wheel."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("uv") and shutil.which("make"), "uv and make required")
class TestRelease(unittest.TestCase):
    def test_make_release_builds_a_wheel(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ("Makefile", "pyproject.toml", "README.md"):
                shutil.copy2(ROOT / name, root / name)
            shutil.copytree(ROOT / "src", root / "src")
            env = {**os.environ, "PYTHONPATH": str(root / "src")}
            if os.environ.get("PYTHONPATH"):
                env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
            result = subprocess.run(
                ["make", "release", f"PYTHON={shlex.quote(sys.executable)}"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            wheels = list((root / "dist").glob("kinesis_control-*.whl"))
            self.assertEqual(len(wheels), 1, result.stdout + result.stderr)
            with ZipFile(wheels[0]) as wheel:
                self.assertIn("kinesis/cli.py", wheel.namelist())
                self.assertIsNone(wheel.testzip())
