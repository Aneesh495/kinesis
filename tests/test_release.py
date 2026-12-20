"""The advertised Make release target must emit a real Kinesis wheel."""

import os
from email.parser import BytesParser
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
            if (ROOT / "LICENSE").is_file():
                shutil.copy2(ROOT / "LICENSE", root / "LICENSE")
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
                metadata_path = next(name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
                metadata = BytesParser().parsebytes(wheel.read(metadata_path))
                self.assertEqual(metadata["License-Expression"], "MIT")
                self.assertEqual(metadata.get_all("License-File"), ["LICENSE"])
                self.assertNotIn("`project.license` as a TOML table is deprecated", result.stderr)
                licenses = [
                    name for name in wheel.namelist()
                    if name.endswith(".dist-info/licenses/LICENSE")
                    or name.endswith(".dist-info/LICENSE")
                ]
                self.assertEqual(len(licenses), 1, "wheel is missing its MIT license text")
                self.assertIn(b"Permission is hereby granted", wheel.read(licenses[0]))
                self.assertEqual(wheel.read(licenses[0]), (ROOT / "LICENSE").read_bytes())
                self.assertIsNone(wheel.testzip())
