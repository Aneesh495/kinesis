"""Manifest identity checks, runnable without the model training stack."""
from pathlib import Path
import runpy
import tempfile
import unittest

Manifest = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "src/kinesis/artifacts/manifest.py"))["EvidenceBundleManifest"]


class ManifestRecordTests(unittest.TestCase):
    def document(self):
        return {"run_id": "test", "git_commit": "a" * 40, "timestamp_utc": "2026-12-22",
                "python_version": "3.12", "platform": "test", "files": {}}

    def test_mismatched_record_identity_is_rejected(self):
        doc = self.document()
        doc["files"]["metrics.json"] = {"relative_path": "different.json",
                                          "sha256": "b" * 64, "byte_size": 1}
        with self.assertRaisesRegex(ValueError, "manifest path"):
            Manifest.from_dict(doc)

    def test_noncanonical_paths_are_rejected(self):
        for path in ("../outside", "/absolute", "a/../b", "a//b", "./a", "", "a\\b"):
            with self.subTest(path=path):
                doc = self.document()
                doc["files"][path] = {"relative_path": path, "sha256": "a" * 64, "byte_size": 1}
                with self.assertRaisesRegex(ValueError, "manifest path"):
                    Manifest.from_dict(doc)

    def test_invalid_size_and_digest_are_rejected_at_decode(self):
        for size, digest in ((True, "a" * 64), (-1, "a" * 64),
                             (1.5, "a" * 64), ("1", "a" * 64),
                             (1, "a" * 63), (1, "g" * 64), (1, None)):
            with self.subTest(size=size, digest=digest):
                doc = self.document()
                doc["files"]["metrics.json"] = {
                    "relative_path": "metrics.json", "sha256": digest, "byte_size": size}
                with self.assertRaisesRegex(ValueError, "manifest (byte size|SHA-256)"):
                    Manifest.from_dict(doc)
        doc = self.document()
        doc["files"]["empty"] = {"relative_path": "empty", "sha256": "a" * 64, "byte_size": 0}
        self.assertEqual(Manifest.from_dict(doc).to_dict(), doc)

    def test_nested_artifacts_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            path = root / "nested" / "result.json"
            path.write_text("{}")
            manifest = Manifest.from_dict(self.document())
            manifest.add_file(root, path)
            doc = manifest.to_dict()
            self.assertEqual(Manifest.from_dict(doc).to_dict(), doc)


if __name__ == "__main__":
    unittest.main()
