"""Validate collected episode files through the public data command."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kinesis.contracts import Episode, EpisodeID, StepType, TerminationReason, Transition, TransitionID


ROOT = Path(__file__).resolve().parents[1]


def collected_episode():
    tid, eid = TransitionID("step-0"), EpisodeID("episode-0")
    transition = Transition(
        tid, eid, 0, StepType.FIRST, {"position": np.array([1.0])}, np.array([0.0]),
        2.0, 0.0, 1.0, 0.02,
    )
    return Episode(eid, "sample", 42, (transition,), next(iter(TerminationReason))).to_dict()


def validate(path, cwd):
    return subprocess.run(
        [sys.executable, "-m", "kinesis.cli", "data", "--validate", "--path", str(path)],
        cwd=cwd, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True,
        text=True, check=False,
    )


class TestDataCli(unittest.TestCase):
    def test_validate_requires_a_dataset_path(self):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-m", "kinesis.cli", "data", "--validate"],
                cwd=work, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("--validate requires --path", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_rejects_invalid_episode_and_names_it(self):
        with tempfile.TemporaryDirectory() as work:
            episode = Path(work) / "episode_0000.json"
            episode.write_text('not a collected episode\n', encoding="utf-8")
            result = validate(episode, work)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("episode_0000.json", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_directory_checks_each_episode_and_uses_contract_checksums(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            first = root / "episode_0000.json"
            first.write_text(json.dumps(collected_episode()), encoding="utf-8")
            result = validate(root, work)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("1 episode", result.stdout)

            modified = collected_episode()
            modified["transitions"][0]["reward"] = 19
            second = root / "episode_0001.json"
            second.write_text(json.dumps(modified), encoding="utf-8")
            result = validate(root, work)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("episode_0001.json", result.stderr)
            self.assertIn("Checksum mismatch", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_rejects_duplicate_episode_ids_across_valid_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            first = root / "episode_0000.json"
            second = root / "episode_0001.json"
            data = json.dumps(collected_episode())
            first.write_text(data, encoding="utf-8")
            second.write_text(data, encoding="utf-8")
            self.assertEqual(validate(first, work).returncode, 0)
            self.assertEqual(validate(second, work).returncode, 0)

            result = validate(root, work)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("duplicate episode ID 'episode-0'", result.stderr)
            self.assertIn(first.name, result.stderr)
            self.assertIn(second.name, result.stderr)

    def test_rejects_ambiguous_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as work:
            episode = Path(work) / "episode_0000.json"
            raw = json.dumps(collected_episode())
            for key, original, duplicate in (
                ("seed", '"seed": 42', '"seed": 99, "seed": 42'),
                ("reward", '"reward": 2.0', '"reward": 7.0, "reward": 2.0'),
            ):
                with self.subTest(key=key):
                    self.assertIn(original, raw)
                    episode.write_text(raw.replace(original, duplicate, 1), encoding="utf-8")
                    result = validate(episode, work)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(f"duplicate JSON key {key!r}", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_empty_directory_is_not_a_valid_dataset(self):
        with tempfile.TemporaryDirectory() as work:
            result = validate(work, work)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("no episode_*.json files", result.stderr)

    def test_make_data_forwards_a_dataset_path_with_spaces(self):
        with tempfile.TemporaryDirectory() as work:
            dataset = Path(work) / "recorded episodes"
            dataset.mkdir()
            (dataset / "episode_0000.json").write_text(
                json.dumps(collected_episode()), encoding="utf-8"
            )
            result = subprocess.run(
                ["make", "data", f"PYTHON={sys.executable}", f"DATASET={dataset}"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"Validated 1 episode(s) at {dataset}", result.stdout)


class FiniteTransitionTests(unittest.TestCase):
    def make(self, **override):
        values = dict(transition_id=TransitionID("t"), episode_id=EpisodeID("ep"),
                      step_index=0, step_type=StepType.FIRST,
                      observation={"x":np.array([0.])}, action=np.array([0.]),
                      reward=0., constraint_cost=0., discount=1., time_delta=.1)
        values.update(override)
        return Transition(**values)

    def test_nonfinite_statistics_are_rejected_at_record_boundary(self):
        for field in ("reward","constraint_cost","time_delta"):
            for value in (float("nan"),float("inf"),float("-inf")):
                with self.subTest(field=field,value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        self.make(**{field:value})

    def test_finite_negative_reward_and_roundtrip(self):
        t=self.make(reward=-3.)
        self.assertEqual(Transition.from_dict(t.to_dict()).reward,-3.)
