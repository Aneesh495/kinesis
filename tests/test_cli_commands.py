"""End-to-end smoke tests: every runtime CLI command must execute, not just parse."""

import json

import pytest

from kinesis.cli import build_parser


def _run(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


def test_collect_runs_and_writes_episodes(tmp_path):
    out = tmp_path / "episodes"
    assert _run(["collect", "--episodes", "2", "--max-steps", "5", "--output-dir", str(out)]) == 0
    files = sorted(out.glob("episode_*.json"))
    assert len(files) == 2
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["task_name"] == "cartpole_swingup"


def test_evaluate_shift_study_covers_all_profiles(tmp_path):
    from kinesis.shifts import ALL_SHIFT_PROFILES

    out = tmp_path / "eval.json"
    assert _run(["evaluate", "--shift-study", "--max-steps", "5", "--output", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8"))
    assert set(results) == {p.name for p in ALL_SHIFT_PROFILES.values()}


def test_evaluate_nominal_only(tmp_path):
    out = tmp_path / "eval.json"
    assert _run(["evaluate", "--max-steps", "5", "--output", str(out)]) == 0
    assert list(json.loads(out.read_text(encoding="utf-8"))) == ["nominal"]


@pytest.mark.parametrize("argv", [["demo"], ["ablate", "--episodes", "1"], ["bench"]])
def test_command_executes(argv):
    assert _run(argv) == 0
