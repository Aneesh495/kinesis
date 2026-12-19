"""Collection and ablation reject counts that would silently produce nothing or change the run."""

import pytest

from kinesis.cli import build_parser


def main(argv):
    args = build_parser().parse_args(argv)
    return args.handler(args)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--episodes", "0"),
        ("--episodes", "-1"),
        ("--max-steps", "0"),
        ("--max-steps", "-1"),
        ("--action-repeat", "0"),
        ("--action-repeat", "-1"),
    ],
)
def test_collect_rejects_nonpositive_counts(flag, value, tmp_path, capsys):
    out = tmp_path / "episodes"
    rc = main(["collect", "--episodes", "1", "--max-steps", "2", flag, value, "--output-dir", str(out)])
    err = capsys.readouterr().err
    assert rc == 2
    assert f"{flag} must be a positive integer, got {value}" in err
    assert not out.exists()


@pytest.mark.parametrize("episodes", ["0", "-2"])
def test_ablate_rejects_nonpositive_episodes(episodes, capsys):
    rc = main(["ablate", "--episodes", episodes])
    captured = capsys.readouterr()
    assert rc == 2
    assert f"--episodes must be a positive integer, got {episodes}" in captured.err
    assert "Ablation Matrix Summary" not in captured.out


def test_collect_with_positive_counts_still_writes_episodes(tmp_path):
    out = tmp_path / "episodes"
    rc = main(["collect", "--episodes", "1", "--max-steps", "3", "--action-repeat", "1", "--output-dir", str(out)])
    assert rc == 0
    assert len(list(out.glob("episode_*.json"))) == 1
