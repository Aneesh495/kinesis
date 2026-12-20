"""Tests for unified CLI entrypoint."""

import pytest
from kinesis.cli import build_parser, handle_check_docs, handle_data


def test_cli_parser_commands():
    parser = build_parser()
    
    # Check collect
    args_collect = parser.parse_args(["collect", "--task", "cartpole_swingup", "--episodes", "2", "--seed", "123"])
    assert args_collect.command == "collect"
    assert args_collect.task == "cartpole_swingup"
    assert args_collect.episodes == 2
    assert args_collect.seed == 123

    # Check train
    args_train = parser.parse_args(["train", "--task", "walker_walk", "--epochs", "5"])
    assert args_train.command == "train"
    assert args_train.task == "walker_walk"
    assert args_train.epochs == 5

    # Check evaluate
    args_eval = parser.parse_args(["evaluate", "--shift-study"])
    assert args_eval.command == "evaluate"
    assert args_eval.shift_study is True

    # Check bench
    # The benchmark protocol uses fixed repetition counts; only the task is selectable.
    args_bench = parser.parse_args(["bench", "--task", "cartpole_swingup"])
    assert args_bench.command == "bench"
    assert args_bench.task == "cartpole_swingup"

    # Check check-docs
    args_check = parser.parse_args(["check-docs"])
    assert args_check.command == "check-docs"


def test_cli_data_validation(capsys):
    """--validate without --path is rejected; validation needs a dataset."""
    parser = build_parser()
    args = parser.parse_args(["data", "--validate"])
    ret = handle_data(args)
    captured = capsys.readouterr()
    assert ret == 2
    assert "--validate requires --path" in captured.err
    assert captured.out == ""


def test_cli_data_without_validate_or_path_asks_for_a_path(capsys):
    parser = build_parser()
    args = parser.parse_args(["data"])
    ret = handle_data(args)
    captured = capsys.readouterr()
    assert ret == 0
    assert "--path" in captured.out


def test_cli_check_docs_clean():
    parser = build_parser()
    args = parser.parse_args(["check-docs"])
    ret = handle_check_docs(args)
    assert ret == 0


def test_cli_check_docs_detects_em_dash(tmp_path, monkeypatch):
    """Regression: the scanner must actually read files and fail on a violation."""
    (tmp_path / "clean.md").write_text("plain ascii hyphen - only\n", encoding="utf-8")
    (tmp_path / "bad.md").write_text("an em dash " + chr(0x2014) + " here\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.md").write_text(chr(0x2013), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["check-docs"])
    assert handle_check_docs(args) == 1
    (tmp_path / "bad.md").unlink()
    assert handle_check_docs(args) == 0
