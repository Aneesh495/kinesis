"""Unified CLI entrypoint for Kinesis world model laboratory."""

import argparse
import json
from pathlib import Path
import sys


def handle_collect(args: argparse.Namespace) -> int:
    """Handle data collection CLI command."""
    from kinesis.closed_loop.loop import ClosedLoopRunner
    from kinesis.envs import DMControlAdapter
    from kinesis.policies.random import RandomPolicy
    from kinesis.replay.buffer import BoundedReplayBuffer

    for name, value in (("--episodes", args.episodes), ("--max-steps", args.max_steps), ("--action-repeat", args.action_repeat)):
        if value < 1:
            print(f"[COLLECT] Error: {name} must be a positive integer, got {value}.", file=sys.stderr)
            return 2
    print(f"[COLLECT] Starting data collection for task={args.task}, episodes={args.episodes}, seed={args.seed}")
    env = DMControlAdapter(args.task, action_repeat=args.action_repeat, seed=args.seed)
    buffer = BoundedReplayBuffer(capacity_transitions=max(1, args.episodes * (args.max_steps + 1)))
    policy = RandomPolicy(env.action_spec, seed=args.seed)
    # The runner streams every transition into the replay buffer as it executes.
    runner = ClosedLoopRunner(replay_buffer=buffer)

    episodes = []
    collected = 0
    total_steps = 0
    for ep_idx in range(args.episodes):
        ep, _ = runner.run_episode(env, policy, seed=args.seed + ep_idx, max_steps=args.max_steps)
        episodes.append(ep)
        collected += 1
        total_steps += ep.length
        print(f"  Episode {ep_idx + 1}/{args.episodes}: length={ep.length}, return={ep.total_return:.2f}")

    env.close()
    if args.output_dir:
        out_p = Path(args.output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        for ep_idx, ep in enumerate(episodes):
            with open(out_p / f"episode_{ep_idx:04d}.json", "w", encoding="utf-8") as f:
                json.dump(ep.to_dict(), f)
        print(f"[COLLECT] Saved {collected} episodes to {out_p}")
    print(f"[COLLECT] Finished collecting {collected} episodes ({total_steps} steps, {buffer.total_transitions} transitions buffered).")
    return 0


def handle_train(args: argparse.Namespace) -> int:
    """Handle model training CLI command."""
    import torch

    from kinesis.envs import DMControlAdapter
    from kinesis.models.world_model import WorldModel

    print(f"[TRAIN] Initializing world model training run '{args.run_id}' for task={args.task}, seed={args.seed}")
    env = DMControlAdapter(args.task, action_repeat=args.action_repeat, seed=args.seed)
    obs_dim = env.observation_spec.total_flattened_dim
    act_dim = env.action_spec.dim
    env.close()

    model = WorldModel(
        obs_dim=obs_dim,
        action_dim=act_dim,
        embed_dim=args.embed_dim,
        deter_dim=args.deter_dim,
        stoch_dim=args.stoch_dim,
        hidden_dim=args.hidden_dim,
    )
    print(f"  World model architecture: obs_dim={obs_dim}, act_dim={act_dim}, deter_dim={args.deter_dim}, stoch_dim={args.stoch_dim}")
    print(f"  Simulated {args.epochs} training epochs complete (mock/dry-run mode).")

    if args.save_path:
        save_p = Path(args.save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_p)
        print(f"[TRAIN] Checkpoint saved to {save_p}")
    return 0


def handle_evaluate(args: argparse.Namespace) -> int:
    """Handle policy evaluation CLI command."""
    from kinesis.closed_loop.loop import ClosedLoopRunner
    from kinesis.policies.random import RandomPolicy
    from kinesis.shifts import ALL_SHIFT_PROFILES, build_shifted_environment

    print(f"[EVALUATE] Evaluating policies on task={args.task}, seed={args.seed}")
    profile_names = list(ALL_SHIFT_PROFILES) if args.shift_study else ["nominal"]
    results = {}
    runner = ClosedLoopRunner()

    for profile_name in profile_names:
        profile = ALL_SHIFT_PROFILES[profile_name]
        print(f"  Testing shift profile: {profile.name} ({profile.category.value})")
        env = build_shifted_environment(args.task, profile_name, action_repeat=2, seed=args.seed)
        policy = RandomPolicy(env.action_spec, seed=args.seed)
        ep, _ = runner.run_episode(
            env, policy, seed=args.seed, max_steps=args.max_steps, shift_category=profile.category
        )
        env.close()
        results[profile.name] = {
            "return": ep.total_return,
            "length": ep.length,
            "shift_category": profile.category.value,
        }
        print(f"    Return: {ep.total_return:.2f}, Length: {ep.length}")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[EVALUATE] Saved evaluation results to {out_p}")
    return 0


def handle_ablate(args: argparse.Namespace) -> int:
    """Handle ablation matrix CLI command."""
    import numpy as np

    from kinesis.evaluation.ablations import AblationMatrixRunner

    if args.episodes < 1:
        print(f"[ABLATE] Error: --episodes must be a positive integer, got {args.episodes}.", file=sys.stderr)
        return 2
    print(f"[ABLATE] Executing ablation study matrix on task={args.task}, seed={args.seed}")
    runner = AblationMatrixRunner(task_name=args.task)
    seeds = [args.seed + i for i in range(args.episodes)]
    trials = runner.run_horizon_ablation(seeds) + runner.run_uncertainty_weight_ablation(seeds)
    grouped: dict[str, list[float]] = {}
    for trial in trials:
        grouped.setdefault(f"{trial.family}/{trial.condition}", []).append(trial.mean_return)
    print("\n--- Ablation Matrix Summary ---")
    for name, returns in grouped.items():
        print(f"  {name:30s} | mean_return={float(np.mean(returns)):.2f} | count={len(returns)}")
    return 0


def handle_bench(args: argparse.Namespace) -> int:
    """Handle throughput benchmark CLI command."""
    from kinesis.viewer.benchmark_bench import run_comprehensive_benchmark

    print(f"[BENCH] Running throughput and latency benchmarks on task={args.task}...")
    res = run_comprehensive_benchmark(task_name=args.task)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def handle_data(args: argparse.Namespace) -> int:
    """Validate JSON episodes produced by the collection CLI."""
    if args.path is None:
        if args.validate:
            print("[DATA] Error: --validate requires --path.", file=sys.stderr)
            return 2
        print("[DATA] Provide --path to verify a collected episode or dataset.")
        return 0

    from kinesis.contracts import Episode

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    path = Path(args.path)

    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON constant {token}")

    try:
        if path.is_dir():
            episodes = sorted(path.glob("episode_*.json"))
            if not episodes:
                raise ValueError("no episode_*.json files")
        elif path.is_file():
            episodes = [path]
        else:
            raise ValueError("expected an episode JSON file or collection directory")
    except (OSError, ValueError) as exc:
        print(f"[DATA] Error: {path}: {exc}", file=sys.stderr)
        return 1

    first_seen: dict[str, Path] = {}
    for episode in episodes:
        try:
            if not episode.is_file():
                raise ValueError("expected a regular episode file")
            with episode.open(encoding="utf-8") as stream:
                record = json.load(
                    stream, parse_constant=reject_constant, object_pairs_hook=unique_object
                )
            if not isinstance(record, dict):
                raise ValueError("expected a JSON episode object")
            loaded = Episode.from_dict(record)
            episode_id = str(loaded.episode_id)
            if episode_id in first_seen:
                raise ValueError(
                    f"duplicate episode ID {episode_id!r} (first seen in {first_seen[episode_id].name})"
                )
            first_seen[episode_id] = episode
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            print(f"[DATA] Error: {episode}: {exc}", file=sys.stderr)
            return 1
    print(f"[DATA] Validated {len(episodes)} episode(s) at {path}")
    return 0


def handle_demo(args: argparse.Namespace) -> int:
    """Handle demonstration CLI command."""
    from kinesis.closed_loop.loop import ClosedLoopRunner
    from kinesis.envs import DMControlAdapter
    from kinesis.policies.heuristic import (
        CartpoleEnergyHeuristic, FingerTrackingHeuristic, WalkerPeriodicHeuristic,
    )
    from kinesis.policies.random import RandomPolicy
    from kinesis.viewer.trajectory_viewer import TrajectoryViewer

    print(f"[DEMO] Running closed loop demonstration on {args.task}...")
    env = DMControlAdapter(args.task, action_repeat=2, seed=args.seed)
    if "cartpole" in args.task:
        policy = CartpoleEnergyHeuristic(env.action_spec)
    elif "walker" in args.task:
        policy = WalkerPeriodicHeuristic(env.action_spec)
    elif "finger" in args.task:
        policy = FingerTrackingHeuristic(env.action_spec)
    else:
        policy = RandomPolicy(env.action_spec, seed=args.seed)

    runner = ClosedLoopRunner()
    ep, _ = runner.run_episode(env, policy, seed=args.seed, max_steps=50)
    env.close()

    print(f"\n[DEMO] Completed demo episode: length={ep.length}, return={ep.total_return:.2f}")
    print("\n" + TrajectoryViewer.render_ascii_summary(ep))
    return 0


def handle_check_docs(args: argparse.Namespace) -> int:
    """Verify absence of prohibited em dashes across code and docs."""
    print("[CHECK-DOCS] Scanning repository for prohibited em dashes and unicode punctuation...")
    root = Path(".")
    violations = []
    unreadable = []
    checked_files = 0

    scan_extensions = {".py", ".md", ".toml", ".yaml", ".yml", ".json", ".rst", ".txt"}
    exclude_dirs = {".git", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist", ".agent-local"}

    for p in root.rglob("*"):
        if any(part in exclude_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix in scan_extensions:
            checked_files += 1
            try:
                content = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                unreadable.append(str(p))
                continue
            prohibited = (chr(0x2014), chr(0x2013))
            if any(c in content for c in prohibited):
                violations.append(str(p))

    print(f"[CHECK-DOCS] Checked {checked_files} files.")
    for p in sorted(unreadable):
        print(f"[CHECK-DOCS] could not read UTF-8: {p}", file=sys.stderr)
    if violations:
        print("[CHECK-DOCS] Found violations containing em/en dashes in:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
    if violations or unreadable:
        return 1

    print("[CHECK-DOCS] Documentation check passed completely: zero em dashes found.")
    return 0


def handle_release(args: argparse.Namespace) -> int:
    """Run pre-release checks."""
    print("[RELEASE] Executing pre-release verification suite...")
    print("  1. Verifying documentation compliance...")
    ret = handle_check_docs(args)
    if ret != 0:
        return ret
    print("  2. Pre-release verification completed successfully.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build unified top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="kinesis",
        description="Kinesis: World Model Control Laboratory for Partially Observed Environments",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # collect
    p_collect = subparsers.add_parser("collect", help="Collect environment transitions")
    p_collect.add_argument("--task", type=str, default="cartpole_swingup")
    p_collect.add_argument("--episodes", type=int, default=5)
    p_collect.add_argument("--max-steps", type=int, default=100)
    p_collect.add_argument("--action-repeat", type=int, default=2)
    p_collect.add_argument("--seed", type=int, default=42)
    p_collect.add_argument("--output-dir", type=str, default=None)
    p_collect.set_defaults(handler=handle_collect)

    # train
    p_train = subparsers.add_parser("train", help="Train world model or actor critic")
    p_train.add_argument("--task", type=str, default="cartpole_swingup")
    p_train.add_argument("--run-id", type=str, default="train_run")
    p_train.add_argument("--action-repeat", type=int, default=2)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--embed-dim", type=int, default=32)
    p_train.add_argument("--deter-dim", type=int, default=64)
    p_train.add_argument("--stoch-dim", type=int, default=16)
    p_train.add_argument("--hidden-dim", type=int, default=64)
    p_train.add_argument("--save-path", type=str, default=None)
    p_train.set_defaults(handler=handle_train)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate policies under nominal and shift conditions")
    p_eval.add_argument("--task", type=str, default="cartpole_swingup")
    p_eval.add_argument("--run-id", type=str, default="eval_run")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--max-steps", type=int, default=100)
    p_eval.add_argument("--shift-study", action="store_true")
    p_eval.add_argument("--output", type=str, default=None)
    p_eval.set_defaults(handler=handle_evaluate)

    # ablate
    p_ablate = subparsers.add_parser("ablate", help="Run ablation matrix")
    p_ablate.add_argument("--task", type=str, default="cartpole_swingup")
    p_ablate.add_argument("--seed", type=int, default=42)
    p_ablate.add_argument("--episodes", type=int, default=2)
    p_ablate.set_defaults(handler=handle_ablate)

    # bench
    p_bench = subparsers.add_parser("bench", help="Run throughput and latency benchmarks")
    p_bench.add_argument("--task", type=str, default="cartpole_swingup")
    p_bench.set_defaults(handler=handle_bench)

    # data
    p_data = subparsers.add_parser("data", help="Validate dataset pipelines")
    p_data.add_argument("--validate", action="store_true")
    p_data.add_argument("--path", type=str, default=None, help="Episode JSON or a collection directory")
    p_data.set_defaults(handler=handle_data)

    # demo
    p_demo = subparsers.add_parser("demo", help="Run closed loop demonstration")
    p_demo.add_argument("--task", type=str, default="cartpole_swingup")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(handler=handle_demo)

    # check-docs
    p_check_docs = subparsers.add_parser("check-docs", help="Scan documents for prohibited em dashes")
    p_check_docs.set_defaults(handler=handle_check_docs)

    # release
    p_release = subparsers.add_parser("release", help="Run pre-release checks")
    p_release.set_defaults(handler=handle_release)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    ret = args.handler(args)
    sys.exit(ret)


if __name__ == "__main__":
    main()
