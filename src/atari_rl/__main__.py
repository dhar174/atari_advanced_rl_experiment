"""Reference experiment command-line interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from .artifacts import Run, digest, runtime_identity, source_identity
from .config import load_config, seeds_for
from .evaluation import evaluate_checkpoint
from .training import train_reference


def run_command(args):
    config_path = args.config.resolve()
    config = load_config(config_path, args.protocol, args.budget)
    torch.set_num_threads(2)
    initial = {
        "config": config, "source": source_identity(config_path), "runtime": runtime_identity(),
        "root_seed": args.seed, "seeds": seeds_for(args.seed),
        "algorithm": "stable_baselines3.dqn.dqn.DQN",
        "extractor": "atari_rl.vision.SB3AtariCNN_Final", "tensorboard": args.tensorboard,
    }
    with Run(args.output.resolve(), initial) as run:
        train_reference(run, config, initial["seeds"], tensorboard=args.tensorboard)
        output = run.path / "evaluation.json"
        run.phase("evaluation", status="running", path=output.name)
        subprocess.run([sys.executable, "-m", "atari_rl", "evaluate", "--run-dir", str(run.path),
                        "--episodes", "1", "--action-mode", "deterministic", "--output", str(output)], check=True)
        result = json.loads(output.read_text())
        if result["status"] != "completed" or result["checkpoint"] != run.data["training"]["checkpoint"]:
            raise RuntimeError("missing or invalid evaluation receipt")
        run.phase("evaluation", status="completed", sha256=digest(output))
        run.complete()
    print(f"Completed run: {run.path / 'manifest.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train, save, and independently evaluate the reference")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--protocol", choices=("legacy", "modern"), required=True)
    run.add_argument("--budget", choices=("smoke", "reference"), required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--tensorboard", action="store_true", help="requires the diagnostics extra")
    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint from a completed training phase")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--episodes", type=int, default=1)
    evaluate.add_argument("--action-mode", choices=("deterministic", "stochastic"), default="deterministic")
    args = parser.parse_args()
    try:
        if args.command == "run":
            run_command(args)
        else:
            result = evaluate_checkpoint(args.run_dir, args.output, episodes=args.episodes, mode=args.action_mode)
            print(f"Evaluation complete: {args.output} ({len(result['episodes'])} episode(s))", flush=True)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
