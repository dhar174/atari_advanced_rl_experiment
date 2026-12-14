"""Reference experiment command-line interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from .artifacts import Run, digest, preserve_primary_error, runtime_identity, source_identity
from .attention_diagnostics import EvaluationAttention, SCALES
from .config import load_config, seeds_for
from .evaluation import evaluate_checkpoint
from .profiling import ProfileOptions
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
        train_reference(run, config, initial["seeds"], tensorboard=args.tensorboard,
                        profile=args.profile_options, save_learner_state=args.save_learner_state,
                        save_replay_state=args.save_replay_state, save_continuation_state=args.save_continuation_state)
        output = run.path / "evaluation.json"
        run.phase("evaluation", status="running", path=output.name)
        try:
            subprocess.run([sys.executable, "-m", "atari_rl", "evaluate", "--run-dir", str(run.path),
                            "--episodes", "1", "--action-mode", "deterministic", "--output", str(output)], check=True)
        except subprocess.CalledProcessError as error:
            if error.returncode == 130:
                raise KeyboardInterrupt("evaluator exited with status 130") from error
            raise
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
    run.add_argument("--save-learner-state", action="store_true", help="also save learner-state.pt")
    run.add_argument("--save-replay-state", action="store_true", help="also save replay-state.npz with learner state")
    run.add_argument("--save-continuation-state", action="store_true", help="include CPU RNG and DQN schedule state")
    run.add_argument("--profile", action="store_true", help="write bounded wall-clock profile.json")
    run.add_argument("--profile-warmup-rollouts", type=int, help="update-bearing warm-up cycles (default 2)")
    run.add_argument("--profile-rollouts", type=int, help="maximum measured rollout/update cycles (default 6)")
    run.add_argument("--profile-operators", action="store_true",
                     help="trace operators in the first measured cycle; requires --profile")
    run.add_argument("--profile-min-headroom-percent", type=float,
                     help="reporting target for minimum free memory percentage (default 20)")
    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint from a completed training phase")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--episodes", type=int, default=1)
    evaluate.add_argument("--action-mode", choices=("deterministic", "stochastic"), default="deterministic")
    evaluate.add_argument('--attention-output', type=Path, help='write selected heatmaps to a new directory')
    evaluate.add_argument('--attention-at', action='append', metavar='EPISODE:STEP', help='zero-based; repeatable')
    evaluate.add_argument('--attention-scale', choices=(*SCALES, 'all'))
    evaluate.add_argument('--attention-heads', metavar='averaged|all|INDEX[,INDEX…]')
    evaluate.add_argument('--attention-dispatch', action='store_true', help='compare actual dispatch for one sample')
    args = parser.parse_args()
    if args.command == "run":
        if args.save_replay_state and not args.save_learner_state:
            run.error("--save-replay-state requires --save-learner-state")
        if args.save_continuation_state and not args.save_learner_state:
            run.error("--save-continuation-state requires --save-learner-state")
        overrides = {field: value for field, value in (
            ("warmup_rollouts", args.profile_warmup_rollouts), ("rollouts", args.profile_rollouts),
            ("min_headroom_percent", args.profile_min_headroom_percent),
        ) if value is not None}
        if (overrides or args.profile_operators) and not args.profile:
            run.error("profile options require --profile")
        try:
            args.profile_options = ProfileOptions(**overrides, operators=args.profile_operators) if args.profile else None
        except ValueError as error:
            run.error(str(error))
    else:
        args.attention = None
        if args.attention_output:
            try:
                samples = [tuple(map(int, sample.split(':'))) for sample in (args.attention_at or ['0:0'])]
                heads = args.attention_heads or 'averaged'
                if heads not in ('averaged', 'all'):
                    heads = tuple(map(int, heads.split(',')))
                args.attention = EvaluationAttention(args.attention_output, samples, args.attention_scale or 'all',
                                                     heads, dispatch=args.attention_dispatch)
            except ValueError as error:
                evaluate.error(str(error))
        elif args.attention_at or args.attention_scale or args.attention_heads or args.attention_dispatch:
            evaluate.error('attention options require --attention-output')
    try:
        if args.command == "run":
            run_command(args)
        else:
            result = evaluate_checkpoint(args.run_dir, args.output, episodes=args.episodes, mode=args.action_mode,
                                         attention=args.attention)
            print(f"Evaluation complete: {args.output} ({len(result['episodes'])} episode(s))", flush=True)
    except KeyboardInterrupt as error:
        with preserve_primary_error("print interruption notes", error):
            for note in getattr(error, "__notes__", ()):
                print(note, file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
