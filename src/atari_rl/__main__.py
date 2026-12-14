"""Reference experiment command-line interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from .artifacts import Run, StartKind, digest, preserve_primary_error, runtime_identity, source_identity
from .attention_diagnostics import EvaluationAttention, SCALES
from .checkpoint_store import CheckpointPolicy, checkpoint_source
from .config import load_config, seeds_for
from .evaluation import evaluate_checkpoint
from .learner_checkpoint import resume_capabilities
from .profiling import ProfileOptions
from .training import train_reference


def run_command(args):
    options = {}
    start_kind = StartKind.FRESH
    resume = None
    if getattr(args, "command", "run") == "resume":
        path, parent, ref = checkpoint_source(args.checkpoint_source)
        parent_run_dir = path.parent.parent if "recovery" in parent else path
        if args.output.resolve().is_relative_to(parent_run_dir):
            raise ValueError("resume output must be outside its parent run directory")
        config = parent["config"]
        root_seed, seeds = parent["root_seed"], parent["seeds"]
        if seeds != seeds_for(root_seed):
            raise ValueError("parent run seeds do not match the recorded root seed")
        source = source_identity(None)
        source.update({key: parent.get("source", {}).get(key) for key in ("config_path", "config_sha256")})
        start_kind = {
            "learner_resume": StartKind.LEARNER_RESUME,
            "weights_restart": StartKind.WARM_RESTART,
            "exact_simulator_resume": None,
        }[args.mode]
        resume = dict(parent_run_id=parent["run_id"], checkpoint_id=ref.get("checkpoint_id"),
                      checkpoint_version=ref.get("checkpoint_version"), checkpoint_sha256=ref.get("sha256"),
                      source=str(path), selected_from=str(args.checkpoint_source),
                      requested_mode=args.mode, achieved_mode=None, environment_reset=False)
        options["resume_source"] = (path, args.mode, parent["training"]["protocol"])
    else:
        config_path = args.config.resolve()
        config = load_config(config_path, args.protocol, args.budget)
        root_seed, seeds = args.seed, seeds_for(args.seed)
        source = source_identity(config_path)
    torch.set_num_threads(2)
    if getattr(args, "checkpoint_policy", None) is not None:
        options["checkpoint_policy"] = args.checkpoint_policy
    initial = {
        "config": config, "source": source, "runtime": runtime_identity(),
        "root_seed": root_seed, "seeds": seeds,
        "algorithm": "stable_baselines3.dqn.dqn.DQN",
        "extractor": "atari_rl.vision.SB3AtariCNN_Final", "tensorboard": args.tensorboard,
    }
    if resume is not None:
        initial["resume"] = resume
    with Run(args.output.resolve(), initial, start_kind=start_kind) as run:
        if resume is not None:
            supported = resume_capabilities(ref.get("checkpoint_version"), ref.get("replay"))
            if not supported[args.mode]:
                raise ValueError(f"{args.mode} is unavailable for this checkpoint; "
                                 "learner_resume requires version 3 and saved replay, and simulator snapshots are unsupported")
        train_reference(run, config, initial["seeds"], tensorboard=args.tensorboard,
                        profile=args.profile_options, save_learner_state=args.save_learner_state,
                        save_replay_state=args.save_replay_state, save_continuation_state=args.save_continuation_state,
                        **options)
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


def _training_arguments(run):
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
    cadence = run.add_mutually_exclusive_group()
    cadence.add_argument("--checkpoint-every-decisions", type=int)
    cadence.add_argument("--checkpoint-every-updates", type=int)
    run.add_argument("--checkpoint-keep", type=int, help="number of validated recovery points to retain (default 3)")
    run.add_argument("--checkpoint-on-interrupt", action="store_true", help="save at a coherent boundary after SIGINT")
    run.add_argument("--checkpoint-failure-policy", choices=("continue", "abort"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train, save, and independently evaluate the reference")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--protocol", choices=("legacy", "modern"), required=True)
    run.add_argument("--budget", choices=("smoke", "reference"), required=True)
    run.add_argument("--seed", type=int, default=42)
    _training_arguments(run)
    resume = commands.add_parser("resume", help="start a new run from a verified learner checkpoint")
    resume.add_argument("--from", dest="checkpoint_source", type=Path, required=True)
    resume.add_argument("--mode", choices=("weights_restart", "learner_resume", "exact_simulator_resume"), required=True)
    _training_arguments(resume)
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
    if args.command in ("run", "resume"):
        command = run if args.command == "run" else resume
        if args.save_replay_state and not args.save_learner_state:
            command.error("--save-replay-state requires --save-learner-state")
        if args.save_continuation_state and not args.save_learner_state:
            command.error("--save-continuation-state requires --save-learner-state")
        overrides = {field: value for field, value in (
            ("warmup_rollouts", args.profile_warmup_rollouts), ("rollouts", args.profile_rollouts),
            ("min_headroom_percent", args.profile_min_headroom_percent),
        ) if value is not None}
        if (overrides or args.profile_operators) and not args.profile:
            command.error("profile options require --profile")
        try:
            args.profile_options = ProfileOptions(**overrides, operators=args.profile_operators) if args.profile else None
            unit, every = None, None
            if args.checkpoint_every_decisions is not None:
                unit, every = "decisions", args.checkpoint_every_decisions
            elif args.checkpoint_every_updates is not None:
                unit, every = "optimizer_updates", args.checkpoint_every_updates
            args.checkpoint_policy = None
            if unit or args.checkpoint_on_interrupt or args.checkpoint_keep is not None or args.checkpoint_failure_policy:
                args.checkpoint_policy = CheckpointPolicy(
                    unit, every, 3 if args.checkpoint_keep is None else args.checkpoint_keep,
                    args.checkpoint_on_interrupt, args.checkpoint_failure_policy or "continue",
                )
        except ValueError as error:
            command.error(str(error))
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
        if args.command in ("run", "resume"):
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
