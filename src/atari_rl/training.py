"""Run the original SB3 learner with an explicit smoke or historical-scale budget."""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter_ns

from gymnasium.spaces import Box
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import NStepReplayBuffer, ReplayBuffer
from stable_baselines3.common.logger import Logger, configure
import torch

from .artifacts import cleanup_on_exit, digest, error_reason, preserve_primary_error
from .checkpoint_boundary import RecoveryBoundary
from .checkpoint_store import CheckpointStore
from .config import resolve_dqn_image_preprocessing
from .continuation_checkpoint import process_rng_state, set_process_rng_state
from .counters import ale_counter, counter_contract, counter_window, dense_snapshot, observe_optimizer
from .dropout import resolve_model_dropout
from .learner_checkpoint import LEARNER_CHECKPOINT_NAME, load_learner_checkpoint, save_learner_checkpoint
from .model_widths import sb3_width_settings
from .preprocessing import ATARI_CHW
from .profiling import ProfileOptions, StageProfiler, instrument_dqn
from .protocol import make_env
from .resources import ResourceTelemetry
from .replay_checkpoint import check_replay_layout
from .vision import SB3AtariCNN_Final


def seed_process(seeds: dict, phase: str):
    random.seed(seeds[f"{phase}_python"])
    np.random.seed(seeds[f"{phase}_numpy"])
    torch.manual_seed(seeds[f"{phase}_torch"])
    torch.set_num_threads(2)


def validate_dqn_image_space(space) -> None:
    """Require the Box contract that makes SB3 normalize on both Q-network paths."""
    if (
        not isinstance(space, Box)
        or space.shape != ATARI_CHW
        or space.dtype != np.uint8
        or not (np.all(space.low == 0) and np.all(space.high == 255))
    ):
        raise ValueError("DQN observation space must be a uint8 CHW Box of shape (4, 84, 84) with bounds [0, 255]")


def build_model(env, config: dict) -> DQN:
    resolve_dqn_image_preprocessing(config.get("image_preprocessing"))
    validate_dqn_image_space(env.observation_space)
    return DQN(
        "CnnPolicy", env, device="cpu", seed=None, verbose=0,
        policy_kwargs=dict(features_extractor_class=SB3AtariCNN_Final,
                           features_extractor_kwargs=config["model"], normalize_images=True),
        buffer_size=config["budget"]["buffer_size"],
        learning_starts=config["budget"]["learning_starts"], **config["dqn"],
    )


def reference_model_widths(model: DQN, requested_d_model: int | float) -> dict:
    """Describe the realized encoder, requiring both Q-networks to agree."""
    online = model.q_net.features_extractor.cnn.width_diagnostics()
    target = model.q_net_target.features_extractor.cnn.width_diagnostics()
    if online != target:
        raise ValueError("online and target model widths do not agree")
    return dict(online, requested_d_model=requested_d_model)


def reference_model_dropout(model: DQN, config: dict) -> dict:
    """Verify effective settings and every dropout role in both Q-networks."""
    expected = resolve_model_dropout(config["model"])
    if "dropout" in config and json.dumps(config["dropout"], sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("config dropout does not match its model settings")
    saved = resolve_model_dropout(model.policy_kwargs.get("features_extractor_kwargs", {}))
    if saved != expected:
        raise ValueError("checkpoint dropout settings do not match its model config")
    for name, network in (("online", model.q_net), ("target", model.q_net_target)):
        if network.features_extractor.cnn.dropout_diagnostics() != expected:
            raise ValueError(f"{name} realized dropout does not match its model config")
    return expected


class LossLogger(Logger):
    last_loss: float | None = None

    def record(self, key, value, exclude=None):
        if key == "time/fps":
            return
        if key == "train/loss":
            self.last_loss = float(value)
            if not math.isfinite(self.last_loss):
                raise FloatingPointError("nonfinite SB3 DQN loss")
        super().record(key, value, exclude)

    def counter_rates(self, counters):
        for phase, window in counters["windows"].items():
            if phase not in ("whole_training", "steady_state"):
                continue
            for key, value in window["rates"].items():
                if value is not None:
                    self.record(f"counters/{phase}/{key}", value)


def save_checkpoint(model: DQN, target: Path) -> dict:
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".checkpoint.", suffix=".zip")
    with cleanup_on_exit("remove temporary checkpoint", lambda: Path(name).unlink(missing_ok=True)):
        os.close(fd)
        model.save(name)
        with open(name, "rb") as checkpoint:
            os.fsync(checkpoint.fileno())
        os.replace(name, target)
    return {"path": target.name, "sha256": digest(target)}


def update_statistics(decisions: int, updates: int, batch_size: int) -> dict:
    samples = updates * batch_size
    return {
        "optimizer_updates_per_decision": updates / decisions if decisions else None,
        "replay_samples_drawn": samples,
        "replay_samples_per_decision": samples / decisions if decisions else None,
    }


def train_reference(run, config: dict, seeds: dict, *, tensorboard: bool = False,
                    profile: ProfileOptions | None = None, save_learner_state: bool = False,
                    save_replay_state: bool = False, save_continuation_state: bool = False,
                    checkpoint_policy=None, resume_source=None):
    if save_replay_state and not save_learner_state:
        raise ValueError("replay checkpoint saving requires learner-state saving")
    if save_continuation_state and not save_learner_state:
        raise ValueError("continuation checkpoint saving requires learner-state saving")
    options = dict(save_learner_state=save_learner_state, save_replay_state=save_replay_state,
                   save_continuation_state=save_continuation_state, checkpoint_policy=checkpoint_policy,
                   resume_source=resume_source)
    if profile is None:
        return _train_reference(run, config, seeds, tensorboard, **options)
    profiler = StageProfiler(profile, resources=ResourceTelemetry(profile.min_headroom_percent))
    try:
        _train_reference(run, config, seeds, tensorboard, profiler, **options)
    except BaseException as error:
        with preserve_primary_error("write partial profile", error):
            profiler.write(run, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise
    profiler.write(run, "completed")


def _train_reference(run, config, seeds, tensorboard, profiler=None, *, save_learner_state, save_replay_state,
                     save_continuation_state, checkpoint_policy, resume_source):
    requested = config["budget"]["decisions"]
    run.phase("training", status="running", requested_decisions=requested, decisions=0,
              vector_steps=0, optimizer_updates=0, ale_frames=None)
    seed_process(seeds, "train")
    model = restored = resume_rng = None
    inherited_decisions = inherited_updates = 0
    inherited_frames = inherited_samples = 0
    if resume_source is None:
        env, effective, ale = make_env(config["protocol"], training=True, env_seed=seeds["train_env"],
                                       action_seed=seeds["train_action"], observation_seed=seeds["train_observation"])
    else:
        source, mode, effective = resume_source
        learner_resume = mode == "learner_resume"
        prior_rng = process_rng_state()
        restored = load_learner_checkpoint(
            source, replay_mode="preserve" if learner_resume else "auto",
            restore_rng=learner_resume, weights_restart=not learner_resume,
        )
        model = restored.model
        env, ale = model.get_env(), restored.ale
        if learner_resume:
            resume_rng = process_rng_state()
            set_process_rng_state(prior_rng)
            inherited_decisions, inherited_updates = model.num_timesteps, model._n_updates
            inherited_frames = restored.continuation_counters["emulator_frames"]
            inherited_samples = restored.continuation_counters["sampled_transitions"]
    frames = ale_counter(ale)
    logger = None
    tally = None
    walls = (None, None)
    learned = False
    counters = None

    def report():
        after_frames = frames.read()
        lanes = model.n_envs if model is not None else getattr(env, "num_envs", 1)
        decisions = model.num_timesteps - inherited_decisions if model is not None else 0
        updates = tally.completed if tally is not None else 0
        sampled = sample_source = None
        if profiler is not None:
            # A successful environment step can be observed before SB3 records
            # its timesteps if the profiler fails on exit from that step.
            decisions = max(decisions, profiler.counts["real_agent_decisions"])
            sampled = profiler.counts["sampled_transitions"]
            sample_source = "observed_replay_batch_rows"
        elif learned and type(model.replay_buffer) in (ReplayBuffer, NStepReplayBuffer):
            sampled = updates * model.batch_size
            sample_source = "derived_completed_updates_times_pinned_fixed_batch"
        start = dense_snapshot(decisions=0, lanes=lanes, frames=0 if after_frames is not None else None,
                               updates=0, transitions=0 if sampled is not None else None)
        end = dense_snapshot(decisions=decisions, lanes=lanes, frames=after_frames,
                             updates=updates, transitions=sampled)
        first, last = walls
        windows = {"whole_training": counter_window(start, end, None if last is None else last - first,
                                                     status="completed" if learned else "partial")}
        if profiler is not None:
            for phase, values in profiler.phases.items():
                if "counter_window" in values:
                    windows[phase] = values["counter_window"]
        return counter_contract(windows, effective, lanes=lanes,
                                batch_size=model.batch_size if model is not None else None,
                                train_freq=model.train_freq.frequency if model is not None else None,
                                gradient_steps=model.gradient_steps if model is not None else None,
                                sample_source=sample_source, optimizer_source="optimizer_step_post_hook")

    def finalize_counters():
        if profiler is not None and not learned:
            profiler.finish()
        final_counters = report() if counters is None else counters
        whole = final_counters["windows"]["whole_training"]
        counts, rates = whole["counts"], whole["rates"]
        loss = logger.last_loss if logger is not None else None
        run.phase("training", counters=final_counters, **cumulative(counts), ale_frames_include_reset_work=True,
                  last_loss=loss if loss is not None and math.isfinite(loss) else None,
                  optimizer_updates_per_decision=rates["optimizer_updates_per_real_decision"],
                  replay_samples_per_decision=rates["sampled_transitions_per_real_decision"])

    def cumulative(counts):
        def add(base, current):
            return None if base is None or current is None else base + current

        lanes = model.n_envs if model is not None else 1
        return dict(decisions=inherited_decisions + counts["real_agent_decisions"],
                    vector_steps=inherited_decisions // lanes + counts["vector_steps"],
                    optimizer_updates=inherited_updates + counts["optimizer_updates"],
                    ale_frames=add(inherited_frames, counts["emulator_frames"]),
                    replay_samples_drawn=add(inherited_samples, counts["sampled_transitions"]))

    def save_recovery(trigger):
        # This hook is entered after SB3 has completed the previous update.
        if model.num_timesteps == inherited_decisions:
            if trigger == "interrupt":
                run.phase("training", interruption_checkpoint="skipped_no_new_decisions")
            return
        if model.num_timesteps == store.last_decisions:
            if trigger == "interrupt":
                run.phase("training", interruption_checkpoint="existing_checkpoint_at_boundary")
            return
        decisions, updates = model.num_timesteps, model._n_updates
        threshold = store.due(dict(decisions=decisions, optimizer_updates=updates)) if trigger == "periodic" else None
        if trigger == "periodic" and threshold is None:
            return
        counts = cumulative(dict(
            real_agent_decisions=decisions - inherited_decisions,
            vector_steps=model._n_calls - inherited_decisions // model.n_envs,
            optimizer_updates=updates - inherited_updates, emulator_frames=frames.read(),
            sampled_transitions=(updates - inherited_updates) * model.batch_size,
        ))
        with profiler.stage("checkpoint_io") if profiler else nullcontext():
            store.save(counts, trigger, threshold, model, config, effective, seeds)

    def record_resume():
        sections = restored.sections if resume_rng is not None else {
            "online_network": "restored", "target_network": "initialized_from_online",
            "optimizer": "restarted", "rng": "restarted", "action_space_rng": "restarted",
            "schedules": "restarted", "replay": "empty", "sampler": "restarted",
        }
        run.data["resume"].update(achieved_mode=mode, environment_reset=True, sections=sections,
                                  original_horizon=requested, inherited_decisions=inherited_decisions,
                                  inherited_updates=inherited_updates, inherited_ale_frames=inherited_frames,
                                  inherited_replay_samples=inherited_samples)
        run.flush()

    def close_logger():
        if logger is not None:
            with profiler.stage("logging") if profiler else nullcontext():
                logger.close()

    with (
        cleanup_on_exit("close training environment", env.close),
        cleanup_on_exit("close training logger", close_logger),
        cleanup_on_exit("finalize training counters", finalize_counters),
    ):
        run.phase("training", protocol=effective)
        if resume_rng is not None and (model._total_timesteps != requested or inherited_decisions >= requested
                                       or inherited_decisions % model.train_freq.frequency):
            raise ValueError("learner resume requires an unexhausted original horizon and a complete rollout boundary")
        if checkpoint_policy is not None:
            # A recovery policy always requires replay that this adapter can preserve.
            if model is not None:
                check_replay_layout(model.replay_buffer)
        if profiler is not None:
            profiler.capture_memory("model_construction", "before")
        if model is None:
            model = build_model(env, config)
            if checkpoint_policy is not None:
                check_replay_layout(model.replay_buffer)
        if profiler is not None:
            profiler.capture_storage(model, "initial")
            profiler.capture_memory("model_construction", "after")
        run.phase("training", model_widths=reference_model_widths(
            model, sb3_width_settings(config["model"])["d_model"],
        ))
        run.phase("training", dropout=reference_model_dropout(model, config))
        run.phase("training", initialization=model.q_net.features_extractor.cnn.initialization_diagnostics())
        if tensorboard:
            base = configure(str(run.path / "tensorboard"), ["tensorboard"])
            logger = LossLogger(base.get_dir(), base.output_formats)
        else:
            logger = LossLogger(None, [])
        model.set_logger(logger)
        if profiler is not None:
            profiler.counter_frames = frames
            profiler.counter_lanes = model.n_envs
        store = CheckpointStore(run, checkpoint_policy) if checkpoint_policy is not None else None
        if store is not None:
            store.due(dict(decisions=inherited_decisions, optimizer_updates=inherited_updates))
        boundary = RecoveryBoundary(store=store, profiler=profiler, save=save_recovery, rng=resume_rng,
                                    on_start=record_resume if restored is not None else None)
        boundary_hook = boundary.completed_cycle if store is not None else None
        learn_options = {}
        if store is not None or restored is not None:
            learn_options["callback"] = boundary
        if resume_rng is not None:
            learn_options["reset_num_timesteps"] = False
        with observe_optimizer(model.policy.optimizer) as tally, boundary.defer_interrupt():
            start_ns = perf_counter_ns()
            try:
                with (instrument_dqn(model, profiler, checkpoint_boundary=boundary_hook)
                      if profiler is not None else nullcontext()):
                    model.learn(total_timesteps=requested - inherited_decisions, **learn_options)
                if store is not None and profiler is None:
                    boundary.completed_cycle()
                learned = True
            except KeyboardInterrupt as error:
                if store is not None and not boundary.handled_interrupt:
                    with preserve_primary_error("record unsafe checkpoint boundary", error):
                        run.phase("training", interruption_checkpoint="skipped_no_completed_boundary")
                raise
            finally:
                walls = start_ns, perf_counter_ns()
        if profiler is not None:
            profiler.advance("finalization")
            profiler.capture_storage(model, "final")
        if model.num_timesteps != requested or tally.completed <= 0:
            raise RuntimeError("training did not reach the requested horizon with an optimizer update")
        if tally.completed != model._n_updates - inherited_updates:
            raise RuntimeError("completed optimizer steps disagree with SB3's learner update count")
        if profiler is not None and (profiler.counts["optimizer_updates"] != tally.completed
                                     or profiler.counts["real_agent_decisions"] != model.num_timesteps - inherited_decisions):
            raise RuntimeError("profile counters disagree with completed training operations")
        if any(not p.isfinite().all().item() for net in (model.q_net, model.q_net_target) for p in net.parameters()):
            raise FloatingPointError("nonfinite checkpoint parameters")
        counters = report()
        if tensorboard:
            # SB3 ordinarily dumps on episode boundaries, which short runs may never reach.
            with profiler.stage("logging") if profiler else nullcontext():
                logger.counter_rates(counters)
                logger.dump(step=model.num_timesteps)
        with profiler.stage("checkpoint_io") if profiler else nullcontext():
            # SB3 saves algorithm attributes with the model. A Discrete space
            # alone cannot identify what each action index meant during training.
            if "actions" in effective:
                model.atari_action_meanings = effective["actions"]
            checkpoint = save_checkpoint(model, run.path / "checkpoint.zip")

    # The evaluator can use this reference even if the optional write fails.
    run.phase("training", status="completed", checkpoint=checkpoint)
    if save_learner_state:
        try:
            with profiler.stage("checkpoint_io") if profiler else nullcontext():
                learner_checkpoint = save_learner_checkpoint(
                    model, run.path / LEARNER_CHECKPOINT_NAME, run_id=run.path.name,
                    config=config, protocol=effective, seeds=seeds, save_replay_state=save_replay_state,
                    save_continuation_state=save_continuation_state,
                    training_counts=dict(emulator_frames=run.data["training"]["ale_frames"],
                                         sampled_transitions=run.data["training"]["replay_samples_drawn"]),
                )
        except BaseException as error:
            with preserve_primary_error("record learner checkpoint failure", error):
                run.phase("training", learner_checkpoint_error=error_reason(error))
            raise
        run.phase("training", learner_checkpoint=learner_checkpoint)
