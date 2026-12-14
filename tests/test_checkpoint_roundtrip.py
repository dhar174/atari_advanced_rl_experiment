
"""Gate 1 roundtrip of the next stock SB3 update on the pinned CPU adapter."""

from copy import deepcopy
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from stable_baselines3.dqn import dqn

from atari_rl import learner_checkpoint, training
from atari_rl.artifacts import Run
from atari_rl.config import seeds_for
from atari_rl.continuation_checkpoint import capture_rng_state, process_rng_state, set_process_rng_state
from test_continuation_checkpoint import CheckpointBoundary, StopAfterUpdate, make_images
from test_profiling import assert_exact, toy_config


def build_boundary(config, seeds):
    training.seed_process(seeds, "train")
    env, _, _ = make_images(config["protocol"], training=True, env_seed=seeds["train_env"],
                            action_seed=seeds["train_action"], observation_seed=seeds["train_observation"])
    model = training.build_model(env, config)
    model.set_logger(training.LossLogger(None, []))
    try:
        model.learn(total_timesteps=16, callback=StopAfterUpdate())
    except CheckpointBoundary:
        assert model.replay_buffer.full and model.replay_buffer.pos == 1
        assert model.policy.optimizer.state_dict()["state"]
        assert any(not torch.equal(a, b) for a, b in zip(
            model.q_net.parameters(), model.q_net_target.parameters(), strict=True,
        ))
        return model
    raise AssertionError("the diagnostic failed to reach its checkpoint boundary")


def perform_next_update(model, *, fixed):
    model.set_logger(training.LossLogger(None, []))
    replay = model.replay_buffer
    sampled, intermediate, q_values = [], [], []
    original_sample = replay.sample
    original_loss = dqn.F.smooth_l1_loss

    def sample(batch_size, **kwargs):
        if fixed:
            batch = replay._get_samples(np.array([0, 1]), **kwargs)
        else:
            batch = original_sample(batch_size, **kwargs)
        sampled.extend(batch)
        return batch

    def observe_loss(current, target, *args, **kwargs):
        intermediate.extend([current.detach().clone(), target.detach().clone()])
        return original_loss(current, target, *args, **kwargs)

    def observe_values(_module, _input, output):
        q_values.append(output.detach().clone())

    # Advance the counters and stock target schedule over the same declared
    # boundary. Both paths then train on the saved replay, without env steps.
    draws = (random.random(), np.random.random(), torch.rand(3), int(model.action_space.sample()))
    model.num_timesteps += 1
    model._update_current_progress_remaining(model.num_timesteps, model._total_timesteps)
    before_target = deepcopy(model.q_net_target.state_dict())
    model._on_step()
    assert any(not torch.equal(value, before_target[key]) for key, value in model.q_net_target.state_dict().items())
    with (
        model.q_net.register_forward_hook(observe_values),
        model.q_net_target.register_forward_hook(observe_values),
        patch.object(replay, "sample", sample),
        patch.object(dqn.F, "smooth_l1_loss", observe_loss),
    ):
        model.train(gradient_steps=1, batch_size=model.batch_size)

    return dict(
        policy=deepcopy(model.policy.state_dict()), optimizer=deepcopy(model.policy.optimizer.state_dict()),
        batch=tuple(sampled), q_values=q_values, td=intermediate, loss=model.logger.last_loss, draws=draws,
        counters=(model.num_timesteps, model._n_calls, model._n_updates, model._episode_num),
        schedule=(model._total_timesteps, model._current_progress_remaining, model.exploration_rate,
                  model.policy.optimizer.param_groups[0]["lr"]),
        rng=capture_rng_state(model), replay=(replay.pos, replay.full, replay.size(), *(
            torch.from_numpy(getattr(replay, name).copy()) for name in (
                "observations", "next_observations", "actions", "rewards", "dones", "timeouts",
            )
        )),
    )


def verify_in_fresh_process(path):
    learner_checkpoint.make_env = make_images
    torch.set_num_threads(2)
    expected = torch.load(path / "control.pt", map_location="cpu", weights_only=True)
    for name, fixed in (("fixed", True), ("sampled", False)):
        restored = learner_checkpoint.load_learner_checkpoint(path, replay_mode="preserve", restore_rng=True)
        try:
            actual = perform_next_update(restored.model, fixed=fixed)
            assert_exact(actual, expected[name])
        finally:
            restored.model.get_env().close()


@pytest.fixture(scope="module")
def checkpoint_controls(tmp_path_factory):
    prior = process_rng_state()
    config = toy_config()
    config["budget"].update(decisions=16, buffer_size=3)
    config["dqn"].update(target_update_interval=5, exploration_fraction=0.75,
                         exploration_initial_eps=1.0, exploration_final_eps=0.25)
    seeds = seeds_for(42)
    path = tmp_path_factory.mktemp("roundtrip") / "checkpoint"
    controls = {}
    try:
        for name, fixed in (("fixed", True), ("sampled", False)):
            control = build_boundary(config, seeds)
            try:
                controls[name] = perform_next_update(control, fixed=fixed)
            finally:
                control.get_env().close()
        saved = build_boundary(config, seeds)
        try:
            with Run(path, {"config": config, "seeds": seeds}) as run:
                ref = learner_checkpoint.save_learner_checkpoint(
                    saved, path / "learner-state.pt", run_id=path.name, config=config,
                    protocol=config["protocol"], seeds=seeds, save_replay_state=True, save_continuation_state=True,
                    training_counts={"sampled_transitions": 4},
                )
                run.phase("training", status="completed", protocol=config["protocol"], decisions=4, vector_steps=4,
                          optimizer_updates=2, ale_frames=None, replay_samples_drawn=4, learner_checkpoint=ref)
                run.phase("evaluation", status="completed")
                run.complete()
            torch.save(controls, path / "control.pt")
        finally:
            saved.get_env().close()
        return path, controls
    finally:
        set_process_rng_state(prior)


def test_gate1_checkpoint_next_update_in_fresh_cpu_process(checkpoint_controls):
    path, _ = checkpoint_controls
    script = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
              "from test_checkpoint_roundtrip import verify_in_fresh_process; "
              "verify_in_fresh_process(Path(sys.argv[2]))")
    subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve().parent), str(path)],
                   check=True, timeout=60)


@pytest.mark.parametrize(("defect", "category"), [
    ("adam", "optimizer"), ("torch", "policy"), ("numpy", "draws"), ("python", "draws"),
    ("action_rng", "rng"), ("schedule", "schedule"), ("update_count", "counters"), ("rewards", "td"),
    ("cursor", "replay"),
])
def test_gate1_next_update_detects_lost_state(checkpoint_controls, monkeypatch, defect, category):
    path, controls = checkpoint_controls
    monkeypatch.setattr(learner_checkpoint, "make_env", make_images)
    prior = process_rng_state()
    restored = learner_checkpoint.load_learner_checkpoint(path, replay_mode="preserve", restore_rng=True)
    model = restored.model
    try:
        if defect == "adam":
            model.policy.optimizer.state.clear()
        elif defect == "torch":
            torch.manual_seed(111)
        elif defect == "numpy":
            np.random.seed(111)
        elif defect == "python":
            random.seed(111)
        elif defect == "action_rng":
            model.action_space.seed(111)
        elif defect == "schedule":
            model._total_timesteps += 4
        elif defect == "update_count":
            model._n_updates = 0
        elif defect == "rewards":
            model.replay_buffer.rewards[:] = 19
        elif defect == "cursor":
            model.replay_buffer.pos = 0
        actual = perform_next_update(model, fixed=True)
        with pytest.raises(AssertionError):
            assert_exact(actual[category], controls["fixed"][category])
    finally:
        model.get_env().close()
        set_process_rng_state(prior)
