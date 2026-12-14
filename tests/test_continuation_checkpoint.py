"""Exercise the v3 checkpoint at a real update boundary before training ends."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
from stable_baselines3.common.callbacks import BaseCallback
import torch

from atari_rl import learner_checkpoint, training
from atari_rl.artifacts import Run, atomic_json, digest
from atari_rl.config import seeds_for
from atari_rl.continuation_checkpoint import process_rng_state, set_process_rng_state
from test_profiling import Images, assert_exact, toy_config


def make_images(protocol, *, training, env_seed, action_seed, observation_seed):
    env = Images()
    env.action_space.seed(action_seed)
    return env, protocol, None


class CheckpointBoundary(Exception):
    pass


class StopAfterUpdate(BaseCallback):
    def _on_rollout_start(self):
        if self.num_timesteps == 4:
            raise CheckpointBoundary

    def _on_step(self):
        return True


def next_state(model):
    """Record the next draws, replay batch and an actual scheduled target sync."""
    model.set_logger(training.LossLogger(None, []))
    obs = np.zeros(model.observation_space.shape, dtype=np.uint8)
    draws = {
        "python": [random.gauss(0, 1), random.random()],
        "numpy": [np.random.normal(), np.random.random()],
        "torch": torch.rand(5).tolist(),
        "actions": [int(model.action_space.sample()) for _ in range(8)],
        "predictions": [int(model.predict(obs, deterministic=False)[0]) for _ in range(8)],
    }
    batch = model.replay_buffer.sample(8)
    batch_hashes = [hashlib.sha256(value.numpy().tobytes()).hexdigest() for value in batch if value is not None]
    before = [p.detach().clone() for p in model.q_net_target.parameters()]
    model.num_timesteps += 1
    model._update_current_progress_remaining(model.num_timesteps, model._total_timesteps)
    model._on_step()
    assert any(not torch.equal(p, old) for p, old in zip(model.q_net_target.parameters(), before, strict=True))
    for online, target in zip(model.q_net.parameters(), model.q_net_target.parameters(), strict=True):
        assert torch.equal(online, target)
    return {
        "draws": draws, "batch": batch_hashes, "vector_steps": model._n_calls,
        "progress": model._current_progress_remaining, "epsilon": model.exploration_rate,
        "lr": model.lr_schedule(model._current_progress_remaining),
        "optimizer_updates": model._n_updates,
    }


def check_in_fresh_process(run_dir):
    learner_checkpoint.make_env = make_images
    restored = learner_checkpoint.load_learner_checkpoint(run_dir, replay_mode="preserve", restore_rng=True)
    model = restored.model
    try:
        assert restored.sections["rng"] == restored.sections["schedules"] == "restored"
        assert restored.sections["action_space_rng"] == "restored"
        assert restored.sections["cuda_rng"] == "not_applicable"
        assert restored.sections["environment_rng"] == "not_captured"
        assert (model._total_timesteps, model.num_timesteps, model._n_calls, model._n_updates) == (16, 4, 4, 2)
        assert model._current_progress_remaining == 0.75
        assert model.exploration_rate == model.exploration_schedule(0.75)
        assert model.policy.optimizer.param_groups[0]["lr"] == model.lr_schedule(0.75)
        assert restored.continuation_counters == {"target_updates": 0, "emulator_frames": None, "sampled_transitions": 4}
        assert next_state(model) == json.loads((run_dir / "expected.json").read_text())
    finally:
        model.get_env().close()


@pytest.fixture(scope="module")
def boundary(tmp_path_factory):
    prior = process_rng_state()
    config = toy_config()
    config["budget"]["decisions"] = 16
    config["dqn"].update(target_update_interval=5, exploration_fraction=0.75,
                         exploration_initial_eps=1.0, exploration_final_eps=0.25)
    seeds = seeds_for(42)
    training.seed_process(seeds, "train")
    env, protocol, _ = make_images(config["protocol"], training=True, env_seed=seeds["train_env"],
                                   action_seed=seeds["train_action"], observation_seed=seeds["train_observation"])
    model = training.build_model(env, config)
    model.set_logger(training.LossLogger(None, []))
    root = tmp_path_factory.mktemp("continuation")
    try:
        with pytest.raises(CheckpointBoundary):
            model.learn(total_timesteps=16, callback=StopAfterUpdate())
        assert model._n_updates == 2
        # Leave the second Gaussian draw cached in each legacy RNG.
        random.gauss(0, 1)
        np.random.normal()
        for name, replay, continuation in (("complete", True, True), ("learner-only", False, True),
                                           ("legacy", False, False), ("legacy-replay", True, False)):
            with Run(root / name, {"config": config, "seeds": seeds}) as run:
                ref = learner_checkpoint.save_learner_checkpoint(
                    model, run.path / "learner-state.pt", run_id=name, config=config, protocol=protocol, seeds=seeds,
                    save_replay_state=replay, save_continuation_state=continuation,
                    training_counts={"sampled_transitions": 4},
                )
                run.phase("training", status="completed", protocol=protocol, decisions=4, vector_steps=4,
                          optimizer_updates=2, ale_frames=None, replay_samples_drawn=4, learner_checkpoint=ref)
                run.phase("evaluation", status="completed")
                run.complete()
        atomic_json(root / "complete" / "expected.json", next_state(model))
        return root
    finally:
        model.get_env().close()
        set_process_rng_state(prior)


def test_continuation_restore_matches_next_draws_in_fresh_process(boundary):
    script = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
              "from test_continuation_checkpoint import check_in_fresh_process; "
              "check_in_fresh_process(Path(sys.argv[2]))")
    subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve().parent),
                    str(boundary / "complete")], check=True, timeout=60)


@pytest.mark.parametrize("name,version,replay", [("learner-only", 3, "not_captured"),
                                                ("legacy", 1, "not_captured"), ("legacy-replay", 2, "restored")])
def test_continuation_inspection_and_legacy_compatibility(boundary, monkeypatch, name, version, replay):
    def consume_rng(*args, **kwargs):
        random.random()
        np.random.random()
        torch.rand(1)
        return make_images(*args, **kwargs)

    monkeypatch.setattr(learner_checkpoint, "make_env", consume_rng if version == 3 else make_images)
    before = process_rng_state()
    run_dir = boundary / name
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["training"]["learner_checkpoint"]["checkpoint_version"] == version
    restored = learner_checkpoint.load_learner_checkpoint(run_dir)
    try:
        assert_exact(process_rng_state(), before)
        assert restored.sections["replay"] == replay
        assert restored.sections["rng"] == ("available" if version == 3 else "not_captured")
        if version != 3:
            with pytest.raises(ValueError, match="no saved RNG"):
                learner_checkpoint.load_learner_checkpoint(run_dir, restore_rng=True)
    finally:
        restored.model.get_env().close()


@pytest.mark.parametrize("defect,error", [("missing", "RNG section"), ("python", "Python RNG"),
                                          ("numpy", "NumPy global RNG"), ("torch", "Torch CPU RNG"),
                                          ("action", "action-space PCG64"), ("progress", "schedule horizon"),
                                          ("frames", "emulator_frames")])
def test_invalid_continuation_leaves_caller_streams_untouched(boundary, tmp_path, monkeypatch, defect, error):
    source = boundary / "learner-only"
    manifest = json.loads((source / "manifest.json").read_text())
    payload = torch.load(source / "learner-state.pt", weights_only=True)
    if defect == "missing":
        del payload["sections"]["rng"]
    elif defect == "python":
        payload["sections"]["rng"]["state"]["python"] = (3, (), None)
    elif defect == "numpy":
        payload["sections"]["rng"]["state"]["numpy_global"] = ("MT19937", [], 0, 0, 0.0)
    elif defect == "torch":
        payload["sections"]["rng"]["state"]["torch_cpu"] = torch.zeros(1, dtype=torch.uint8)
    elif defect == "action":
        payload["sections"]["rng"]["state"]["action_space"]["state"]["inc"] = -1
    elif defect == "progress":
        payload["sections"]["schedules"]["state"]["progress_remaining"] = 0.125
    else:
        payload["sections"]["schedules"]["state"]["emulator_frames"] = 99
    path = tmp_path / "learner-state.pt"
    torch.save(payload, path)
    manifest["training"]["learner_checkpoint"]["sha256"] = digest(path)
    atomic_json(tmp_path / "manifest.json", manifest)

    closed = []

    def consume_rng(*args, **kwargs):
        random.random()
        np.random.random()
        torch.rand(1)
        env, protocol, ale = make_images(*args, **kwargs)
        monkeypatch.setattr(env, "close", lambda: closed.append(True))
        return env, protocol, ale

    monkeypatch.setattr(learner_checkpoint, "make_env", consume_rng)
    before = process_rng_state()
    with pytest.raises(ValueError, match=error):
        learner_checkpoint.load_learner_checkpoint(tmp_path, restore_rng=True)
    assert_exact(process_rng_state(), before)
    assert closed == ([True] if defect in ("progress", "frames") else [])
