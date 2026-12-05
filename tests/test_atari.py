import numpy as np
import pytest

from atari_rl.config import load_config, seeds_for
from atari_rl.protocol import make_env


@pytest.mark.atari
@pytest.mark.parametrize("profile,sticky", [("legacy", 0.0), ("modern", 0.25)])
@pytest.mark.parametrize("training", [True, False])
def test_real_protocol(profile, sticky, training):
    spec = load_config("configs/assault.toml", profile, "smoke")["protocol"]
    env, effective, ale = make_env(spec, training=training, env_seed=43, action_seed=44, observation_seed=45)
    try:
        assert effective["rom_sha256"] == "d32ca4dd9e849af7b776bc73bf464468839ddab66d7e6efacf877fe6eb841dc2"
        assert effective["sticky_probability"] == sticky
        assert effective["life_loss_terminal"] == training
        assert effective["clip_reward"] == training
        assert effective["frameskip"] == 1 and effective["repeat"] == 4
        obs = env.reset()
        assert obs.shape == (1, 4, 84, 84) and obs.dtype.name == "uint8"
        start = ale.getFrameNumber()
        step = env.step([0])
        assert len(step) == 4 and ale.getFrameNumber() - start == 4
    finally:
        env.close()


@pytest.mark.atari
@pytest.mark.parametrize("training", [True, False])
def test_zero_noop_starts_are_supported(training):
    spec = load_config("configs/assault.toml", "legacy", "smoke")["protocol"]
    env, effective, _ = make_env({**spec, "noop_max": 0}, training=training,
                                 env_seed=1, action_seed=2, observation_seed=3)
    try:
        assert "NoopResetEnv" not in effective["wrappers_outer_to_inner"]
        assert effective["noop_max"] == 0
        assert env.reset().shape == (1, 4, 84, 84)
    finally:
        env.close()


@pytest.mark.atari
@pytest.mark.parametrize('profile', ['legacy', 'modern'])
def test_real_timeout_bootstrap_uses_current_terminal_frame(profile):
    from atari_rl.counters import ale_counter

    spec = load_config("configs/assault.toml", profile, "smoke")["protocol"]
    spec = {**spec, "max_ale_frames": 27}
    seed = seeds_for(42)
    finals = []
    for training in (True, False):
        env, protocol, ale = make_env(spec, training=training, env_seed=seed["train_env"],
                                      action_seed=seed["train_action"],
                                      observation_seed=seed["train_observation"])
        try:
            counter = ale_counter(ale)
            env.reset()
            action = np.array([protocol["actions"].index("RIGHT")])
            prior, _, dones, _ = env.step(action)
            assert not dones[0]
            assert ale.getFrameNumber() == 26
            _, _, dones, infos = env.step(action)
            assert dones[0] and infos[0]["TimeLimit.truncated"]
            assert counter.read() == ale.getFrameNumber()
            assert counter.read() > 27  # Includes vector auto-reset work.
            terminal = infos[0]["terminal_observation"]
            assert np.any(terminal[-1] != prior[0, -1])
            finals.append(terminal)
        finally:
            env.close()
    np.testing.assert_array_equal(*finals)


@pytest.mark.atari
def test_tensorboard_flushes_after_short_training(monkeypatch, tmp_path):
    from stable_baselines3.common.logger import KVWriter, Logger
    from atari_rl import training
    from atari_rl.artifacts import Run

    writes = []

    class Recorder(KVWriter):
        def write(self, key_values, key_excluded, step=0):
            writes.append((step, key_values.copy()))

        def close(self):
            pass

    monkeypatch.setattr(training, "configure", lambda folder, _: Logger(folder, [Recorder()]))
    config = load_config("configs/assault.toml", "legacy", "smoke")
    config["budget"].update(learning_starts=3, decisions=4)
    config["dqn"]["batch_size"] = 1
    with Run(tmp_path / "run", {}) as run:
        training.train_reference(run, config, seeds_for(42), tensorboard=True)
        assert run.data["training"]["optimizer_updates"] == 1
        run.phase("evaluation", status="completed")
        run.complete()
    assert any(step == 4 and np.isfinite(values["train/loss"])
               for step, values in writes if "train/loss" in values)
    assert any('counters/whole_training/real_agent_decisions_per_second' in values for _, values in writes)
    assert not any('time/fps' in values for _, values in writes)
