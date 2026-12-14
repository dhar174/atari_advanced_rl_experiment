import numpy as np
import gymnasium as gym
import pytest


class EndingPixels(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (2, 2, 3), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, last_step, truncated):
        self.last_step = last_step
        self.truncated = truncated

    def reset(self, *, seed=None, options=None):
        self.tick = 0
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    def step(self, action):
        self.tick += 1
        done = self.tick == self.last_step
        return (np.full(self.observation_space.shape, self.tick, dtype=np.uint8), 1.,
                done and not self.truncated, done and self.truncated, {})


@pytest.mark.parametrize("last_step", [5, 6, 7, 8])
@pytest.mark.parametrize("truncated", [True, False])
def test_last_ale_repeat_has_only_current_frames(last_step, truncated):
    from atari_rl.protocol import ActionRepeat

    env = ActionRepeat(EndingPixels(last_step, truncated), skip=4)
    env.reset()
    obs, reward, terminated, cut, _ = env.step(0)
    assert obs.min() == 4 and reward == 4 and not (terminated or cut)
    obs, reward, terminated, cut, _ = env.step(0)
    assert obs.min() == last_step and reward == last_step - 4
    assert terminated == (not truncated) and cut == truncated


_BOUNDARY_SPEC = {"noop_max": 0, "repeat": 4, "screen_size": 84}


class AtariBoundary(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (2, 2, 3), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, lives_after, terminated, truncated):
        self.ale = self
        self.lives_after = lives_after
        self.terminated = terminated
        self.truncated = truncated
        self.reset_count = 0

    def get_action_meanings(self):
        return ["NOOP", "LEFT"]

    def lives(self):
        return self.remaining_lives

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_count += 1
        self.tick = 0
        self.remaining_lives = 3
        return np.full(self.observation_space.shape, 11 * self.reset_count, dtype=np.uint8), {}

    def step(self, action):
        self.tick += 1
        if self.tick == 4:
            self.remaining_lives = self.lives_after
            final = np.full(self.observation_space.shape, 77, dtype=np.uint8)
            return final, 1., self.terminated, self.truncated, {}
        return np.full(self.observation_space.shape, 33, dtype=np.uint8), 0., False, False, {}


@pytest.mark.parametrize(
    "lives_after,terminated,truncated,bootstrap_stop,reset_count",
    [
        pytest.param(2, False, False, 1, 1, id="life-loss"),
        pytest.param(3, False, True, 0, 2, id="timeout"),
        pytest.param(2, False, True, 0, 2, id="life-loss-and-timeout"),
        pytest.param(0, True, False, 1, 2, id="game-over"),
        pytest.param(0, True, True, 1, 2, id="game-over-and-timeout"),
    ],
)
def test_atari_training_boundary_replay_mask(lives_after, terminated, truncated, bootstrap_stop, reset_count):
    from stable_baselines3 import DQN
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

    from atari_rl.protocol import ReferenceAtariWrapper

    raw = AtariBoundary(lives_after, terminated, truncated)
    vector = DummyVecEnv([lambda: ReferenceAtariWrapper(raw, spec=_BOUNDARY_SPEC, training=True)])
    env = VecTransposeImage(VecFrameStack(vector, n_stack=4, channels_order="last"))
    try:
        model = DQN(
            "MlpPolicy", env, learning_starts=2, train_freq=1, buffer_size=2,
            policy_kwargs={"net_arch": []}, seed=7, device="cpu",
        )
        model.learn(total_timesteps=1)

        replay = model.replay_buffer
        assert replay.size() == 1
        assert replay.dones[0, 0] == 1
        assert replay.timeouts[0, 0] == (truncated and not terminated)
        transition = replay.sample(1)
        assert transition.dones.item() == bootstrap_stop
        assert transition.next_observations[0, :, 0, 0].tolist() == [0, 0, 11, 77]
        assert raw.reset_count == reset_count
    finally:
        env.close()


def test_atari_evaluation_continues_after_nonfinal_life_loss():
    from atari_rl.protocol import ReferenceAtariWrapper

    raw = AtariBoundary(lives_after=2, terminated=False, truncated=False)
    env = ReferenceAtariWrapper(raw, spec=_BOUNDARY_SPEC, training=False)
    try:
        env.reset()
        _, _, terminated, truncated, _ = env.step(0)
        assert raw.lives() == 2
        assert not terminated and not truncated
    finally:
        env.close()


def test_start_vocabulary_and_observed_ratios():
    from atari_rl.artifacts import StartKind
    from atari_rl.training import update_statistics

    assert {item.value for item in StartKind} == {"fresh", "warm_restart", "learner_resume", "exact_resume"}
    assert update_statistics(64, 8, 32) == {
        "optimizer_updates_per_decision": 0.125,
        "replay_samples_drawn": 256,
        "replay_samples_per_decision": 4.0,
    }
    assert update_statistics(0, 0, 32)["optimizer_updates_per_decision"] is None


def test_env_setup_preserves_error_if_vector_close_fails(monkeypatch):
    from types import SimpleNamespace

    from atari_rl import protocol
    from atari_rl.config import load_config

    spec = load_config("configs/assault.toml", "modern", "smoke")["protocol"]
    setup_error = RuntimeError("frame stack setup failed")

    def fail_setup(*_args, **_kwargs):
        raise setup_error

    def fail_close():
        raise OSError("vector close failed")

    monkeypatch.setattr(protocol, "make_vec_env", lambda *_args, **_kwargs: SimpleNamespace(close=fail_close))
    monkeypatch.setattr(protocol, "VecFrameStack", fail_setup)

    with pytest.raises(RuntimeError, match="frame stack setup failed") as raised:
        protocol.make_env(spec, training=True, env_seed=1, action_seed=2, observation_seed=3)
    assert raised.value is setup_error
    assert any("OSError: vector close failed" in note for note in raised.value.__notes__)


@pytest.mark.parametrize("decisions,frequency", [(65, 4), (64, 0), (64, -4), (64, 2.0)])
def test_invalid_rollout_horizons_fail_before_training(tmp_path, decisions, frequency):
    from pathlib import Path
    from atari_rl.config import load_config

    base = Path("configs/assault.toml").read_text()
    path = tmp_path / "assault.toml"
    path.write_text(base.replace("decisions = 64", f"decisions = {decisions}")
                    .replace("train_freq = 4", f"train_freq = {frequency}"))
    with pytest.raises(ValueError, match="train_freq"):
        load_config(path, "legacy", "smoke")


@pytest.mark.parametrize("noop_max", [-1, 2.5, True])
def test_invalid_noop_counts_fail_validation(noop_max):
    from atari_rl.config import load_config, validate_protocol

    spec = load_config("configs/assault.toml", "legacy", "smoke")["protocol"]
    with pytest.raises(ValueError, match="noop_max"):
        validate_protocol({**spec, "noop_max": noop_max})
