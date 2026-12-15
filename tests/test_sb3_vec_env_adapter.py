"""Pinned VecEnv return contracts and observation ownership."""
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import (
    DummyVecEnv, VecCheckNan, VecEnvWrapper, VecExtractDictObs, VecFrameStack, VecMonitor,
    VecNormalize, VecTransposeImage,
)

from atari_rl.adapters.sb3_env import SB3VecEnvAdapter


class SentinelEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (6, 6, 1), dtype=np.uint8)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, lane=0, *, terminated=False, truncated=False):
        self.lane = lane
        self.flags = terminated, truncated
        self.resets = 0
        self.actions = []

    def _observation(self, value):
        return np.full(self.observation_space.shape, value + self.lane, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        return self._observation(10 * self.resets), {"reset_count": self.resets, "seed": seed}

    def step(self, action):
        self.actions.append(action)
        return self._observation(80), float(action), *self.flags, {"lane": self.lane, "details": [self.lane]}


@pytest.fixture
def lanes():
    instances = [SentinelEnv(i, terminated=t, truncated=u)
                 for i, (t, u) in enumerate(((True, False), (False, True), (True, True), (False, False)))]
    env = DummyVecEnv([lambda instance=instance: instance for instance in instances])
    try:
        yield env, instances
    finally:
        env.close()


def test_real_vecenv_reset_autoreset_and_ownership(lanes):
    assert version("stable-baselines3") == "2.7.1"
    env, instances = lanes
    bridge = SB3VecEnvAdapter(env)
    spec = bridge.spec
    assert (spec.num_envs, spec.observation_shape, spec.observation_dtype, spec.action_count) == (
        4, (6, 6, 1), np.dtype("uint8"), 3)
    reset = bridge.reset(seed=42)
    assert reset.observations[:, 0, 0, 0].tolist() == [10, 11, 12, 13]
    assert reset.infos == tuple({"reset_count": 1, "seed": 42 + i} for i in range(4))
    step = bridge.step(np.array([0, 1, 2, 0]))
    assert step.observations[:, 0, 0, 0].tolist() == [20, 21, 22, 83]
    assert step.observations.dtype == np.uint8
    assert step.rewards.tolist() == [0.0, 1.0, 2.0, 0.0]
    assert step.dones.tolist() == [True, True, True, False]
    assert step.terminated.tolist() == [True, False, True, False]
    assert step.truncated.tolist() == [False, True, False, False]
    assert [int(obs[0, 0, 0]) for obs in step.terminal_observations[:3]] == [80, 81, 82]
    assert step.terminal_observations[3] is None
    assert step.autoreset_infos == ({"reset_count": 2, "seed": None},) * 3 + (None,)
    assert [instance.actions for instance in instances] == [[0], [1], [2], [0]]
    following = bridge.step(np.ones(4, dtype=np.int64))
    assert following.observations[:, 0, 0, 0].tolist() == [30, 31, 32, 83]
    assert step.observations[:, 0, 0, 0].tolist() == [20, 21, 22, 83]
    assert reset.observations[:, 0, 0, 0].tolist() == [10, 11, 12, 13]
    assert not np.shares_memory(step.observations, following.observations)
    assert step.autoreset_infos[0]["reset_count"] == 2
    step.autoreset_infos[0]["reset_count"] = 99
    assert env.reset_infos[0]["reset_count"] == 3


def test_wrapped_images_keep_chw_and_final_stack_separate():
    raw = DummyVecEnv([lambda: SentinelEnv(truncated=True)])
    env = VecTransposeImage(VecFrameStack(raw, n_stack=4, channels_order="last"))
    try:
        bridge = SB3VecEnvAdapter(env)
        obs = bridge.reset(seed=8)
        assert obs.observations.shape == (1, 4, 6, 6)
        assert obs.observations[0, :, 0, 0].tolist() == [0, 0, 0, 10]
        assert obs.infos == ({"reset_count": 1, "seed": 8},)
        step = bridge.step(np.array([2]))
        assert step.terminal_observations[0].shape == (4, 6, 6)
        assert step.terminal_observations[0][:, 0, 0].tolist() == [0, 0, 10, 80]
        assert step.observations[0, :, 0, 0].tolist() == [0, 0, 0, 20]
        assert step.autoreset_infos == ({"reset_count": 2, "seed": None},)
    finally:
        env.close()


def test_wrapper_owned_reset_info_is_preserved():
    class ResetMetadata(VecEnvWrapper):
        def reset(self):
            observations = self.venv.reset()
            self.reset_infos = [{"source": "wrapper reset"}]
            return observations

        def step_wait(self):
            observations, rewards, dones, infos = self.venv.step_wait()
            self.reset_infos = [{"source": "wrapper autoreset"}]
            return observations, rewards, dones, infos

    source = ResetMetadata(DummyVecEnv([lambda: SentinelEnv(truncated=True)]))
    env = VecTransposeImage(VecFrameStack(source, n_stack=4, channels_order="last"))
    try:
        bridge = SB3VecEnvAdapter(env)
        reset = bridge.reset()
        step = bridge.step(np.array([0]))
        assert reset.infos == ({"source": "wrapper reset"},)
        assert step.autoreset_infos == ({"source": "wrapper autoreset"},)
    finally:
        env.close()


@pytest.mark.parametrize("monitor", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_vecnormalize_reports_effective_non_image_dtype(monitor, normalize):
    class FloatEnv(SentinelEnv):
        observation_space = gym.spaces.Box(-255, 255, (4,), dtype=np.float64)

        def _observation(self, value):
            return np.full(self.observation_space.shape, value, dtype=np.float64)

    env = VecNormalize(DummyVecEnv([lambda: FloatEnv(terminated=True)]),
                       norm_obs=normalize, norm_reward=False)
    if monitor:
        env = VecCheckNan(VecMonitor(env))
    try:
        bridge = SB3VecEnvAdapter(env)
        reset = bridge.reset(seed=42)
        expected = np.dtype("float32" if normalize else "float64")
        assert bridge.spec.observation_dtype == reset.observations.dtype == expected
        assert reset.infos == ({"reset_count": 1, "seed": 42},)
        step = bridge.step(np.array([1]))
        assert step.observations.dtype == step.terminal_observations[0].dtype == expected
        assert step.terminated.tolist() == [True]
    finally:
        env.close()


@pytest.mark.parametrize("actions", [
    [0, 0, 0, 0], np.zeros((4, 1), dtype=np.int64), np.zeros(3, dtype=np.int64),
    np.zeros(4, dtype=np.float32), np.zeros(4, dtype=bool), np.array([0, 0, -1, 0]),
    np.array([0, 0, 0, 3]), np.zeros(4, dtype="timedelta64[ms]"),
    np.array(["NaT"] * 4, dtype="timedelta64[ms]"),
])
def test_invalid_actions_do_not_step_backend(lanes, actions):
    env, instances = lanes
    bridge = SB3VecEnvAdapter(env)
    bridge.reset()
    with pytest.raises(ValueError, match="action"):
        bridge.step(actions)
    assert all(instance.actions == [] for instance in instances)


def test_dict_extraction_preserves_reset_info_and_normalized_dtype():
    class DictEnv(SentinelEnv):
        observation_space = gym.spaces.Dict({"signal": gym.spaces.Box(0, 255, (4,), dtype=np.float64)})

        def _observation(self, value):
            return {"signal": np.full((4,), value, dtype=np.float64)}

    env = VecExtractDictObs(VecNormalize(DummyVecEnv([lambda: DictEnv(terminated=True)]),
                                        norm_reward=False), "signal")
    try:
        bridge = SB3VecEnvAdapter(env)
        reset = bridge.reset(seed=23)
        assert reset.infos == ({"reset_count": 1, "seed": 23},)
        assert bridge.spec.observation_dtype == reset.observations.dtype == np.float32
        step = bridge.step(np.array([0]))
        assert step.autoreset_infos == ({"reset_count": 2, "seed": None},)
        assert step.terminal_observations[0].dtype == np.float32
    finally:
        env.close()


@pytest.mark.parametrize("bad_seed", [True, -1, 3.5])
def test_invalid_seed_does_not_reset_backend(lanes, bad_seed):
    env, instances = lanes
    with pytest.raises(ValueError, match="seed"):
        SB3VecEnvAdapter(env).reset(seed=bad_seed)
    assert all(instance.resets == 0 for instance in instances)


@pytest.mark.parametrize("damage,message", [
    (lambda obs, rewards, dones, infos: (obs, rewards, dones, infos[:-1]), "step info"),
    (lambda obs, rewards, dones, infos: (obs, rewards, dones.astype(int), infos), "boolean done"),
    (lambda obs, rewards, dones, infos: (obs[0], rewards, dones, infos), "observations"),
    (lambda obs, rewards, dones, infos: (obs, rewards[:-1], dones, infos), "reward"),
    (lambda obs, rewards, dones, infos: (obs, rewards, dones, [{}, *infos[1:]]), "TimeLimit"),
    (lambda obs, rewards, dones, infos: (obs, rewards, dones, [
        {**infos[0], "TimeLimit.truncated": 1}, *infos[1:]
    ]), "TimeLimit"),
    (lambda obs, rewards, dones, infos: (obs, rewards, dones, [
        {**infos[0], "terminal_observation": obs}, *infos[1:]
    ]), "terminal observation"),
])
def test_malformed_step_data_has_specific_errors(lanes, monkeypatch, damage, message):
    env, _ = lanes
    bridge = SB3VecEnvAdapter(env)
    bridge.reset()
    normal_step = env.step
    monkeypatch.setattr(env, "step", lambda actions: damage(*normal_step(actions)))
    with pytest.raises(ValueError, match=message):
        bridge.step(np.zeros(4, dtype=np.int64))


def test_missing_final_observation_is_explicit_even_on_done(lanes, monkeypatch):
    env, _ = lanes
    bridge = SB3VecEnvAdapter(env)
    bridge.reset()
    normal_step = env.step

    def drop_final(actions):
        observations, rewards, dones, infos = normal_step(actions)
        del infos[0]["terminal_observation"]
        return observations, rewards, dones, infos

    monkeypatch.setattr(env, "step", drop_final)
    batch = bridge.step(np.zeros(4, dtype=np.int64))
    assert batch.dones[0] and batch.terminated[0]
    assert batch.terminal_observations[0] is None
    assert batch.observations[0, 0, 0, 0] == 20


@pytest.mark.parametrize("invalid_at", ["reset", "active", "autoreset", "terminal"])
def test_float_observations_must_be_finite(invalid_at):
    class InvalidFloatEnv(SentinelEnv):
        observation_space = gym.spaces.Box(0, 255, (6, 6, 1), dtype=np.float32)

        def _observation(self, value):
            bad = {"reset": 10, "autoreset": 20, "active": 80, "terminal": 80}
            return np.full(self.observation_space.shape, np.inf if value == bad[invalid_at] else value,
                           dtype=np.float32)

    env = DummyVecEnv([lambda: InvalidFloatEnv(terminated=invalid_at in ("autoreset", "terminal"))])
    try:
        bridge = SB3VecEnvAdapter(env)
        if invalid_at == "reset":
            with pytest.raises(ValueError, match="finite observations"):
                bridge.reset()
        else:
            bridge.reset()
            name = "terminal observation" if invalid_at == "terminal" else "observations"
            with pytest.raises(ValueError, match=f"finite {name}"):
                bridge.step(np.array([0]))
    finally:
        env.close()


def test_reject_nonvector_or_incompatible_spaces(lanes, monkeypatch):
    env, instances = lanes
    with pytest.raises(TypeError, match="VecEnv"):
        SB3VecEnvAdapter(instances[0])
    with monkeypatch.context() as scoped:
        scoped.setattr(env, "action_space", gym.spaces.Discrete(2, start=1))
        with pytest.raises(ValueError, match="zero-based Discrete"):
            SB3VecEnvAdapter(env)
    monkeypatch.setattr(env, "observation_space", gym.spaces.Dict({"x": gym.spaces.Discrete(2)}))
    with pytest.raises(ValueError, match="Box"):
        SB3VecEnvAdapter(env)
