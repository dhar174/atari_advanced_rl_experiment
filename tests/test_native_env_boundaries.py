"""Native Gym provenance through the real pinned SB3 vector adapter."""

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from atari_rl.actors import ActorBoundary, RecurrentActorSession
from atari_rl.adapters.native_boundaries import NATIVE_BOUNDARY_INFO_KEY, NativeBoundaryEnv
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter


class ScriptedEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (1,), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)
        self.actions = []
        self.resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.lives = 3
        return np.array([10 * self.resets], dtype=np.uint8), {"resets": self.resets}

    def step(self, action):
        self.actions.append(int(action))
        observation, terminated, truncated, self.lives = next(self.outcomes, (84, False, False, self.lives))
        return np.array([observation], dtype=np.uint8), 1.0, terminated, truncated, {}


def wrap(env, *, cut=True):
    return NativeBoundaryEnv(env, life_loss_segments=cut, lives_reader=lambda lane: lane.lives)


def test_native_collection_preserves_raw_boundaries_and_resets_carry_by_lane():
    lanes = [
        ScriptedEnv((80, True, False, 0)),
        ScriptedEnv((81, False, True, 3)),
        ScriptedEnv((82, True, True, 0)),
        ScriptedEnv((83, False, False, 2), (30, False, False, 2)),
        ScriptedEnv((85, False, False, 2)),
    ]
    vector = DummyVecEnv([lambda lane=lane, cut=i != 4: wrap(lane, cut=cut) for i, lane in enumerate(lanes)])
    adapter = SB3VecEnvAdapter(vector, require_native_boundaries=True)

    def forward(obs, state):
        state.add_(torch.as_tensor(obs).reshape(1, -1, 1))
        return state[0, :, :], state

    def choose(_scores):
        return np.ones(5, dtype=np.int64), ({},) * 5

    actor = RecurrentActorSession(
        adapter, range(5), initial_state=lambda count: torch.zeros(2, count, 3), forward=forward,
    )
    ticks = []
    try:
        actor.reset(seed=42)
        actor.collect(choose, ticks.append)
        actor.collect(choose, ticks.append)
    finally:
        vector.close()

    first, following = ticks
    assert tuple(record.boundary for record in first) == (
        ActorBoundary(True, False, True, True, True, True),
        ActorBoundary(False, True, False, True, True, True),
        ActorBoundary(True, True, True, True, True, True),
        ActorBoundary(False, False, True, True, True, False),
        ActorBoundary(False, False, True, False, False, False),
    )
    assert [(record.terminated, record.truncated) for record in first] == [
        (True, False), (False, True), (True, True), (False, False), (False, False),
    ]
    assert [record.terminal_observation.item() for record in first[:4]] == [80, 81, 82, 83]
    assert first[4].terminal_observation is None
    assert [record.observation.item() for record in following] == [20, 20, 20, 30, 85]
    assert [record.episode_id for record in following] == [1, 1, 1, 0, 0]
    assert [record.segment_id for record in following] == [1, 1, 1, 1, 0]
    assert [record.observation_reset for record in following] == [True, True, True, True, False]
    assert [record.pre_state[0, 0, 0].item() for record in following] == [0, 0, 0, 0, 10]
    assert [lane.resets for lane in lanes] == [2, 2, 2, 1, 1]
    assert [lane.actions for lane in lanes] == [[1, 1], [1, 1], [1, 1], [1, 0, 1], [1, 1]]


def test_real_end_during_pseudo_reset_starts_new_game_without_replacing_final():
    lane = ScriptedEnv((83, False, False, 2), (99, False, True, 2))
    vector = DummyVecEnv([lambda: wrap(lane)])
    adapter = SB3VecEnvAdapter(vector, require_native_boundaries=True)
    try:
        adapter.reset()
        step = adapter.step(np.array([1]))
    finally:
        vector.close()

    assert step.boundaries == (ActorBoundary(False, False, True, True, True, True),)
    assert step.terminal_observations[0].item() == 83
    assert step.observations.item() == 20
    assert lane.actions == [1, 0]
    assert lane.resets == 2


def test_rejected_native_step_publishes_no_actor_carry_and_requires_real_reset(monkeypatch):
    lane = ScriptedEnv((83, False, False, 2), (30, False, False, 2))
    vector = DummyVecEnv([lambda: wrap(lane)])
    adapter = SB3VecEnvAdapter(vector, require_native_boundaries=True)
    step_wait = vector.step_wait
    original_state = torch.full((2, 1, 3), 7.0)

    def forward(obs, state):
        return state.add_(1)[0], state

    def choose(_scores):
        return np.ones(1, dtype=np.int64), ({},)

    def corrupt_once():
        obs, rewards, done, infos = step_wait()
        del infos[0][NATIVE_BOUNDARY_INFO_KEY]
        monkeypatch.setattr(vector, "step_wait", step_wait)
        return obs, rewards, done, infos

    actor = RecurrentActorSession(adapter, [0], initial_state=lambda _count: original_state, forward=forward)
    records = []
    try:
        actor.reset()
        monkeypatch.setattr(vector, "step_wait", corrupt_once)
        with pytest.raises(ValueError, match="lane 0.*step provenance"):
            actor.collect(choose, records.extend)
        assert records == []
        assert original_state.eq(7).all()
        with pytest.raises(RuntimeError, match="reset"):
            actor.collect(choose, records.extend)
        with pytest.raises(RuntimeError, match="reset"):
            adapter.step(np.array([1]))
        assert lane.actions == [1, 0]
        actor.reset()
        actor.collect(choose, records.extend)
    finally:
        vector.close()

    assert lane.resets == 2
    assert records[0].pre_state.eq(7).all()
    assert (records[0].episode_id, records[0].step_id) == (1, 0)


def test_strict_bridge_rejects_environment_without_native_capture():
    vector = DummyVecEnv([ScriptedEnv])
    try:
        adapter = SB3VecEnvAdapter(vector, require_native_boundaries=True)
        with pytest.raises(ValueError, match="requires NativeBoundaryEnv"):
            adapter.reset()
    finally:
        vector.close()
