import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from atari_rl.evaluation import collect_episodes


class Toy(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (1,), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, truncate):
        self.resets = 0
        self.truncate = truncate

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.t = 0
        return np.array([200], dtype=np.uint8), {}

    def step(self, action):
        self.t += 1
        done = self.t == 2
        return np.array([self.t], dtype=np.uint8), 2.5, done and not self.truncate, done and self.truncate, {}


class Policy:
    def __init__(self):
        self.calls = []

    def predict(self, obs, *, state, episode_start, deterministic):
        self.calls.append((int(obs[0][0]), state, bool(episode_start[0]), deterministic))
        return np.array([0]), (state or 0) + 1


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_boundaries_and_policy_state(truncate, vector):
    toy = Toy(truncate)
    env = DummyVecEnv([lambda: toy]) if vector else toy
    p = Policy()
    scores = collect_episodes(env, p, episodes=2, seed=3, deterministic=True)
    assert [r["return"] for r in scores] == [5, 5]
    assert all(r["length"] == 2 and r["truncated"] == truncate for r in scores)
    assert all(r["terminated"] == (not truncate) for r in scores)
    assert all(r["final_observation_sha256"] == scores[0]["final_observation_sha256"] for r in scores)
    assert scores[0]["final_observation_sha256"] == __import__("hashlib").sha256(bytes([2])).hexdigest()
    assert toy.resets == (3 if vector else 2)
    assert p.calls == [(200, None, True, True), (1, 1, False, True)] * 2
    other = Policy()
    result = collect_episodes(env, other, episodes=2, seed=3, deterministic=True)
    assert result == scores and other.calls == p.calls
    env.close()


def test_stochastic_policy_mode():
    p = Policy()
    collect_episodes(Toy(False), p, episodes=1, seed=3, deterministic=False)
    assert not any(call[-1] for call in p.calls)
