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
    from atari_rl.protocol import EvaluationRepeat

    env = EvaluationRepeat(EndingPixels(last_step, truncated), skip=4)
    env.reset()
    obs, reward, terminated, cut, _ = env.step(0)
    assert obs.min() == 4 and reward == 4 and not (terminated or cut)
    obs, reward, terminated, cut, _ = env.step(0)
    assert obs.min() == last_step and reward == last_step - 4
    assert terminated == (not truncated) and cut == truncated


def test_start_vocabulary_and_observed_ratios():
    from atari_rl.artifacts import StartKind
    from atari_rl.training import update_statistics

    assert {item.value for item in StartKind} == {"fresh", "warm_restart", "exact_resume"}
    assert update_statistics(64, 8, 32) == {
        "optimizer_updates_per_decision": 0.125,
        "replay_samples_drawn": 256,
        "replay_samples_per_decision": 4.0,
    }
    assert update_statistics(0, 0, 32)["optimizer_updates_per_decision"] is None
