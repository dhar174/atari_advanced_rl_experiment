import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_and_seeds():
    from atari_rl.config import load_config, seeds_for, validate_protocol

    legacy = load_config(ROOT / "configs/assault.toml", "legacy", "smoke")
    modern = load_config(ROOT / "configs/assault.toml", "modern", "reference")
    assert legacy["protocol"]["sticky_probability"] == 0
    assert modern["protocol"]["sticky_probability"] == .25
    assert legacy["budget"] == dict(buffer_size=512, learning_starts=32, decisions=64)
    assert modern["budget"]["decisions"] == 1_000_000
    assert seeds_for(42) == seeds_for(42)
    assert len(set(seeds_for(42).values())) == len(seeds_for(42))
    assert seeds_for(42) != seeds_for(43)
    with pytest.raises(ValueError, match="frameskip"):
        validate_protocol({**legacy["protocol"], "frameskip": 4})
    with pytest.raises(ValueError, match="protocol"):
        load_config(ROOT / "configs/assault.toml", "missing", "smoke")


def test_historical_fingerprint_and_inventory():
    historical = json.loads((ROOT / "docs/historical-assault.json").read_text())
    assert historical["notebook_sha256"] == hashlib.sha256((ROOT / "AtariCNN_EX.ipynb").read_bytes()).hexdigest()
    assert historical["last_logged_timesteps"] == 132402
    assert historical["outcome"] == "interrupted"
    assert historical["checkpoint"] is None and historical["evaluation"] is None
    inventory = (ROOT / "docs/feature-inventory.md").read_text()
    for capability in ("raw Cartesian", "learned initial", "dueling", "final-step", "NoisyNet", "prioritized"):
        assert capability.casefold() in inventory.casefold()


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(7)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.uint8), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.uint8), 1., False, False, {}


def test_real_q_network_normalizes_once():
    from stable_baselines3.common.vec_env import DummyVecEnv
    from atari_rl.config import load_config
    from atari_rl.training import build_model

    env = DummyVecEnv([Images])
    torch.set_num_threads(2)
    try:
        model = build_model(env, load_config(ROOT / "configs/assault.toml", "legacy", "smoke"))
        model.policy.set_training_mode(False)
        extractor = model.q_net.features_extractor
        assert sum(p.numel() for p in extractor.cnn.parameters()) == 6516788
        seen = []
        hook = extractor.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
        with torch.inference_mode():
            for b in (1, 3):
                for pixels in (torch.zeros((b, 4, 84, 84), dtype=torch.uint8),
                               torch.full((b, 4, 84, 84), 255, dtype=torch.uint8),
                               torch.arange(b*4*84*84).reshape(b, 4, 84, 84).to(torch.uint8)):
                    feat = model.q_net.extract_features(pixels, extractor)
                    assert feat.shape == (b, 512)
                    assert torch.equal(seen.pop(), pixels.float() / 255)
            with pytest.raises(ValueError, match="CHW"):
                extractor(torch.zeros((1, 84, 84, 4)))
        hook.remove()
        owner = [id(p) for g in model.policy.optimizer.param_groups for p in g["params"]]
        assert len(owner) == len(set(owner))
        assert set(owner) == {id(p) for p in model.q_net.parameters()}
        assert not set(owner) & {id(p) for p in model.q_net_target.parameters()}
    finally:
        env.close()
