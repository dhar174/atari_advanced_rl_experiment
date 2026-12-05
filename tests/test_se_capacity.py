from copy import deepcopy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import DQN
import torch

from atari_rl.config import load_config, seeds_for
from atari_rl.evaluation import evaluate_checkpoint
from atari_rl.training import LossLogger, build_model, save_checkpoint, seed_process
from atari_rl.vision import AtariCNN_Final, ResidualGatedBlock, SEBlock


CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"
CASES = [
    ("", "expanded", (768, 1024, 1024), (74544, 132160, 132160), None),
    ('se_mode = "compact"\n', "compact", (3, 4, 4), (339, 580, 580), 16),
    ('se_mode = "compact"\nse_reduction_ratio = 16\nse_hidden_channels = [7, 11, 19]\n',
     "explicit", (7, 11, 19), (727, 1483, 2515), None),
]
EXTRA_CASES = [
    ('se_mode = "compact"\nse_reduction_ratio = 5\n', "compact", (9, 12, 12), (921, 1612, 1612), 5),
    ('se_hidden_channels = [7, 11, 19]\n', "explicit", (7, 11, 19), (727, 1483, 2515), None),
]


def configuration(tmp_path, settings):
    path = tmp_path / "assault.toml"
    base = "\n".join(line for line in CONFIG.read_text().splitlines() if not line.startswith("se_"))
    path.write_text(base.replace("[model]\n", "[model]\n" + settings))
    return load_config(path, "legacy", "smoke")


def blocks(cnn):
    return cnn.block1.se, cnn.block2.se, cnn.block3.se


@pytest.mark.parametrize("settings,mode,widths,counts,ratio", CASES)
def test_capacity_and_trainable_gate(tmp_path, settings, mode, widths, counts, ratio):
    config = configuration(tmp_path, settings)
    expected = {
        "mode": mode, "reduction_ratio": ratio, "total_parameter_count": sum(counts),
        "blocks": [
            {"name": f"block{i}", "channels": c, "hidden_channels": h, "parameter_count": n}
            for i, (c, h, n) in enumerate(zip((48, 64, 64), widths, counts, strict=True), 1)
        ],
    }
    assert config["se_capacity"] == expected
    torch.manual_seed(42)
    model = AtariCNN_Final(**{**config["model"], "d_model": 16, "features_dim": 16, "ff_dim": 32})
    for block, width, params in zip(blocks(model), widths, counts, strict=True):
        assert block.fc1.out_channels == block.fc2.in_channels == width
        assert sum(p.numel() for p in block.parameters()) == params
        x = torch.stack([torch.full((block.fc1.in_channels, 3, 5), v) for v in (0.5, 2.0)])
        y = block(x)
        assert y.shape == x.shape and y.isfinite().all()
        gate = y / x
        assert ((0 < gate) & (gate < 1)).all()
        assert not torch.equal(gate[0], gate[1])
        y.mean().backward()
        for conv in (block.fc1, block.fc2):
            assert conv.weight.grad.isfinite().all() and torch.count_nonzero(conv.weight.grad)


@pytest.mark.parametrize("channels,ratio,width", [(64, 16, 4), (63, 16, 3), (3, 16, 1)])
def test_standalone_compact_ratio(channels, ratio, width):
    layer = SEBlock(channels, reduction_ratio=ratio)
    assert layer.fc1.out_channels == width
    assert layer(torch.ones(2, channels, 3, 5)).shape == (2, channels, 3, 5)


def test_low_level_preserves_multipliers_and_accepts_explicit_width():
    assert SEBlock(64).fc1.out_channels == 16
    assert SEBlock(64, 1.5).fc1.out_channels == 96
    assert SEBlock(64, channel_multiplier=0.5).fc1.out_channels == 32
    assert SEBlock(64, reduction_ratio=16, hidden_channels=9).fc1.out_channels == 9


@pytest.mark.parametrize("real_scalar", [np.float32, np.float64])
def test_positional_multiplier_accepts_numpy_real_scalars(real_scalar):
    assert SEBlock(64, real_scalar(0.25)).fc1.out_channels == 16
    assert ResidualGatedBlock(16, 16, 1, 1, real_scalar(0.25)).se.fc1.out_channels == 4


@pytest.mark.parametrize("settings,field", [
    ('se_mode = "other"\n', "se_mode"),
    ('se_mode = true\n', "se_mode"),
    ('se_mode = "compact"\nse_reduction_ratio = 0\n', "se_reduction_ratio"),
    ('se_mode = "compact"\nse_reduction_ratio = -2\n', "se_reduction_ratio"),
    ('se_mode = "compact"\nse_reduction_ratio = 4.0\n', "se_reduction_ratio"),
    ('se_mode = "compact"\nse_reduction_ratio = true\nse_hidden_channels = [7, 11, 19]\n', "se_reduction_ratio"),
    ('se_mode = "expanded"\nse_reduction_ratio = 16\n', "se_reduction_ratio"),
    ('se_hidden_channels = [7, 11]\n', "se_hidden_channels"),
    ('se_hidden_channels = [7, 11, -19]\n', "se_hidden_channels"),
    ('se_hidden_channels = [7, 11, 0]\n', "se_hidden_channels"),
    ('se_hidden_channels = [7, 11, true]\n', "se_hidden_channels"),
    ('se_hidden_channels = [7, 11, 19.0]\n', "se_hidden_channels"),
    ('se_hidden_channels = 7\n', "se_hidden_channels"),
    ('reduction_factor = 16\n', "reduction_factor"),
])
def test_invalid_toml_capacity(tmp_path, settings, field):
    with pytest.raises(ValueError, match=field):
        configuration(tmp_path, settings)


@pytest.mark.parametrize("table,setting", [
    ("", 'se_mode = "compact"'),
    ("[dqn]\n", "se_reduction_ratio = 16"),
    ("[budget.smoke]\n", "se_hidden_channels = [7, 11, 19]"),
])
def test_se_settings_must_be_in_model_table(tmp_path, table, setting):
    path = tmp_path / "misplaced.toml"
    source = CONFIG.read_text()
    where = setting.split(" ", 1)[0]
    source = source.replace(table, table + setting + "\n", 1) if table else setting + "\n" + source
    path.write_text(source)
    with pytest.raises(ValueError, match=rf"{where}.*\[model\]"):
        load_config(path, "legacy", "smoke")


def test_invalid_capacity_before_allocating(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("allocated Conv2d before validating capacity")
    monkeypatch.setattr(torch.nn, "Conv2d", unexpected)
    with pytest.raises(ValueError, match="se_hidden_channels"):
        AtariCNN_Final(se_hidden_channels=[1, 2, False])
    with pytest.raises(ValueError, match="reduction_ratio"):
        SEBlock(64, reduction_ratio=0, hidden_channels=5)
    with pytest.raises(ValueError, match="channel_multiplier"):
        SEBlock(64, channel_multiplier=float("inf"))


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.full(self.observation_space.shape, 127, dtype=np.uint8), {}

    def step(self, action):
        self.steps += 1
        return np.full(self.observation_space.shape, self.steps, dtype=np.uint8), 1.25, self.steps == 2, False, {}


@pytest.mark.parametrize("settings,mode,widths,counts,ratio", CASES + EXTRA_CASES)
def test_sb3_capacity_checkpoint_and_evaluation(tmp_path, monkeypatch, settings, mode, widths, counts, ratio):
    config = configuration(tmp_path, settings)
    config["model"].update(d_model=16, features_dim=16, ff_dim=32, num_heads=4)
    config["dqn"].update(batch_size=1, train_freq=1)
    config["budget"].update(buffer_size=4, learning_starts=0, decisions=1)
    model_config = deepcopy(config)
    if mode == "expanded":
        model_config["model"] = {k: v for k, v in config["model"].items() if not k.startswith("se_")}
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    model = build_model(Images(), model_config)
    model.set_logger(LossLogger(None, []))
    try:
        model.learn(total_timesteps=1)
        assert model.num_timesteps == model._n_updates == 1
        checkpoint = save_checkpoint(model, tmp_path / "checkpoint.zip")
    finally:
        model.get_env().close()

    loaded = DQN.load(tmp_path / "checkpoint.zip", device="cpu", custom_objects={"buffer_size": 1, "seed": None})
    assert loaded.policy_kwargs["features_extractor_kwargs"] == model_config["model"]
    for network in (loaded.q_net, loaded.q_net_target):
        layers = blocks(network.features_extractor.cnn)
        assert tuple(layer.fc1.out_channels for layer in layers) == widths
        assert tuple(sum(p.numel() for p in layer.parameters()) for layer in layers) == counts

    path = tmp_path / "manifest.json"
    manifest = {
        "schema_version": 1, "run_id": mode, "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": checkpoint},
    }
    def write_manifest():
        path.write_text(json.dumps(manifest))

    write_manifest()
    monkeypatch.setattr("atari_rl.evaluation.make_env", lambda *a, **kw: (Images(), {}, None))
    expected = deepcopy(config["se_capacity"])
    receipt = evaluate_checkpoint(tmp_path, tmp_path / "good.json", episodes=1, mode="deterministic")
    assert receipt["se_capacity"] == expected
    assert receipt["episodes"][0]["return"] == 2.5

    if mode == "expanded":
        config.pop("se_capacity")
        config["model"] = model_config["model"]
        write_manifest()
        legacy = evaluate_checkpoint(tmp_path, tmp_path / "legacy.json", episodes=1, mode="deterministic")
        assert legacy["se_capacity"] == expected
        def unexpected(*args, **kwargs):
            pytest.fail("created an evaluation environment with a null SE setting")
        monkeypatch.setattr("atari_rl.evaluation.make_env", unexpected)
        for key in ("se_reduction_ratio", "se_hidden_channels"):
            config["model"] = {**model_config["model"], key: None}
            write_manifest()
            output = tmp_path / f"null-{key}.json"
            with pytest.raises(ValueError, match=key):
                evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
            failed = json.loads(output.read_text())
            assert failed["status"] == "failed" and key in failed["reason"]["message"]
        return
    if mode != "compact" or ratio != 16:
        return

    def unexpected(*args, **kwargs):
        pytest.fail("created Atari evaluation environment with invalid SE capacity")
    monkeypatch.setattr("atari_rl.evaluation.make_env", unexpected)

    config["se_capacity"]["blocks"][1]["parameter_count"] += 1
    write_manifest()
    with pytest.raises(ValueError, match="manifest SE capacity"):
        evaluate_checkpoint(tmp_path, tmp_path / "bad.json", episodes=1, mode="deterministic")
    assert json.loads((tmp_path / "bad.json").read_text())["status"] == "failed"

    # Matching realized shapes do not make the recorded derivation interchangeable.
    config["model"]["se_hidden_channels"] = list(widths)
    config["se_capacity"] = {**expected, "mode": "explicit", "reduction_ratio": None}
    write_manifest()
    with pytest.raises(ValueError, match="checkpoint SE settings"):
        evaluate_checkpoint(tmp_path, tmp_path / "same-width.json", episodes=1, mode="deterministic")
    config["model"].pop("se_hidden_channels")
    config["se_capacity"] = expected
    write_manifest()

    # SB3 normally reconstructs both extractors identically; substitute one restored
    # layer to independently exercise each receipt guard beyond the ZIP shape check.
    monkeypatch.setattr("atari_rl.evaluation.DQN.load", lambda *a, **kw: loaded)
    for name, network in (("online", loaded.q_net), ("target", loaded.q_net_target)):
        block = network.features_extractor.cnn.block1
        original = block.se
        block.se = SEBlock(48, hidden_channels=7)
        try:
            with pytest.raises(ValueError, match=f"{name} checkpoint SE capacity"):
                evaluate_checkpoint(tmp_path, tmp_path / f"{name}.json", episodes=1, mode="deterministic")
        finally:
            block.se = original
