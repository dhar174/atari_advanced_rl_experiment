import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import DQN
import torch
from torch.nn import functional as F

from atari_rl.artifacts import digest
from atari_rl.config import load_config, seeds_for
from atari_rl.evaluation import evaluate_checkpoint
from atari_rl.training import LossLogger, build_model, save_checkpoint, seed_process
from atari_rl.vision import CoordConv2d


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "assault.toml"
MODES = [
    ("sinusoidal", 2, 8), ("sinusoidal", 4, 16), ("sinusoidal", 6, 24),
    ("learnable", 4, 16), ("radial", 4, 2), ("linear", 4, 2),
]


@pytest.mark.parametrize("mode,num_freq,width", MODES)
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_positional_channels(mode, num_freq, width, normalize, batch):
    torch.manual_seed(42)
    layer = CoordConv2d(4, 8, kernel_size=3, stride=2, padding=1,
                        mode=mode, num_freq=num_freq, normalize=normalize).eval()
    if mode == "radial":
        with torch.no_grad():
            layer.scale.fill_(2.5)
    x = torch.rand(batch, 4, 5, 7)
    conv_input = []

    def capture(_module, args):
        conv_input.append(args[0])

    handle = layer.conv.register_forward_pre_hook(capture)
    try:
        result = layer(x)
    finally:
        handle.remove()

    assert layer.position_channels == width
    assert layer.conv.in_channels == 4 + width
    assert result.shape == (batch, 8, 3, 4)
    assert result.isfinite().all()
    actual_input, = conv_input
    assert torch.equal(actual_input[:, :4], x)
    actual = actual_input[:, 4:]
    xx = torch.linspace(-1, 1, 7).repeat(5, 1)
    yy = torch.linspace(-1, 1, 5).unsqueeze(1).repeat(1, 7)
    if mode == "sinusoidal":
        bands = [math.exp(i * 4 / (num_freq - 1)) for i in range(num_freq)]
        expected = torch.stack([
            channel for band in bands
            for channel in ((xx * band * math.pi).sin(), (yy * band * math.pi).sin(),
                            (xx * band * math.pi).cos(), (yy * band * math.pi).cos())
        ])
    elif mode == "learnable":
        xy = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        latent = layer.coord_mlp(xy)
        expected = (latent + layer.residual_mlp(latent)).reshape(5, 7, width).permute(2, 0, 1)
    elif mode == "radial":
        expected = torch.stack((2.5 * torch.hypot(xx, yy), torch.atan2(yy, xx)))
    else:
        expected = torch.stack((xx, yy))
    if normalize:
        expected = F.normalize(expected, dim=0)
    torch.testing.assert_close(actual, expected.expand(batch, -1, -1, -1), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", ["learnable", "radial"])
@pytest.mark.parametrize("normalize", [False, True])
def test_trainable_encoding_gradients(mode, normalize):
    torch.manual_seed(42)
    layer = CoordConv2d(4, 8, 3, mode=mode, normalize=normalize)
    layer(torch.rand(3, 4, 5, 7)).square().mean().backward()
    groups = [layer.coord_mlp.parameters(), layer.residual_mlp.parameters()] if mode == "learnable" else [[layer.scale]]
    for params in groups:
        grads = [param.grad for param in params]
        assert all(grad is not None and grad.isfinite().all() for grad in grads)
        assert any(torch.count_nonzero(grad).item() for grad in grads)


@pytest.mark.parametrize("mode,scale", [("linear", None), ("radial", 0.0), ("radial", 1.0)])
def test_normalized_float16_zero_coordinates_stay_finite(mode, scale):
    torch.manual_seed(42)
    layer = CoordConv2d(4, 8, 3, mode=mode).half()
    if scale is not None:
        with torch.no_grad():
            layer.scale.fill_(scale)
    # An odd grid has a center at exactly (0, 0), even with a nonzero radial scale.
    pixels = torch.rand(3, 4, 5, 7, dtype=torch.float16, requires_grad=True)
    output = layer(pixels)
    assert output.dtype == torch.float16
    assert output.isfinite().all()
    output.float().square().mean().backward()
    assert pixels.grad.isfinite().all()
    assert all(param.grad.isfinite().all() for param in layer.parameters())


def test_single_sinusoidal_band():
    layer = CoordConv2d(4, 8, 1, num_freq=1, normalize=False)
    frequencies = layer.freq_bands
    assert torch.equal(frequencies, torch.tensor([1.0]))
    assert layer.position_channels == 4
    assert layer(torch.zeros(1, 4, 5, 7)).shape == (1, 8, 5, 7)


@pytest.mark.parametrize("kwarg,value", [
    ("mode", "foo"), ("mode", []), ("num_freq", 0), ("num_freq", -1),
    ("num_freq", True), ("num_freq", 2.5), ("normalize", 1), ("normalize", "true"),
])
def test_layer_settings_are_validated_before_allocating(kwarg, value, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("allocated a convolution before validating")

    monkeypatch.setattr(torch.nn, "Conv2d", unexpected)
    with pytest.raises(ValueError, match=kwarg):
        CoordConv2d(4, 8, 3, **{kwarg: value})


def test_grouped_conv_checks_augmented_width():
    layer = CoordConv2d(4, 8, 3, groups=2, mode="linear")
    assert layer.conv.groups == 2 and layer.conv.weight.shape == (8, 3, 3, 3)
    with pytest.raises(ValueError, match="in_channels must be divisible by groups"):
        CoordConv2d(4, 8, 3, groups=4, mode="linear")


@pytest.mark.parametrize("key,text,message", [
    ("coord_mode", '"missing"', "mode"), ("coord_num_freq", "false", "num_freq"),
    ("coord_normalize", "1", "normalize"),
])
def test_config_rejects_invalid_coordinate_settings(tmp_path, key, text, message):
    config_path = tmp_path / "bad.toml"
    source = "\n".join(line for line in CONFIG.read_text().splitlines() if not line.startswith(key + " "))
    config_path.write_text(source.replace("[model]\n", f"[model]\n{key} = {text}\n"))
    with pytest.raises(ValueError, match=message):
        load_config(config_path, "legacy", "smoke")


def test_default_resolution_without_explicit_settings(tmp_path):
    config_path = tmp_path / "old.toml"
    config_path.write_text("\n".join(line for line in CONFIG.read_text().splitlines() if not line.startswith("coord_")))
    resolved = load_config(config_path, "legacy", "smoke")
    assert resolved == load_config(CONFIG, "legacy", "smoke")
    assert resolved["coordinate_encoding"] == {
        "mode": "sinusoidal", "num_freq": 4, "normalize": True, "position_channels": 16,
    }


class SyntheticImages(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_number = 0
        return np.full(self.observation_space.shape, 127, dtype=np.uint8), {}

    def step(self, action):
        self.step_number += 1
        return np.full(self.observation_space.shape, self.step_number, dtype=np.uint8), 1.25, self.step_number == 2, False, {}


@pytest.mark.parametrize("mode,num_freq,width", MODES)
def test_real_sb3_update_and_receipt(tmp_path, monkeypatch, mode, num_freq, width):
    config_path = tmp_path / "assault.toml"
    source = "\n".join(line for line in CONFIG.read_text().splitlines() if not line.startswith("coord_"))
    normalize = mode != "linear"
    config_path.write_text(source.replace("[model]\n", f'[model]\ncoord_mode = "{mode}"\n'
                                         f"coord_num_freq = {num_freq}\ncoord_normalize = {str(normalize).lower()}\n"))
    config = load_config(config_path, "legacy", "smoke")
    config["model"].update(features_dim=16, d_model=16, ff_dim=32, num_heads=4)
    config["dqn"].update(batch_size=1, train_freq=1)
    config["budget"].update(buffer_size=4, learning_starts=0, decisions=1)
    expected = {"mode": mode, "num_freq": num_freq, "normalize": normalize, "position_channels": width}
    assert config["coordinate_encoding"] == expected
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    env = SyntheticImages()
    legacy_checkpoint = mode == "sinusoidal" and num_freq == 4
    model_config = config
    if legacy_checkpoint:
        # SB3 restores the saved constructor kwargs as well as the state dict.
        model_config = {
            **config,
            "model": {key: value for key, value in config["model"].items()
                      if not key.startswith("coord_")},
        }
    model = build_model(env, model_config)
    model.set_logger(LossLogger(None, []))
    model.learn(total_timesteps=1)
    assert model.num_timesteps == model._n_updates == 1
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    assert env.action_space.contains(action.item())
    checkpoint = save_checkpoint(model, tmp_path / "checkpoint.zip")
    loaded = DQN.load(tmp_path / checkpoint["path"], device="cpu", custom_objects={"buffer_size": 1, "seed": None})
    assert loaded.predict(obs, deterministic=True)[0].item() == action.item()
    for net in (loaded.q_net, loaded.q_net_target):
        layer = net.features_extractor.cnn.coord_conv
        assert (layer.mode, layer.num_freq, layer.normalize, layer.position_channels) == (mode, num_freq, normalize, width)
        assert layer.conv.in_channels == 4 + width

    manifest = {
        "schema_version": 1, "run_id": "synthetic", "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": checkpoint},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr("atari_rl.evaluation.make_env", lambda *args, **kwargs: (SyntheticImages(), {}, None))
    output = tmp_path / "evaluation.json"
    receipt = evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
    assert json.loads(output.read_text()) == receipt
    assert receipt["coordinate_encoding"] == expected
    assert receipt["episodes"][0]["return"] == 2.5
    if legacy_checkpoint:
        assert loaded.policy_kwargs["features_extractor_kwargs"] == model_config["model"]
        manifest["config"].pop("coordinate_encoding")
        for key in ("coord_mode", "coord_num_freq", "coord_normalize"):
            manifest["config"]["model"].pop(key)
        path.write_text(json.dumps(manifest))
        assert evaluate_checkpoint(tmp_path, tmp_path / "older.json", episodes=1,
                                   mode="deterministic")["coordinate_encoding"] == expected
    if mode == "radial":
        # Same width as linear, but a different checkpoint encoding.
        manifest["config"]["model"]["coord_mode"] = "linear"
        manifest["config"]["coordinate_encoding"]["mode"] = "linear"
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="coordinate encoding"):
            evaluate_checkpoint(tmp_path, tmp_path / "mismatched.json", episodes=1, mode="deterministic")
        assert json.loads((tmp_path / "mismatched.json").read_text())["status"] == "failed"
        manifest["config"]["model"]["coord_mode"] = "radial"
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="coordinate encoding"):
            evaluate_checkpoint(tmp_path, tmp_path / "bad-declaration.json", episodes=1, mode="deterministic")
    assert digest(tmp_path / checkpoint["path"]) == checkpoint["sha256"]
    model.get_env().close()


@pytest.mark.parametrize("network_name,label", [("q_net", "online"), ("q_net_target", "target")])
def test_evaluation_rejects_different_saved_fourier_bands(tmp_path, monkeypatch, network_name, label):
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(features_dim=16, d_model=16, ff_dim=32, num_heads=4)
    config["budget"]["buffer_size"] = 4
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    model = build_model(SyntheticImages(), config)
    network = getattr(model, network_name)
    # Keep the constructor settings and tensor shape, but store a different spectrum.
    with torch.no_grad():
        network.features_extractor.cnn.coord_conv.freq_bands.copy_(
            torch.tensor([1.0, 2.0, 3.0, 4.0])
        )
    checkpoint = save_checkpoint(model, tmp_path / "checkpoint.zip")
    model.get_env().close()
    manifest = {
        "schema_version": 1, "run_id": "different-bands", "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": checkpoint},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "atari_rl.evaluation.make_env", lambda *args, **kwargs: (SyntheticImages(), {}, None)
    )
    output = tmp_path / "evaluation.json"
    with pytest.raises(ValueError, match=f"{label} checkpoint coordinate frequency bands"):
        evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
    assert json.loads(output.read_text())["status"] == "failed"


@pytest.mark.parametrize("target_interval", [2, 2.0])
def test_evaluation_accepts_sb3_soft_target_band_rounding(tmp_path, monkeypatch, target_interval):
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(features_dim=16, d_model=16, ff_dim=32, num_heads=4)
    config["budget"].update(buffer_size=8, learning_starts=63)
    config["dqn"].update(
        batch_size=1, train_freq=64, tau=0.001, target_update_interval=target_interval,
    )
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    model = build_model(SyntheticImages(), config)
    model.set_logger(LossLogger(None, []))
    model.learn(total_timesteps=64)
    assert model.num_timesteps == 64 and model._n_updates == 1
    online = model.q_net.features_extractor.cnn.coord_conv.freq_bands
    target = model.q_net_target.features_extractor.cnn.coord_conv.freq_bands
    assert not torch.equal(online, target)

    manifest = {
        "schema_version": 1, "run_id": "soft-target-bands", "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": save_checkpoint(model, tmp_path / "checkpoint.zip")},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "atari_rl.evaluation.make_env", lambda *args, **kwargs: (SyntheticImages(), {}, None)
    )
    receipt = evaluate_checkpoint(tmp_path, tmp_path / "evaluation.json", episodes=1, mode="deterministic")
    assert receipt["coordinate_encoding"] == config["coordinate_encoding"]

    with torch.no_grad():
        target.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    manifest["training"]["checkpoint"] = save_checkpoint(model, tmp_path / "different.zip")
    model.get_env().close()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="target checkpoint coordinate frequency bands"):
        evaluate_checkpoint(tmp_path, tmp_path / "different.json", episodes=1, mode="deterministic")


@pytest.mark.parametrize("num_freq,index,tau,rounded", [
    (64, 11, 5.929161872586519e-8, (2.010558605194092, 2.010436773300171)),
    (8, 6, 7.114072104741354e-7, (30.832565307617188, 30.831588745117188)),
])
def test_evaluation_accepts_soft_target_bands_from_other_cpu_dispatch(
    tmp_path, monkeypatch, num_freq, index, tau, rounded,
):
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(
        features_dim=16, d_model=16, ff_dim=32, num_heads=4, coord_num_freq=num_freq,
    )
    config["coordinate_encoding"].update(num_freq=num_freq, position_channels=4 * num_freq)
    config["budget"].update(buffer_size=8, learning_starts=511, decisions=512)
    config["dqn"].update(
        batch_size=1, train_freq=512, target_update_interval=1,
        tau=tau, exploration_final_eps=1.0,
    )
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    model = build_model(SyntheticImages(), config)
    model.set_logger(LossLogger(None, []))
    model.learn(total_timesteps=512)
    bands = model.q_net_target.features_extractor.cnn.coord_conv.freq_bands
    # Results after 512 updates under NO AVX and AVX512. The second case hits
    # a float32 midpoint, where an FP64 add then cast can double round.
    alternate = max(rounded, key=lambda value: abs(value - bands[index].item()))
    with torch.no_grad():
        bands[index] = alternate
    checkpoint = save_checkpoint(model, tmp_path / "checkpoint.zip")
    model.get_env().close()
    manifest = {
        "schema_version": 1, "run_id": "other-cpu-bands", "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": checkpoint},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        "atari_rl.evaluation.make_env", lambda *args, **kwargs: (SyntheticImages(), {}, None)
    )
    receipt = evaluate_checkpoint(tmp_path, tmp_path / "evaluation.json", episodes=1, mode="deterministic")
    assert receipt["coordinate_encoding"] == config["coordinate_encoding"]
