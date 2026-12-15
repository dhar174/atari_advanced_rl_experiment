import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from atari_rl.config import load_config, seeds_for
from atari_rl.evaluation import evaluate_checkpoint
from atari_rl.protocol import make_env
from atari_rl.training import build_model, save_checkpoint, train_reference
from atari_rl.vision import AtariCNN_Final, SB3AtariCNN_Final


CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"
SMALL = dict(d_model=12, features_dim=20, ff_dim=17, num_heads=4)


def test_legacy_sb3_extractor_export_and_pickle_in_fresh_process():
    script = r"""
import pickle
import sys
import atari_rl.vision as vision

assert "stable_baselines3" not in sys.modules
assert "SB3AtariCNN_Final" in dir(vision)
assert "stable_baselines3" not in sys.modules

# Protocol 0 GLOBAL reference used by historical class pickles.
reference = b"catari_rl.vision\nSB3AtariCNN_Final\n"
archived = pickle.loads(reference + b".")
from atari_rl.vision import *
assert archived is vision.SB3AtariCNN_Final is SB3AtariCNN_Final
assert pickle.dumps(archived, protocol=0).startswith(reference)
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("width,heads,features,groups", [
    (3, 1, 17, 3), (10, 2, 17, 2), (13, 1, 7, 1), (12, 4, 7, 4),
])
def test_native_widths_construct_and_forward(width, heads, features, groups):
    model = AtariCNN_Final(d_model=width, num_heads=heads, features_dim=features, ff_dim=19).eval()
    assert model.final_fc.weight.shape == (features, width)
    with torch.inference_mode():
        assert model(torch.zeros(2, 4, 16, 16)).shape == (2, features)
    for scale in ("small", "medium", "large"):
        projection = getattr(model, f"proj_{scale}")
        norm = getattr(model, f"gn_{scale}")
        attention = getattr(model.attention_block, f"attn_{scale}")
        assert projection.out_channels == attention.mha.embed_dim == norm.num_channels == width
        assert attention.mha.num_heads == heads
        assert norm.num_groups == groups
    assert model.width_diagnostics() == {
        "d_model": width, "features_dim": features, "num_heads": heads,
        "ff_dim": 19, "rnn_hidden_size": None,
        "group_norm": {
            "gn_initial": {"channels": 48, "groups": 4},
            "block1.gn1": {"channels": 48, "groups": 4},
            "block1.gn2": {"channels": 48, "groups": 4},
            "block2.gn1": {"channels": 64, "groups": 4},
            "block2.gn2": {"channels": 64, "groups": 4},
            "block2.shortcut.1": {"channels": 64, "groups": 4},
            **{f"block3.gn{i}": {"channels": 64, "groups": 4} for i in (1, 2)},
            **{f"gn_{scale}": {"channels": width, "groups": groups}
               for scale in ("small", "medium", "large")},
        },
    }


@pytest.mark.parametrize("mode", ["LSTM", "GRU"])
@pytest.mark.parametrize("learned", [True, False])
def test_native_recurrent_width_is_independent(mode, learned):
    model = AtariCNN_Final(
        d_model=10, num_heads=2, features_dim=17, ff_dim=13, rnn_hidden_size=7,
        use_rnn=True, rnn_type=mode, learnable_init=learned,
    ).eval()
    assert model.rnn.input_size == 10
    assert model.final_fc.weight.shape == (17, 7)
    with torch.inference_mode():
        y, state = model(torch.zeros(3, 5, 4, 16, 16))
    assert y.shape == (3, 17)
    assert isinstance(state, tuple if mode == "LSTM" else torch.Tensor)
    assert all(s.shape == (1, 3, 7) for s in (state if mode == "LSTM" else (state,)))
    assert model.width_diagnostics()["rnn_hidden_size"] == 7


@pytest.mark.parametrize("which", ["native", "wrapper", "config"])
@pytest.mark.parametrize("key,value", [
    ("d_model", 0), ("features_dim", -1), ("ff_dim", True), ("num_heads", 0),
    ("ff_dim", 1.0), ("num_heads", 5),
])
def test_invalid_widths_fail_with_field_name(tmp_path, which, key, value):
    kw = {**SMALL, key: value}
    match = r"d_model.*12.*num_heads.*5" if value == 5 else rf"{key}.*positive integer"
    with pytest.raises(ValueError, match=match):
        if which == "native":
            AtariCNN_Final(**kw)
        elif which == "wrapper":
            SB3AtariCNN_Final(Images.observation_space, **kw)
        else:
            txt = CONFIG.read_text()
            for field, setting in kw.items():
                txt = re.sub(rf"(?m)^{field} = .*", f"{field} = {json.dumps(setting)}", txt)
            path = tmp_path / "model.toml"
            path.write_text(txt)
            load_config(path, "legacy", "smoke")


@pytest.mark.parametrize("which", ["native", "wrapper"])
def test_python_widths_accept_integral_scalars_without_coercing_booleans(which):
    kw = {field: np.int64(value) for field, value in SMALL.items()}
    if which == "native":
        model = AtariCNN_Final(**kw).eval()
        encoder = model
    else:
        model = SB3AtariCNN_Final(Images.observation_space, **kw).eval()
        encoder = model.cnn
    assert encoder.proj_small.out_channels == 12
    assert type(encoder.width_diagnostics()["d_model"]) is int
    with torch.inference_mode():
        assert model(torch.zeros(1, 4, 84, 84)).shape == (1, 20)
    with pytest.raises(ValueError, match="num_heads.*positive integer"):
        args = (Images.observation_space,) if which == "wrapper" else ()
        type(model)(*args, **dict(kw, num_heads=np.bool_(True)))


@pytest.mark.parametrize("which", ["native", "wrapper"])
def test_active_recurrent_width_is_validated(which):
    with pytest.raises(ValueError, match="rnn_hidden_size.*positive integer"):
        if which == "native":
            AtariCNN_Final(**SMALL, use_rnn=True, rnn_hidden_size=False)
        else:
            SB3AtariCNN_Final(Images.observation_space, **SMALL, use_rnn=True, rnn_hidden_size=False)


@pytest.mark.parametrize("section", ["top-level", "budget"])
def test_width_configuration_rejects_wrong_table(tmp_path, section):
    txt = CONFIG.read_text().replace("d_model = 512\n", "")
    if section == "top-level":
        txt = "d_model = 1024\n" + txt
    else:
        txt = txt.replace("[budget.smoke]", "[budget.smoke]\nd_model = 1024", 1)
    path = tmp_path / "misplaced.toml"
    path.write_text(txt)
    with pytest.raises(ValueError, match=r"d_model belongs in \[model\]"):
        load_config(path, "legacy", "smoke")


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.full((4, 84, 84), 127, np.uint8), {}

    def step(self, action):
        return np.zeros((4, 84, 84), np.uint8), 1., True, False, {}


def comparison_config():
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(SMALL)
    config["budget"].update(buffer_size=4, learning_starts=0, decisions=1)
    config["dqn"].update(batch_size=1, train_freq=1)
    return config


@pytest.mark.atari
def test_real_assault_q_networks_honor_smaller_visual_width():
    config = comparison_config()
    env, _, _ = make_env(config["protocol"], training=False, env_seed=43,
                         action_seed=44, observation_seed=45)
    try:
        model = build_model(env, config)
        model.policy.set_training_mode(False)
        obs = torch.as_tensor(env.reset())
        with torch.inference_mode():
            for net in (model.q_net, model.q_net_target):
                extract = net.features_extractor
                assert extract.cnn.proj_small.out_channels == 12
                assert extract.linear[0].weight.shape == (20, 20)
                assert net.extract_features(obs, extract).shape == (1, 20)
                assert torch.isfinite(net(obs)).all()
    finally:
        env.close()


class InMemoryRun:
    def __init__(self, path):
        self.path = path
        self.training = {}

    def phase(self, name, **data):
        assert name == "training"
        self.training.update(data)


def write_manifest(path, config, training):
    (path / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "width-check", "config": config,
        "seeds": seeds_for(42), "training": training,
    }))


def use_synthetic_evaluation(monkeypatch, original):
    predictions = []
    sample = np.arange(4 * 84 * 84).reshape(1, 4, 84, 84).astype(np.uint8)
    pixels = torch.from_numpy(sample)
    original.policy.set_training_mode(False)

    def checked_episode(env, restored, **_):
        restored.policy.set_training_mode(False)
        with torch.inference_mode():
            for old, new in ((original.q_net, restored.q_net), (original.q_net_target, restored.q_net_target)):
                assert torch.equal(old(pixels), new(pixels))
            np.testing.assert_array_equal(
                original.predict(sample, deterministic=True)[0],
                restored.predict(sample, deterministic=True)[0],
            )
        predictions.append(restored)
        return [{"return": 1.0, "length": 1}]

    monkeypatch.setattr("atari_rl.evaluation.make_env", lambda *a, **kw: (Images(), {}, None))
    monkeypatch.setattr("atari_rl.evaluation.collect_episodes", checked_episode)
    return predictions


@pytest.mark.parametrize("case", [
    "new", "old_expanded", "old_zero", "old_fraction", "old_integral",
    "bad_manifest", "old_disagree", "old_kwargs_disagree", "new_zero",
])
def test_evaluation_widths_round_trip(tmp_path, monkeypatch, case):
    config = comparison_config()
    stored = comparison_config()
    legacy = case.startswith("old_")
    requested = {"old_zero": 0, "old_fraction": 12.5, "new_zero": 0}.get(case, 12)
    config["model"]["d_model"] = requested
    if legacy:
        stored["model"]["d_model"] = 20
    original = build_model(Images(), stored)
    if legacy:
        # Historical SB3 saved the requested width even when its wrapper expanded the graph.
        saved_width = {"old_kwargs_disagree": 8, "old_integral": np.int64(12)}.get(case, requested)
        original.policy_kwargs["features_extractor_kwargs"] = dict(
            stored["model"], d_model=saved_width,
        )
    if case == "old_disagree":
        original.q_net_target.features_extractor.cnn.proj_small = torch.nn.Conv2d(48, 12, 1)
    checkpoint = save_checkpoint(original, tmp_path / "checkpoint.zip")
    training = {"status": "completed", "checkpoint": checkpoint}
    if not legacy:
        widths = dict(original.q_net.features_extractor.cnn.width_diagnostics(), requested_d_model=requested)
        if case == "bad_manifest":
            widths["group_norm"]["gn_small"]["groups"] = 2
        training["model_widths"] = widths
    write_manifest(tmp_path, config, training)
    predictions = use_synthetic_evaluation(monkeypatch, original)

    output = tmp_path / "evaluation.json"
    if case in ("bad_manifest", "old_disagree", "old_kwargs_disagree", "new_zero"):
        with pytest.raises(ValueError, match="widths"):
            evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
        assert not predictions
        return
    receipt = evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
    assert len(predictions) == 1
    assert receipt["model_widths"]["requested_d_model"] == requested
    assert receipt["model_widths"]["d_model"] == (20 if legacy else 12)
    assert receipt["model_widths"]["features_dim"] == 20
    assert receipt["model_widths"]["group_norm"]["gn_small"]["groups"] == 4


def test_training_records_effective_model_widths(tmp_path):
    config = comparison_config()
    run = InMemoryRun(tmp_path)

    class FrameCounter:
        def getFrameNumber(self):
            return 0

    with patch("atari_rl.training.make_env", return_value=(Images(), {}, FrameCounter())):
        train_reference(run, config, seeds_for(42))
    widths = run.training["model_widths"]
    assert widths["requested_d_model"] == widths["d_model"] == 12
    assert widths["features_dim"] == 20
    assert widths["group_norm"]["gn_small"] == {"channels": 12, "groups": 4}
