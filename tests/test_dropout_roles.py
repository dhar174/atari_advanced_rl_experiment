import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from atari_rl.artifacts import Run
from atari_rl.config import load_config, seeds_for
from atari_rl.evaluation import evaluate_checkpoint
from atari_rl.protocol import make_env
from atari_rl.training import build_model, reference_model_dropout, save_checkpoint, train_reference
from atari_rl.vision import AtariCNN_Final, MultiScaleAttentionBlock, SimpleAttentionBlock


CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"
SMALL = dict(d_model=16, features_dim=11, ff_dim=19)
ROLES = dict(spatial_dropout=0.2, residual_dropout=0.3, attention_dropout=0.4,
             attention_mlp_dropout=0.5, coord_mlp_dropout=[0.6, 0.7, 0.8])
ZERO = dict.fromkeys(("spatial_dropout", "residual_dropout",
                      "attention_dropout", "attention_mlp_dropout"), 0.0)


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def pixels():
    return torch.linspace(0, 1, 3 * 4 * 16 * 16).reshape(3, 4, 16, 16)


def test_dropout2d_is_called_in_the_stem_even_at_default_zero():
    model = AtariCNN_Final(**SMALL).train()
    seen = []
    handle = model.dropout2d.register_forward_hook(
        lambda _module, args, output: seen.append((args[0], output)),
    )
    try:
        with torch.inference_mode():
            model(pixels())
    finally:
        handle.remove()
    assert model.dropout2d.p == 0
    assert len(seen) == 1 and torch.equal(*seen[0])


@pytest.mark.parametrize("role", list(ROLES))
def test_named_settings_only_change_their_own_probability(role):
    model = AtariCNN_Final(**SMALL, p_dropout=0.25, coord_mode="learnable", **{role: ROLES[role]})
    expected = dict(spatial_dropout=0.0, residual_dropout=0.1, attention_dropout=0.25,
                    attention_mlp_dropout=0.25, coord_mlp_dropout=[0.1, 0.2, 0.1])
    expected[role] = ROLES[role]
    assert model.dropout_diagnostics() == expected
    assert model.dropout2d.p == expected["spatial_dropout"]
    for block in (model.block1, model.block2, model.block3):
        assert block.dropout.p == expected["residual_dropout"]
    for scale in ("small", "medium", "large"):
        attention = getattr(model.attention_block, f"attn_{scale}")
        assert attention.mha.dropout == expected["attention_dropout"]
        assert attention.ff[2].p == expected["attention_mlp_dropout"]
    coord_layers = [layer for layer in model.coord_conv.coord_mlp if isinstance(layer, torch.nn.Dropout)]
    assert [layer.p for layer in coord_layers] == expected["coord_mlp_dropout"]


@pytest.mark.parametrize("cls", [SimpleAttentionBlock, MultiScaleAttentionBlock])
def test_attention_constructors_keep_positional_shorthand_and_independent_override(cls):
    args = (16, 4, 19, True)
    block = cls(*args, attention_mlp_dropout=0.25)
    layers = (block,) if cls is SimpleAttentionBlock else (
        block.attn_small, block.attn_medium, block.attn_large,
    )
    for layer in layers:
        assert layer.mha.dropout == 1.0
        assert layer.ff[2].p == 0.25


@pytest.mark.parametrize("value,expected", [
    (np.bool_(True), 1.0), (np.bool_(False), 0.0), (torch.tensor(0.25), 0.25),
])
def test_legacy_shorthand_accepts_working_scalar_inputs(value, expected):
    model = AtariCNN_Final(**SMALL, p_dropout=value).train()
    settings = model.dropout_diagnostics()
    assert settings["attention_dropout"] == settings["attention_mlp_dropout"] == expected
    with torch.inference_mode():
        assert model(pixels()).isfinite().all()


@pytest.mark.parametrize("value", ["0.25", np.array([0.1, 0.2]), float("inf")])
def test_legacy_shorthand_rejects_invalid_chances(value):
    with pytest.raises(ValueError, match="p_dropout.*finite probability"):
        AtariCNN_Final(**SMALL, p_dropout=value)


@pytest.mark.parametrize("role", list(ROLES))
def test_nonzero_role_changes_actual_training_output(role):
    values = {**ZERO, "coord_mlp_dropout": [0.0, 0.0, 0.0]}
    torch.manual_seed(42)
    model = AtariCNN_Final(**SMALL, coord_mode="learnable", **values).train()
    torch.manual_seed(42)
    affected = AtariCNN_Final(
        **SMALL, coord_mode="learnable",
        **{**values, role: [1.0, 1.0, 1.0] if role == "coord_mlp_dropout" else 1.0},
    ).train()
    with torch.inference_mode():
        assert not torch.equal(model(pixels()), affected(pixels()))
        assert torch.equal(model.eval()(pixels()), affected.eval()(pixels()))


def test_spatial_dropout_reaches_block_one_and_disables_in_eval():
    model = AtariCNN_Final(**SMALL, **{**ZERO, "spatial_dropout": 1.0})
    seen = []
    handle = model.block1.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    try:
        with torch.inference_mode():
            model.train()(pixels())
            model.eval()(pixels())
    finally:
        handle.remove()
    train_input, eval_input = seen
    assert torch.count_nonzero(train_input) == 0
    assert torch.count_nonzero(eval_input) > 0


@pytest.mark.parametrize("mode", ["feedforward", "LSTM", "GRU"])
def test_dropout_masks_in_native_train_mode_and_deterministic_eval(mode):
    x = pixels()
    recurrent = mode != "feedforward"
    if recurrent:
        x = x.unsqueeze(1).expand(-1, 5, -1, -1, -1)
    opts = dict(SMALL, use_rnn=recurrent, rnn_type=mode, rnn_hidden_size=7, coord_mode="learnable")
    active = AtariCNN_Final(**opts, **ROLES)
    disabled = AtariCNN_Final(**opts, **ZERO, coord_mlp_dropout=[0.0] * 3)

    def forward(model, seed):
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = model(x)
        return out[0] if recurrent else out

    assert not torch.equal(forward(active.train(), 41), forward(active.train(), 42))
    assert torch.equal(forward(active.eval(), 41), forward(active.eval(), 42))
    assert torch.equal(forward(disabled.train(), 41), forward(disabled.train(), 42))
    if recurrent:
        assert active.rnn.num_layers == 1 and active.rnn.dropout == 0.0


@pytest.mark.parametrize("settings,name", [
    ({"spatial_dropout": float("nan")}, "spatial_dropout"),
    ({"residual_dropout": True}, "residual_dropout"),
    ({"attention_dropout": -0.2}, "attention_dropout"),
    ({"attention_mlp_dropout": 1.01}, "attention_mlp_dropout"),
    ({"coord_mode": "learnable", "coord_mlp_dropout": [0.0, 0.2]}, "coord_mlp_dropout"),
    ({"coord_mode": "learnable", "coord_mlp_dropout": [0.0, False, 1.0]}, "coord_mlp_dropout"),
    ({"coord_mlp_dropout": [0.0, 0.2, 0.3]}, "coord_mlp_dropout.*learnable"),
])
def test_python_validation_rejects_invalid_dropout_settings(settings, name):
    with pytest.raises(ValueError, match=name):
        AtariCNN_Final(**SMALL, **settings)


@pytest.mark.parametrize("insertion,message", [
    ("spatial_dropout = 0.3\n", r"spatial_dropout belongs in \[model\]"),
    (None, "attention_dropout"),
])
def test_config_rejects_misplaced_or_invalid_dropout(tmp_path, insertion, message):
    source = CONFIG.read_text()
    if insertion is None:
        source = source.replace("[model]", "[model]\nattention_dropout = -0.2")
    else:
        source = insertion + source
    path = tmp_path / "config.toml"
    path.write_text(source)
    with pytest.raises(ValueError, match=message):
        load_config(path, "legacy", "smoke")


def comparison(tmp_path):
    extras = "\n".join(f"{role} = {json.dumps(val)}" for role, val in ROLES.items())
    txt = CONFIG.read_text().replace("[model]", f"[model]\n{extras}").replace(
        'coord_mode = "sinusoidal"', 'coord_mode = "learnable"',
    )
    path = tmp_path / "config.toml"
    path.write_text(txt)
    config = load_config(path, "legacy", "smoke")
    config["model"].update(SMALL)
    config["dqn"].update(batch_size=1, train_freq=1)
    config["budget"].update(buffer_size=4, learning_starts=0, decisions=1)
    return config


@pytest.mark.atari
def test_real_assault_online_training_calls_spatial_dropout(tmp_path):
    config = comparison(tmp_path)
    env, _, _ = make_env(config["protocol"], training=True, env_seed=43,
                         action_seed=44, observation_seed=45)
    try:
        model = build_model(env, config)
        model.policy.set_training_mode(True)
        obs = torch.as_tensor(env.reset())
        stem = model.q_net.features_extractor.cnn.dropout2d
        seen = []
        handle = stem.register_forward_hook(lambda _, args, out: seen.append((args[0], out)))
        try:
            model.q_net(obs).square().mean().backward()
        finally:
            handle.remove()
        assert len(seen) == 1 and not torch.equal(*seen[0])
        assert model.q_net.features_extractor.cnn.coord_conv.conv.weight.grad.isfinite().all()
        assert not model.q_net_target.features_extractor.cnn.dropout2d.training
    finally:
        env.close()


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)
    action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.full((4, 84, 84), 127, dtype=np.uint8), {}

    def step(self, action):
        return np.zeros((4, 84, 84), dtype=np.uint8), 1., True, False, {}


@pytest.mark.parametrize("network", ["q_net", "q_net_target"])
def test_checkpoint_check_reads_actual_dropout_on_every_scale(tmp_path, network):
    config = comparison(tmp_path)
    model = build_model(Images(), config)
    try:
        cnn = getattr(model, network).features_extractor.cnn
        cnn.attention_block.attn_large.ff[2].p = 0.9
        with pytest.raises(ValueError, match="attention_mlp_dropout.*disagree"):
            reference_model_dropout(model, config)
    finally:
        model.get_env().close()


@pytest.mark.parametrize("tamper", [None, "config", "training", "saved"])
def test_checkpoint_dropout_metadata_and_both_networks(tmp_path, monkeypatch, tamper):
    config = comparison(tmp_path)
    assert config["dropout"] == ROLES
    initial = {"config": config, "seeds": seeds_for(42)}

    class FrameCounter:
        def getFrameNumber(self):
            return 0

    monkeypatch.setattr("atari_rl.training.make_env", lambda *a, **kw: (Images(), {}, FrameCounter()))
    monkeypatch.setattr("atari_rl.evaluation.make_env", lambda *a, **kw: (Images(), {}, None))
    path = tmp_path / "run"
    with Run(path, initial) as run:
        train_reference(run, config, initial["seeds"])
        assert run.data["training"]["dropout"] == ROLES
        receipt = evaluate_checkpoint(path, path / "evaluation.json", episodes=1, mode="deterministic")
        run.phase("evaluation", status="completed")
        run.complete()
    file = path / "manifest.json"
    manifest = json.loads(file.read_text())
    if tamper in ("config", "training"):
        manifest[tamper]["dropout"]["spatial_dropout"] = 0.95
    if tamper == "saved":
        model = build_model(Images(), {**config, "model": {**config["model"], "spatial_dropout": 0.95}})
        manifest["training"]["checkpoint"] = save_checkpoint(model, path / "different.zip")
    if tamper is not None:
        file.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="dropout"):
            evaluate_checkpoint(path, path / "bad.json", episodes=1, mode="deterministic")
    else:
        assert receipt["dropout"] == ROLES and receipt["episodes"][0]["return"] == 1.0
