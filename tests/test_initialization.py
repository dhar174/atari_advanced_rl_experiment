from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import DQN
import torch
from torch import nn

from atari_rl.config import load_config, seeds_for
from atari_rl.evaluation import evaluate_checkpoint
from atari_rl.training import LossLogger, build_model, save_checkpoint, seed_process
from atari_rl.vision import AtariCNN_Final, FiLMGatedConv2d, GatedConv2d


CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"
SMALL = dict(d_model=16, features_dim=16, ff_dim=32)
PROFILES = ["role_aware", "near_identity_gates"]


def test_specialized_weights_survive_one_owned_write(monkeypatch):
    torch.set_num_threads(2)
    model = AtariCNN_Final(**SMALL)
    writes = defaultdict(list)

    def trace(name, fn):
        def wrapper(parameter, *args, **kwargs):
            output = fn(parameter, *args, **kwargs)
            writes[id(parameter)].append((name, parameter.detach().clone()))
            return output
        return wrapper

    for name in ("xavier_normal_", "xavier_uniform_", "kaiming_normal_", "constant_", "orthogonal_"):
        monkeypatch.setattr(nn.init, name, trace(name, getattr(nn.init, name)))
    model._initialize_weights()
    weights = {
        "block1.se.fc2.weight": "xavier_normal_",
        "block1.gconv1.film_gamma.weight": "xavier_normal_",
        "block1.gconv1.film_beta.weight": "xavier_normal_",
        "attention_block.attn_small.mha.in_proj_weight": "xavier_normal_",
        "attention_block.attn_small.mha.out_proj.weight": "xavier_normal_",
        "proj_small.weight": "kaiming_normal_",
        "final_fc.weight": "kaiming_normal_",
        "gn_initial.weight": "constant_",
    }
    for name, param in model.named_parameters():
        if name == "coord_conv.freq_bands":
            assert id(param) not in writes
            continue
        actions = writes[id(param)]
        assert len(actions) == 1, (name, [action for action, _ in actions])
        assert torch.equal(param, actions[0][1])
        if name in weights:
            assert actions[0][0] == weights[name]
    assert torch.equal(model.gn_initial.weight, torch.ones_like(model.gn_initial.weight))
    assert torch.count_nonzero(model.block1.se.fc2.bias) == 0


def test_conflicting_tied_specialized_weights_fail_before_writes():
    model = AtariCNN_Final(**SMALL)
    block = model.block1.gconv1
    block.film_beta.weight = block.film_gamma.weight
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"initialization.*(film_gamma|film_beta)"):
        model._initialize_weights()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())


@pytest.mark.parametrize("profile", PROFILES)
def test_standalone_dense_and_residual_gates(profile):
    from atari_rl.vision import initialize_vision

    root = nn.ModuleDict({"gated": GatedConv2d(4, 8), "film": FiLMGatedConv2d(4, 8)})
    initialize_vision(root, profile)
    expected = math.log(9) if profile == "near_identity_gates" else 0
    for conv in (root["gated"].gate_conv, root["film"].film_gamma):
        torch.testing.assert_close(conv.bias, torch.full_like(conv.bias, expected), rtol=0, atol=0)
    assert torch.count_nonzero(root["film"].film_beta.bias) == 0
    x = torch.rand(2, 4, 5, 7, requires_grad=True)
    y1, y2 = root["gated"](x), root["film"](x)
    assert y1.shape == y2.shape == (2, 8, 5, 7)
    (y1.square().mean() + y2.square().mean()).backward()
    assert all(p.grad.isfinite().all() for p in root.parameters())


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("coord,se", [
    ("sinusoidal", {"se_mode": "expanded"}),
    ("learnable", {"se_mode": "compact"}),
    ("radial", {"se_hidden_channels": [7, 11, 19]}),
    ("linear", {"se_mode": "expanded"}),
])
def test_diagnostics_and_supported_visual_modes(profile, coord, se):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = AtariCNN_Final(**SMALL, coord_mode=coord, init_profile=profile, **se)
    model.attention_block.attn_small.record_attention = True
    model.attention_block.attn_large.eval()
    flags = [m.training for m in model.modules()]
    maps = model.attention_block.attn_small.attention_maps
    rng = torch.random.get_rng_state()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    report = model.initialization_diagnostics()
    assert report["profile"] == profile and report["input_batch"] == 3
    assert len(report["gates"]) == 9
    assert report["parameters"]["block1.se.fc2.weight"]["std"] > 0
    for gate in report["gates"].values():
        assert gate["count"] > 0
        assert 0 <= gate["min"] <= gate["mean"] <= gate["max"] <= 1
        if profile == "near_identity_gates":
            assert 0.85 <= gate["mean"] <= 0.95
            assert gate["saturation_fraction"] < 0.01
        else:
            assert gate["saturation_fraction"] < 0.05
    assert [m.training for m in model.modules()] == flags
    assert model.attention_block.attn_small.record_attention is True and maps == []
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.state_dict().items())
    model.attention_block.attn_small.record_attention = False
    out = model(torch.rand(2, 4, 84, 84))
    assert out.shape == (2, 16) and out.isfinite().all()
    out.square().mean().backward()
    assert model.block1.se.fc2.weight.grad.isfinite().all()


def test_profiles_reproducible_and_only_change_gate_roles():
    def seeded(profile):
        torch.manual_seed(42)
        return AtariCNN_Final(**SMALL, init_profile=profile).state_dict()
    a, b, opt = seeded("role_aware"), seeded("role_aware"), seeded("near_identity_gates")
    assert list(a) == list(b) == list(opt)
    assert all(torch.equal(a[name], b[name]) for name in a)
    changed = {name for name in a if not torch.equal(a[name], opt[name])}
    assert changed == {name for name in a if any(role in name for role in
                      (".film_gamma.", ".film_beta.weight", ".se.fc2."))}


def test_bfloat16_diagnostic_does_not_round_saturation_cutoff():
    torch.set_num_threads(2)
    model = AtariCNN_Final(**SMALL).to(torch.bfloat16)
    gamma = model.block1.gconv1.film_gamma
    with torch.no_grad():
        gamma.weight.zero_()
        gamma.bias.fill_(4.5)
    reading = model.initialization_diagnostics()["gates"]["block1.gconv1.film_gamma"]
    assert reading["min"] == reading["max"] == 0.98828125
    assert reading["saturation_fraction"] == 0.0


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("rnn_type", ["LSTM", "GRU"])
def test_recurrent_forward_with_explicit_state(profile, rnn_type):
    torch.set_num_threads(2)
    model = AtariCNN_Final(**SMALL, use_rnn=True, rnn_type=rnn_type, rnn_hidden_size=8,
                           learnable_init=True, init_profile=profile)
    h = torch.zeros(1, 2, 8)
    state = (h, h.clone()) if rnn_type == "LSTM" else h
    out, final = model(torch.rand(2, 3, 4, 84, 84), state)
    assert out.shape == (2, 16) and out.isfinite().all()
    assert (final[0] if isinstance(final, tuple) else final).shape == h.shape
    out.square().mean().backward()
    assert model.rnn.weight_hh_l0.grad.isfinite().all()
    assert torch.count_nonzero(model.h0) == 0


@pytest.mark.parametrize("setting,where", [
    ('init_profile = "legacy_overwrite"', "[model]"),
    ('init_profile = "unknown"', "[model]"),
    ("init_profile = true", "[model]"),
    ('init_profile = "near_identity_gates"', ""),
    ('init_profile = "near_identity_gates"', "[budget.smoke]"),
])
def test_invalid_profile_config(tmp_path, setting, where):
    src = "\n".join(line for line in CONFIG.read_text().splitlines() if not line.startswith("init_profile"))
    src = src.replace(where, where + "\n" + setting, 1) if where else setting + "\n" + src
    gen = tmp_path / "invalid.toml"
    gen.write_text(src)
    with pytest.raises(ValueError, match="init_profile"):
        load_config(gen, "legacy", "smoke")


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.full(self.observation_space.shape, 127, dtype=np.uint8), {}

    def step(self, action):
        return np.full(self.observation_space.shape, 63, dtype=np.uint8), 1.25, True, False, {}


@pytest.mark.parametrize("profile", PROFILES + ["legacy_overwrite"])
def test_sb3_restore_and_initialization_provenance(tmp_path, monkeypatch, profile):
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(SMALL)
    if profile == "legacy_overwrite":
        config["model"].pop("init_profile", None)
    else:
        config["model"]["init_profile"] = profile
    config["dqn"].update(batch_size=1, train_freq=1)
    config["budget"].update(buffer_size=4, learning_starts=0, decisions=1)
    seeds = seeds_for(42)
    seed_process(seeds, "train")
    model = build_model(Images(), config)
    try:
        model.set_logger(LossLogger(None, []))
        model.learn(total_timesteps=1)
        assert model.num_timesteps == model._n_updates == 1
        checkpoint = save_checkpoint(model, tmp_path / "checkpoint.zip")
    finally:
        model.get_env().close()
    loaded = DQN.load(tmp_path / checkpoint["path"], device="cpu", custom_objects={"buffer_size": 1})
    assert loaded.policy_kwargs["features_extractor_kwargs"] == config["model"]
    for name, parameter in model.policy.state_dict().items():
        assert torch.equal(loaded.policy.state_dict()[name], parameter)
    manifest = {
        "schema_version": 1, "run_id": "test-init", "config": config, "seeds": seeds,
        "training": {"status": "completed", "checkpoint": checkpoint},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr("atari_rl.evaluation.make_env", lambda *a, **kw: (Images(), {}, None))
    result = evaluate_checkpoint(tmp_path, tmp_path / "evaluation.json", episodes=1, mode="deterministic")
    assert result["initialization"]["profile"] == profile
    assert result["episodes"][0]["return"] == 1.25

    def unexpected(*args, **kwargs):
        pytest.fail("created evaluation environment after mismatched initialization")
    monkeypatch.setattr("atari_rl.evaluation.make_env", unexpected)
    for invalid in ("role_aware" if profile == "near_identity_gates" else "near_identity_gates", None):
        wrong = deepcopy(manifest)
        wrong["config"]["model"]["init_profile"] = invalid
        path.write_text(json.dumps(wrong))
        dest = tmp_path / f"bad-{invalid}.json"
        with pytest.raises(ValueError, match=r"initialization|init_profile"):
            evaluate_checkpoint(tmp_path, dest, episodes=1, mode="deterministic")
        assert json.loads(dest.read_text())["status"] == "failed"
