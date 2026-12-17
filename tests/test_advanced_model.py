"""Native construction, recurrent state and pixel-boundary contracts."""
from dataclasses import asdict, replace

import pytest
import torch
from torch import nn

from advanced_smoke import FULL, small
from atari_rl.attention_diagnostics import capture_attention
from atari_rl.models import AdvancedModelConfig, build_advanced_model, build_model_pair
from atari_rl.models.memory import MemoryCore
from atari_rl.vision import AtariVisualEncoder


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("dueling", [False, True])
@torch.no_grad()
def test_sequence_and_single_step(cell, learned, dueling):
    config = small(cell, learned, dueling)
    model = build_advanced_model(config).eval()
    assert isinstance(model.vision_encoder[0], AtariVisualEncoder)
    core = model.memory_core
    assert isinstance(core.rnn, getattr(nn, cell))
    assert [module for module in model.modules() if isinstance(module, nn.RNNBase)] == [core.rnn]
    templates = {"h0", "c0"} if cell == "LSTM" else {"h0"}
    assert set(dict(core.named_parameters(recurse=False))) == (templates if learned else set())
    assert set(dict(core.named_buffers())) == (set() if learned else templates)
    state = model.initial_state(3)
    for tensor in state if cell == "LSTM" else (state,):
        assert tensor.shape == (2, 3, 11)
        tensor.fill_(0.4)
    x = torch.rand(3, 5, 4, 84, 84)
    q, last = model(x, state)
    assert q.shape == (3, 5, 2, 4, 7)
    selected, _ = model(x, state, head_idx=1)
    assert selected.shape == (3, 5, 4, 7)
    torch.testing.assert_close(selected, q[:, :, 1], rtol=0, atol=0)
    first, carry = model(x[:, :-1], state)
    final, end = model(x[:, -1], carry)
    assert final.shape == (3, 1, 2, 4, 7)
    torch.testing.assert_close(torch.cat((first, final), dim=1), q)
    torch.testing.assert_close(last, end)
    assert not torch.equal(model(x)[0], q)


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
def test_state_ownership_and_validation(cell):
    core = MemoryCore(16, small(cell).memory)
    x = torch.rand(1, 3, 16)
    initial = core.initial_state(1)
    h = initial[0] if cell == "LSTM" else initial
    assert h.data_ptr() != core.h0.data_ptr()
    out, _ = core(x)
    assert out.shape == (1, 3, 11)
    out.sum().backward()
    for template in core.parameters(recurse=False):
        assert template.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="state"):
        core(x, h if cell == "LSTM" else (h, h))
    for bad in (h[:1], h.double(), h.to("meta")):
        with pytest.raises(ValueError, match="state"):
            core(x, (h, bad) if cell == "LSTM" else bad)
    with pytest.raises(ValueError, match="batch_size"):
        core.initial_state(True)
    with pytest.raises(ValueError, match="features"):
        core(x[:, :0])


def assert_registered(model):
    names = set(dict(model.named_parameters()))
    assert {"vision_encoder.0.coord_conv.conv.weight", "vision_encoder.1.weight",
            "memory_core.rnn.weight_hh_l1", "value_head.trunk.0.weight_sigma"} <= names
    for i in range(model.config.value.ensemble_size):
        for part in ("value", "advantage") if model.config.value.dueling else ("direct",):
            assert f"value_head.heads.{i}.{part}.weight_mu" in names


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
@pytest.mark.parametrize("learned", [False, True])
def test_autocast_accepts_default_and_explicit_state(cell, learned):
    model = build_advanced_model(small(cell, learned)).eval()
    x = torch.rand(1, 2, 4, 84, 84)
    initial = model.initial_state(1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        q, carry = model(x)
        explicit, _ = model(x, initial)
        continued, _ = model(x[:, 0], carry)
    assert q.shape == explicit.shape == (1, 2, 2, 4, 7)
    assert continued.shape == (1, 1, 2, 4, 7)
    assert all(torch.isfinite(output).all() for output in (q, explicit, continued))
    if learned:
        q.float().sum().backward()
        assert all(template.grad.abs().sum() > 0 for template in model.memory_core.parameters(recurse=False))


@pytest.mark.parametrize("dueling", [False, True])
def test_online_target_ownership_and_missing_registration_control(dueling):
    online, target = build_model_pair(small(dueling=dueling))
    for model in (online, target):
        assert_registered(model)
    assert set(online.modules()).isdisjoint(target.modules())
    torch.testing.assert_close(online.state_dict(), target.state_dict(), rtol=0, atol=0)
    def storage(model):
        return {x.untyped_storage().data_ptr() for x in model.state_dict().values()}
    assert storage(online).isdisjoint(storage(target))
    # A plain list can still run forwards while hiding all its parameters.
    heads = list(online.value_head.heads)
    del online.value_head.heads
    online.value_head.heads = heads
    with pytest.raises(AssertionError):
        assert_registered(online)


@torch.no_grad()
def test_pixel_boundary_is_shared_and_scales_once():
    config = small()
    raw = build_advanced_model(replace(config, encoding="raw_uint8")).eval()
    unit = build_advanced_model(config).eval()
    unit.load_state_dict(raw.state_dict())
    pattern = torch.arange(4 * 84 * 84).to(torch.uint8).reshape(config.chw)
    pixels = torch.stack((pattern * 0, torch.full_like(pattern, 255), pattern))[None]
    expected = pixels.float() / 255
    seen = []
    for model in (raw, unit):
        model.vision_encoder[0].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    a = raw(pixels)
    b = unit(expected)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(seen) == 2
    for x in seen:
        assert torch.equal(x, expected)
        assert not torch.equal(x, expected / 255)
    for invalid in (expected, pattern, pixels[:, :0], pixels[..., :-1]):
        with pytest.raises(ValueError):
            raw(invalid)
    with pytest.raises(ValueError):
        unit(pixels)


@torch.no_grad()
def test_attention_capture_keeps_batch_and_timestep():
    model = build_advanced_model(small()).eval()
    branch = {"medium": model.vision_encoder[0].attention_block.attn_medium}
    x = torch.rand(2, 3, 4, 84, 84)
    with capture_attention(branch, sample=(1, 2)) as capture:
        model(x)
    with capture_attention(branch) as reference:
        model(x[1:2, 2])
    item, = capture.maps
    assert item.sample == (1, 2)
    torch.testing.assert_close(item.weights, reference.maps[0].weights)


@pytest.mark.parametrize("section,key,value", [
    (None, "version", True), (None, "version", 2), (None, "encoder", "unknown"),
    (None, "chw", [4.0, 84, 84]), (None, "encoding", "guess"), (None, "dueling", True),
    ("vision", "num_heads", 3), ("vision", "features_dim", False), ("vision", "coord_mode", "bad"),
    ("vision", "se_reduction_ratio", 2), ("vision", "attention_dropout", True),
    ("memory", "learnable_init", 1), ("memory", "layers", True), ("memory", "cell", "RNN"),
    ("memory", "hidden_size", 0), ("value", "dueling", 0), ("value", "noise", "bad"),
    ("value", "hidden_dims", "empty"), ("value", "hidden_dims", [3, True]), ("value", "quantiles", 0),
    ("value", "actions", -1), ("value", "ensemble_size", False), ("value", "sigma_init", float("nan")),
    ("value", "sigma_init", -1), ("value", "sigma_init", 1e300),
    ("value", "sigma_init", 10**400), ("value", "typo", 1),
])
def test_invalid_settings_rejected_before_construction(section, key, value):
    data = asdict(FULL)
    (data if section is None else data[section])[key] = value
    with pytest.raises(ValueError):
        AdvancedModelConfig.from_dict(data)


def test_visual_overrides_survive_round_trip():
    data = asdict(small())
    data["vision"].update(coord_mode="learnable", coord_mlp_dropout=[.1, .2, .3],
                          init_profile="near_identity_gates", se_hidden_channels=[5, 6, 7])
    config = AdvancedModelConfig.from_dict(data)
    assert AdvancedModelConfig.from_dict(asdict(config)) == config
    cnn = build_advanced_model(config).vision_encoder[0]
    assert cnn.init_profile == "near_identity_gates"
    assert cnn.block2.se.fc1.out_channels == 6
    assert cnn.dropout_diagnostics()["coord_mlp_dropout"] == [.1, .2, .3]
