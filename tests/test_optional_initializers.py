from collections import defaultdict

import pytest
import torch
from torch import nn

from atari_rl.vision import initialize_vision


PROFILES = ("role_aware", "near_identity_gates")


@pytest.mark.parametrize("padding", [None, 0, -1])
def test_embedding_initializes_real_weight_and_preserves_padding(padding):
    layer = nn.Embedding(7, 4, padding_idx=padding)
    label = layer.padding_idx
    torch.manual_seed(42)
    expected = nn.init.xavier_normal_(torch.empty_like(layer.weight))
    if padding is not None:
        assert label == padding % 7
        expected[label].zero_()
    torch.manual_seed(42)
    initialize_vision(layer)
    assert torch.equal(layer.weight, expected)
    assert layer.weight.isfinite().all()
    layer(torch.arange(7)).sum().backward()
    assert layer.weight.grad is not None
    if label is not None:
        assert not layer.weight.grad[label].any()
        assert layer.weight.grad[(label + 1) % 7].any()


def test_frozen_supplied_embedding_not_reinitialized():
    supplied = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    frozen = nn.Embedding.from_pretrained(supplied.clone(), freeze=True, padding_idx=6)
    # Generic fallback must also respect the frozen owner when a weight is tied.
    projection = nn.Linear(4, 7, bias=False)
    projection.weight = frozen.weight
    rng = torch.random.get_rng_state()
    initialize_vision(nn.ModuleList([projection, frozen]))
    assert not frozen.weight.requires_grad
    assert torch.equal(frozen.weight, supplied)
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_padded_embedding_applies_one_weight_write():
    layer = nn.Embedding(7, 4, padding_idx=6)
    version = layer.weight._version
    initialize_vision(layer)
    assert layer.weight._version == version + 1
    assert not layer.weight[6].any()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("bias,extra_bias", [(False, False), (False, True), (True, False), (True, True)])
def test_attention_matches_pytorch_projection_layout_and_backprop(split, bias, extra_bias):
    torch.set_num_threads(2)
    kdim, vdim = (6, 4) if split else (8, 8)
    layer = nn.MultiheadAttention(
        8, 2, kdim=kdim, vdim=vdim, bias=bias, add_bias_kv=extra_bias, batch_first=True,
    )
    torch.manual_seed(42)
    expected = {
        name: (torch.zeros_like(param) if name in ("in_proj_bias", "out_proj.bias")
               else nn.init.xavier_normal_(torch.empty_like(param)))
        for name, param in layer.named_parameters()
    }
    torch.manual_seed(42)
    initialize_vision(layer)
    assert {"q_proj_weight", "k_proj_weight", "v_proj_weight"}.issubset(expected) is split
    assert ("in_proj_weight" in expected) is not split
    assert ("in_proj_bias" in expected) is bias
    assert ("bias_k" in expected and "bias_v" in expected) is extra_bias
    assert all(torch.equal(param, expected[name]) for name, param in layer.named_parameters())

    q, k, v = torch.rand(2, 3, 8), torch.rand(2, 5, kdim), torch.rand(2, 5, vdim)
    mask = torch.tensor([[False, False, True, True, True], [False, False, False, False, True]])
    y, weights = layer(q, k, v, key_padding_mask=mask)
    assert y.shape == (2, 3, 8) and y.isfinite().all()
    assert weights.shape == (2, 3, 5 + int(extra_bias)) and weights.isfinite().all()
    y.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())


@pytest.mark.parametrize("norm_first,bias", [(False, True), (True, False)])
def test_embedding_transformer_graph_and_single_owner(norm_first, bias, monkeypatch):
    torch.set_num_threads(2)
    graph = nn.Sequential(
        nn.Embedding(10, 8, padding_idx=0),
        nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0, batch_first=True,
                                   norm_first=norm_first, bias=bias),
    )
    writes = defaultdict(list)

    def trace(name, fn):
        def record(tensor, *args, **kwargs):
            result = fn(tensor, *args, **kwargs)
            writes[id(tensor)].append((name, tensor.detach().clone()))
            return result
        return record

    for name in ("xavier_normal_", "kaiming_normal_", "constant_"):
        monkeypatch.setattr(nn.init, name, trace(name, getattr(nn.init, name)))
    version = graph[0].weight._version
    initialize_vision(graph)
    assert graph[0].weight._version == version + 1
    for name, param in graph[1].named_parameters():
        [write] = writes[id(param)]
        assert torch.equal(write[1], param)
        if name in ("self_attn.in_proj_weight", "self_attn.out_proj.weight"):
            assert write[0] == "xavier_normal_"
        elif name in ("linear1.weight", "linear2.weight"):
            assert write[0] == "kaiming_normal_"
        else:
            expected = 1 if name.startswith("norm") and name.endswith("weight") else 0
            assert write[0] == "constant_"
            assert torch.equal(param, torch.full_like(param, expected))

    ids = torch.tensor([[2, 1, 0], [3, 4, 5]])
    mask = ids.eq(0)
    y = graph[1](graph[0](ids), src_key_padding_mask=mask)
    assert y.shape == (2, 3, 8) and y.isfinite().all()
    y[~mask].square().mean().backward()
    assert not graph[0].weight.grad[0].any()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in graph.parameters())


@pytest.mark.parametrize("layout", ["missing", "mixed", "wrong_shape", "partial_bias", "split_equal_dims"])
def test_malformed_attention_rejected_before_any_write(layout):
    root = nn.ModuleDict({
        "earlier": nn.Linear(8, 8),
        "attention": (
            nn.MultiheadAttention(8, 2) if layout == "split_equal_dims"
            else nn.MultiheadAttention(8, 2, kdim=6, vdim=4, add_bias_kv=True)
        ),
    })
    attention = root["attention"]
    if layout == "missing":
        attention.k_proj_weight = None
    elif layout == "mixed":
        attention.in_proj_weight = nn.Parameter(torch.empty(24, 8))
    elif layout == "wrong_shape":
        attention.k_proj_weight = nn.Parameter(torch.zeros(8, 5))
    elif layout == "partial_bias":
        attention.bias_v = None
    else:
        attention.in_proj_weight = None
        for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight"):
            setattr(attention, name, nn.Parameter(torch.zeros(8, 8)))
    before = {name: tensor.clone() for name, tensor in root.state_dict().items()}
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"attention.*(projection|bias)"):
        initialize_vision(root)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(torch.equal(tensor, before[name]) for name, tensor in root.state_dict().items())


def test_optional_weights_repeat_across_both_gate_profiles():
    def seed(profile):
        torch.manual_seed(42)
        graph = nn.ModuleList([
            nn.Embedding(10, 8, padding_idx=0),
            nn.MultiheadAttention(8, 2, kdim=6, vdim=4, add_bias_kv=True, batch_first=True),
            nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, batch_first=True),
        ])
        initialize_vision(graph, profile)
        return graph.state_dict(), torch.random.get_rng_state()

    a, a_rng = seed(PROFILES[0])
    for profile in PROFILES:
        b, b_rng = seed(profile)
        assert list(a) == list(b)
        assert all(torch.equal(a[name], b[name]) for name in a)
        assert torch.equal(a_rng, b_rng)
