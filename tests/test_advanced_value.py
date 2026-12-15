"""Independent C7 arithmetic references on unequal axes."""
from dataclasses import replace

import pytest
import torch

from advanced_smoke import small
from atari_rl.models.value import NoisyLinear, QuantileEnsemble


@pytest.mark.parametrize("dueling", [True, False])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("hidden_dims", [(9, 8), ()])
def test_quantile_arithmetic_and_head_selection(dueling, heads, hidden_dims):
    config = replace(small(dueling=dueling).value, ensemble_size=heads, hidden_dims=hidden_dims)
    module = QuantileEnsemble(11, config).eval()
    x = torch.randn(3, 5, 11)
    actual = module(x)
    assert actual.shape == (3, 5, heads, 4, 7)
    z = x
    for layer in module.trunk:
        z = (z @ layer.weight_mu.T + layer.bias_mu).relu()
    for i, head in enumerate(module.heads):
        layer = head["advantage" if dueling else "direct"]
        expected = (z @ layer.weight_mu.T + layer.bias_mu).reshape(3, 5, 4, 7)
        if dueling:
            v = z @ head["value"].weight_mu.T + head["value"].bias_mu
            wrong = v[:, :, None] + expected - expected.mean(-1, keepdim=True)
            center = sum(expected.unbind(2)) / 4
            expected = v[:, :, None] + expected - center[:, :, None]
            assert not torch.allclose(expected, wrong)
        torch.testing.assert_close(actual[:, :, i], expected)
        for noisy in (False, True):
            torch.testing.assert_close(module(x, head_idx=i, noisy=noisy), module(x, noisy=noisy)[:, :, i],
                                       rtol=0, atol=0)
    for index in (True, -1, heads, 0.5):
        with pytest.raises(ValueError, match="head_idx"):
            module(x, head_idx=index)
    with pytest.raises(ValueError, match="noisy"):
        module(x, noisy=1)


def test_factorized_noise_is_persistent_and_mean_inference_is_independent():
    module = QuantileEnsemble(11, small().value).eval()
    x = torch.randn(1, 1, 11)
    mean = module(x)
    sampled = module(x, noisy=True)
    saved = {k: v.clone() for k, v in module.state_dict().items()}
    for layer in module.modules():
        if isinstance(layer, NoisyLinear):
            assert set(dict(layer.named_buffers())) == {"weight_eps", "bias_eps"}
            row = layer.bias_eps.abs().argmax()
            inputs = layer.weight_eps[row] / layer.bias_eps[row]
            torch.testing.assert_close(layer.weight_eps, torch.outer(layer.bias_eps, inputs))
            assert torch.all(layer.weight_sigma == .5 / layer.weight_mu.size(1) ** .5)
    assert torch.equal(sampled, module.train()(x))
    module.reset_noise()
    assert not torch.equal(sampled, module(x))
    assert torch.equal(mean, module(x, noisy=False))
    assert torch.equal(mean, module.eval()(x))
    module.load_state_dict(saved)
    assert torch.equal(sampled, module(x, noisy=True))


@torch.no_grad()
def test_dueling_centers_before_adding_large_finite_value():
    config = replace(small().value, hidden_dims=())
    module = QuantileEnsemble(11, config).half().eval()
    for head in module.heads:
        for stream in head.values():
            stream.weight_mu.zero_()
            stream.bias_mu.fill_(40_000)
    q = module(torch.zeros(1, 1, 11, dtype=torch.float16))
    torch.testing.assert_close(q, torch.full_like(q, 40_000), rtol=0, atol=0)
