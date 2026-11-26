"""Scaffold oracles, not tests of the dormant notebook learner."""
import numpy as np
import pytest
import torch

from gate1_oracles import accumulate, assert_updates, n_step, quantile_huber, take_action


@pytest.mark.parametrize("reset_at", [1, 2, 3, 4])
def test_causal_rollout_and_negative_future_leak(reset_at):
    obs = np.arange(15).reshape(3, 5)
    resets = np.zeros_like(obs, dtype=bool)
    resets[:, 0] = resets[:, reset_at] = True
    history, pre = accumulate(obs, resets)
    state = np.zeros(3, dtype=int)
    for j in range(obs.shape[1]):
        state = np.where(resets[:, j], 0, state)
        np.testing.assert_array_equal(pre[:, j], state)
        _, state = take_action(obs[:, j], state, warming_up=j < 2)
        np.testing.assert_array_equal(history[:, j], state)
    assert np.all(pre[:, reset_at] == 0)
    later = obs.copy()
    later[:, 4] += 100
    changed, _ = accumulate(later, resets)
    np.testing.assert_array_equal(history[:, :4], changed[:, :4])
    with pytest.raises(AssertionError):
        # A deliberately leaking predictor uses the last state for every decision.
        baseline_bad = np.repeat(history[:, -1:], 4, axis=1)
        perturbed_bad = np.repeat(changed[:, -1:], 4, axis=1)
        np.testing.assert_array_equal(baseline_bad, perturbed_bad)


@pytest.mark.parametrize("terminal_at,expected", [(None, 3.75), (1, 2.0)])
def test_return_oracle(terminal_at, expected):
    assert n_step([1, 2, 3], 0.5, 8, terminal_at) == expected


def test_quantile_huber_nested_sum_and_unequal_axes():
    b, u, k, a, n = (3, 5, 2, 4, 7)
    values = np.zeros((b, u, k, a, n))
    assert values[:, 0, :, 1, :].shape == (b, k, n)
    assert quantile_huber([0.0, 1.0], [2.0], [0.25, 0.75]) == pytest.approx(.375)


def test_gradient_ownership_helper_detects_missing_update():
    online = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.Linear(2, 1))
    target = torch.nn.Linear(1, 1)
    for p in online.parameters():
        p.data.fill_(0.5)
    params = list(online.parameters())
    frozen = list(target.parameters())
    before = [p.detach().clone() for p in params + frozen]
    with pytest.raises(AssertionError):
        assert_updates(params, frozen, before)
    optimizer = torch.optim.SGD(online.parameters(), lr=.1)
    optimizer.zero_grad()
    online(torch.ones((3, 1))).sum().backward()
    optimizer.step()
    assert_updates(params, frozen, before)
