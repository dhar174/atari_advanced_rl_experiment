"""Small independent references for later production recurrent contract tests."""
import numpy as np
import torch


def take_action(observation, state, *, warming_up):
    after = state + observation
    action = np.zeros_like(state) if warming_up else np.sign(after)
    return action, after


def accumulate(observations, reset):
    state = np.zeros(observations.shape[0], dtype=observations.dtype)
    before, after = [], []
    for obs, boundary in zip(observations.T, reset.T):
        state = np.where(boundary, 0, state)
        before.append(state.copy())
        state = state + obs
        after.append(state.copy())
    return np.stack(after, axis=1), np.stack(before, axis=1)


def n_step(rewards, gamma, bootstrap, terminal_at=None):
    result, discount = 0.0, 1.0
    for position, reward in enumerate(rewards):
        result += discount * reward
        if position == terminal_at:
            return result
        discount *= gamma
    return result + discount * bootstrap


def quantile_huber(predicted, targets, taus, kappa=1.0):
    terms = []
    for pred, tau in zip(predicted, taus, strict=True):
        for target in targets:
            delta = target - pred
            abs_delta = abs(delta)
            huber = .5 * delta**2 if abs_delta <= kappa else kappa * (abs_delta - .5 * kappa)
            terms.append(abs(tau - (delta < 0)) * huber / kappa)
    return sum(terms) / len(terms)


def assert_updates(online, excluded, before):
    for i, p in enumerate(online):
        assert p.isfinite().all() and not torch.equal(p, before[i]), f"online {i} did not change finitely"
    for i, p in enumerate(excluded):
        assert torch.equal(p, before[len(online) + i]), f"excluded {i} changed"
