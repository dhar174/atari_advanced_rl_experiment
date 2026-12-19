"""Independent chronology oracles on bounded, explicitly described histories."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from atari_rl.learners.targets import ChronologyBatch, build_recurrent_alignment


class Accumulator(nn.Module):
    def __init__(self, cell, scale, start):
        super().__init__()
        self.cell = cell
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.start = nn.Parameter(torch.tensor(float(start)))
        self.register_buffer("offsets", torch.arange(56).reshape(2, 4, 7))
        self.visits = []

    def initial_state(self, batch_size):
        hidden = self.start.expand(3, batch_size, 1)
        return (hidden, hidden * 2) if self.cell == "LSTM" else hidden

    def forward(self, observations, state):
        assert observations.shape[1:] == (1, 1)
        assert torch.isfinite(observations).all()
        self.visits.extend((x, torch.is_grad_enabled()) for x in observations.flatten().tolist())
        increment = observations[:, 0].unsqueeze(0)
        hidden = (state[0] if self.cell == "LSTM" else state) + self.scale * increment
        value = hidden[-1, :, 0]
        if self.cell == "LSTM":
            cell = state[1] + (1 + self.scale) * increment
            value = value + cell[-1, :, 0]
            state = (hidden, cell)
        else:
            state = hidden
        return value[:, None, None, None, None] + self.offsets, state


def fixture():
    observations = torch.arange(1, 28, dtype=torch.float32).reshape(3, 9, 1)
    valid = torch.ones(3, 9, dtype=torch.bool)
    valid[1, 7:] = False
    valid[2, [4, 8]] = False
    observations[~valid] = float("nan")
    reset = torch.zeros_like(valid)
    reset[:, 0] = True
    reset[0, 6] = reset[1, 1] = reset[1, 4] = reset[2, 5] = reset[2, 7] = True
    burn = torch.zeros_like(valid)
    burn[0, :2] = burn[1, :3] = burn[2, :1] = True
    eligible = valid & ~burn
    eligible[0, 5] = False
    learning = torch.tensor([[2, 3, 4, 5, 6], [3, 4, 5, 6, -1], [1, 2, 3, 5, 6]])
    terminated = torch.zeros(3, 8, dtype=torch.bool)
    truncated = torch.zeros_like(terminated)
    terminated[0, 5] = truncated[1, 3] = True
    return ChronologyBatch(
        observations=observations.requires_grad_(), observation_valid=valid, reset=reset,
        burn_in=burn, learning_indices=learning, bootstrap_eligible=eligible,
        terminated=terminated, truncated=truncated,
    )


def prefix_reference(batch, cell, scale, start):
    """Compute each lane/time result directly from its source observation prefix."""
    values = torch.zeros(batch.observation_valid.shape)
    for lane, t in batch.observation_valid.nonzero().tolist():
        first = max(i for i in range(t + 1) if batch.reset[lane, i])
        history = sum(float(batch.observations[lane, i, 0].detach())
                      for i in range(first, t + 1) if batch.observation_valid[lane, i])
        values[lane, t] = start + scale * history
        if cell == "LSTM":
            values[lane, t] += 2 * start + (1 + scale) * history
    return values


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_aligns_each_model_prefix_horizon_and_masks_without_padding_visits(cell):
    batch = fixture()
    online, target = Accumulator(cell, 2, 3), Accumulator(cell, -1, 8)
    horizon = torch.full((3, 5), 2)
    horizon[2, 0] = 1
    result = build_recurrent_alignment(online, target, batch, horizon=horizon)
    expected_indices = torch.tensor([[4, -1, -1, -1, 8], [-1, 6, -1, -1, -1], [2, -1, -1, -1, -1]])
    torch.testing.assert_close(result.learning_indices, batch.learning_indices)
    torch.testing.assert_close(result.bootstrap_indices, expected_indices)
    torch.testing.assert_close(result.bootstrap_valid, expected_indices >= 0)
    torch.testing.assert_close(result.terminated, batch.terminated)
    torch.testing.assert_close(result.truncated, batch.truncated)
    assert result.online_learning.shape == (3, 5, 2, 4, 7)
    assert result.online_outputs.shape == result.target_outputs.shape == (3, 9, 2, 4, 7)

    valid = batch.observation_valid
    for stream, scale, start in ((result.online_outputs, 2, 3), (result.target_outputs, -1, 8)):
        expected = prefix_reference(batch, cell, scale, start)
        torch.testing.assert_close(stream[valid], expected[valid][:, None, None, None] + online.offsets)
        assert not torch.count_nonzero(stream[~valid])

    for lane, u in (expected_indices >= 0).nonzero().tolist():
        time = int(expected_indices[lane, u])
        torch.testing.assert_close(result.online_bootstrap[lane, u], result.online_outputs[lane, time])
        torch.testing.assert_close(result.target_bootstrap[lane, u], result.target_outputs[lane, time])
    for lane, u in (batch.learning_indices >= 0).nonzero().tolist():
        time = int(batch.learning_indices[lane, u])
        torch.testing.assert_close(result.online_learning[lane, u], result.online_outputs[lane, time])
    assert not torch.count_nonzero(result.online_learning[batch.learning_indices < 0])
    assert not torch.count_nonzero(result.online_bootstrap[~result.bootstrap_valid])
    assert not torch.count_nonzero(result.target_bootstrap[~result.bootstrap_valid])

    source = batch.observations.detach()[valid].flatten().tolist()
    assert sorted(value for value, _ in online.visits) == sorted(source)
    assert sorted(value for value, _ in target.visits) == sorted(source)
    burned = set(batch.observations.detach()[batch.burn_in].flatten().tolist())
    assert all(enabled == (value not in burned) for value, enabled in online.visits)
    assert not any(enabled for _, enabled in target.visits)
    assert not result.target_outputs.requires_grad
    assert not result.online_bootstrap.requires_grad and not result.target_bootstrap.requires_grad
    result.online_learning.sum().backward()
    missing = ~valid | batch.burn_in
    assert not torch.count_nonzero(batch.observations.grad[missing])
    assert torch.isfinite(batch.observations.grad).all()
    assert online.scale.grad is not None and torch.isfinite(online.scale.grad)
    assert online.start.grad is not None and torch.count_nonzero(online.start.grad)
    assert target.scale.grad is None and target.start.grad is None


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_future_perturbation_and_shifted_window_negative_control(cell):
    batch = fixture()
    online, target = Accumulator(cell, 2, 3), Accumulator(cell, 4, -3)

    def evaluate(obs):
        result = build_recurrent_alignment(online, target, replace(batch, observations=obs), horizon=2)
        # Lane 0, t=2 bootstraps at observation 4.
        return torch.stack((result.online_bootstrap[0, 0], result.target_bootstrap[0, 0]))

    original = batch.observations.detach()
    later = original.clone()
    later[0, 5] += 500
    later[1, 8] = 12345  # Poisoned padding stays invisible.
    earlier = original.clone()
    earlier[0, 1] += 10  # A real burn-in observation belongs to the causal prefix.
    baseline = evaluate(original)
    torch.testing.assert_close(evaluate(later), baseline, rtol=0, atol=0)
    assert (evaluate(earlier) != baseline).all()

    def leaking_prediction(obs, model):
        # Recreate B06 in lane 0: seed the shifted window at t=4 with
        # the state from the end of the later learning window t=5.
        state = model.initial_state(1)
        for i in range(6):
            _, state = model(obs[0:1, i:i + 1], state)
        prediction, _ = model(obs[0:1, 4:5], state)
        return prediction

    for model in (online, target):
        with pytest.raises(AssertionError):
            torch.testing.assert_close(leaking_prediction(later, model),
                                       leaking_prediction(original, model), rtol=0, atol=0)


def test_mid_segment_requires_two_independent_seeds_and_detaches_them():
    observations = torch.tensor([[[2.0], [3.0], [5.0]]], requires_grad=True)
    valid = torch.ones(1, 3, dtype=torch.bool)
    batch = ChronologyBatch(
        observations=observations, observation_valid=valid, reset=torch.zeros_like(valid),
        burn_in=torch.zeros_like(valid), learning_indices=torch.tensor([[0, 1]]),
        bootstrap_eligible=valid,
    )
    online, target = Accumulator("GRU", 2, 99), Accumulator("GRU", 3, -99)
    seeds = torch.zeros(3, 1, 2, requires_grad=True)
    with pytest.raises(ValueError):
        build_recurrent_alignment(online, target, batch, horizon=1)
    with pytest.raises(ValueError):
        build_recurrent_alignment(online, target, batch, horizon=1,
                                  online_seed=seeds[:, :, :1], target_seed=seeds[:, :, 1:])
    online_seed = torch.full((3, 1, 1), 10.0, requires_grad=True)
    target_seed = torch.full((3, 1, 1), 20.0, requires_grad=True)
    result = build_recurrent_alignment(online, target, batch, horizon=1,
                                       online_seed=online_seed, target_seed=target_seed)
    assert result.online_learning.shape == (1, 2, 2, 4, 7)
    assert result.online_learning[0, 0, 0, 0, 0] == 14
    assert result.target_bootstrap[0, 0, 0, 0, 0] == 35
    result.online_learning.sum().backward()
    assert online_seed.grad is None and target_seed.grad is None


def test_misaligned_learning_index_fails_before_either_stream_runs():
    batch = fixture()
    online, target = Accumulator("GRU", 2, 3), Accumulator("GRU", 3, 4)
    learning = batch.learning_indices.clone()
    learning[2, 2] = 4  # This row has padding at observation index 4.
    with pytest.raises(ValueError, match="learning"):
        build_recurrent_alignment(online, target, replace(batch, learning_indices=learning), horizon=2)
    assert online.visits == target.visits == []


def test_burn_in_cannot_reenter_after_the_learning_window_starts():
    batch = fixture()
    online, target = Accumulator("GRU", 2, 3), Accumulator("GRU", 3, 4)
    burn_in = batch.burn_in.clone()
    burn_in[0, 7] = True
    with pytest.raises(ValueError, match="burn.in|prefix"):
        build_recurrent_alignment(online, target, replace(batch, burn_in=burn_in), horizon=2)
    assert online.visits == target.visits == []


def test_burn_in_detaches_state_even_if_model_returns_an_existing_parameter():
    class ReturningParameter(Accumulator):
        def __init__(self):
            super().__init__("GRU", 2, 3)
            self.prefix_state = nn.Parameter(torch.full((3, 1, 1), 10.0))

        def forward(self, observations, state):
            if observations.item() == 1:
                return torch.zeros(1, 1, 2, 4, 7), self.prefix_state
            return super().forward(observations, state)

    observations = torch.tensor([[[1.0], [2.0], [3.0]]])
    batch = ChronologyBatch(
        observations=observations, observation_valid=torch.ones(1, 3, dtype=torch.bool),
        reset=torch.tensor([[True, False, False]]), burn_in=torch.tensor([[True, False, False]]),
        learning_indices=torch.tensor([[1]]), bootstrap_eligible=torch.ones(1, 3, dtype=torch.bool),
    )
    online, target = ReturningParameter(), Accumulator("GRU", 3, 4)
    result = build_recurrent_alignment(online, target, batch, horizon=1)
    assert result.online_learning[0, 0, 0, 0, 0] == 14
    result.online_learning.sum().backward()
    assert online.scale.grad is not None
    assert online.prefix_state.grad is None


def test_final_observation_is_a_candidate_but_autoreset_cannot_replace_it():
    valid = torch.ones(1, 4, dtype=torch.bool)
    batch = ChronologyBatch(
        observations=torch.tensor([[[2.0], [3.0], [5.0], [1000.0]]]),
        observation_valid=valid, reset=torch.tensor([[True, False, False, True]]),
        burn_in=torch.zeros_like(valid), learning_indices=torch.tensor([[1, 3]]),
        bootstrap_eligible=valid, terminated=torch.zeros(1, 3, dtype=torch.bool),
        truncated=torch.tensor([[False, True, False]]),
    )
    online, target = Accumulator("GRU", 2, 3), Accumulator("GRU", 3, 8)
    final = build_recurrent_alignment(online, target, batch, horizon=1)
    assert final.bootstrap_indices.tolist() == [[2, -1]]
    assert final.target_bootstrap[0, 0, 0, 0, 0] == 38
    assert final.target_outputs[0, 3, 0, 0, 0] == 3008
    assert final.truncated.tolist() == [[False, True, False]]

    beyond = build_recurrent_alignment(online, target, batch, horizon=2)
    assert beyond.bootstrap_indices.tolist() == [[-1, -1]]
    assert not torch.count_nonzero(beyond.target_bootstrap)


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_native_model_runs_the_same_chronology_with_finite_online_gradients(cell):
    from advanced_smoke import small

    from atari_rl.models import build_advanced_model

    torch.manual_seed(42)
    config = small(cell)
    online, target = build_advanced_model(config).eval(), build_advanced_model(config).eval()
    for model in (online, target):
        for parameter in model.parameters():
            parameter.grad = None
    frames = torch.rand(1, 4, *config.chw, requires_grad=True)
    valid = torch.ones(1, 4, dtype=torch.bool)
    batch = ChronologyBatch(
        observations=frames, observation_valid=valid, reset=torch.tensor([[True, False, False, False]]),
        burn_in=torch.tensor([[True, False, False, False]]), learning_indices=torch.tensor([[1, 2]]),
        bootstrap_eligible=valid,
    )
    target_before = {key: value.clone() for key, value in target.state_dict().items()}
    result = build_recurrent_alignment(online, target, batch, horizon=1)
    with torch.no_grad():
        expected_online, _ = online(frames)
        expected_target, _ = target(frames)
    torch.testing.assert_close(result.online_learning, expected_online[:, 1:3])
    torch.testing.assert_close(result.target_bootstrap, expected_target[:, 2:4])
    result.online_learning.mean().backward()
    for component in (online.vision_encoder, online.memory_core, online.value_head):
        grads = [p.grad for p in component.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(torch.count_nonzero(grad) for grad in grads)
    assert not torch.count_nonzero(frames.grad[:, 0])
    assert all(p.grad is None for p in target.parameters())
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, target_before[key], rtol=0, atol=0)
