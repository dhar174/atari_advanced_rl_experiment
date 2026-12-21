"""Sequence readout at the native feature and versioned replay interfaces."""

from dataclasses import replace

import pytest
import torch

from advanced_smoke import small
from atari_rl.learners.readout import readout_replay, unroll_recurrent
from atari_rl.learners.targets import ChronologyBatch, build_recurrent_alignment
from atari_rl.models import StatefulAtariExtractor
from atari_rl.models.state import state_parts
from atari_rl.recurrent_replay import ReplayWindow, build_replay_row
from atari_rl.recurrent_replay_store import RecurrentReplaySpec, RecurrentReplayStore, RecurrentUniformSampler
from test_recurrent_alignment import Accumulator
from test_recurrent_replay_row import TERMINAL, TIMEOUT, steps


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
@pytest.mark.parametrize("size", [1, 3])
def test_native_features_match_independent_segments_in_one_pass(cell, size):
    config = small(cell)
    vision = replace(config.vision, features_dim=7)
    valid = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.bool)[:size]
    reset = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 1, 1, 0]], dtype=torch.bool)[:size]
    burn = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)[:size]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(36)
        model = StatefulAtariExtractor(vision, config.memory, encoding=config.encoding).eval()
        frames = torch.rand(size, 5, *config.chw)
    frames[~valid] = float("nan")
    frames.requires_grad_()

    expected_features = torch.zeros(size, 5, vision.features_dim)
    expected_finals, expected_states = [], []
    with torch.no_grad():
        for lane in range(size):
            times, = valid[lane].nonzero(as_tuple=True)
            starts, = reset[lane, times].nonzero(as_tuple=True)
            stops = [*starts.tolist()[1:], times.numel()]
            for first, end in zip(starts.tolist(), stops, strict=True):
                segment = times[first:end]
                local = frames[lane:lane + 1, segment]
                expected_features[lane, segment], _ = model(local)
            expected_final, expected_state = model.final_features(local)
            expected_finals.append(expected_final)
            expected_states.append(state_parts(expected_state))

    vision_visits, memory_visits = [], []
    hooks = (
        model.vision_backbone.register_forward_pre_hook(lambda _, args: vision_visits.append(args[0].shape[:2])),
        model.memory_core.register_forward_pre_hook(lambda _, args: memory_visits.append(args[0].shape[:2])),
    )
    try:
        result = unroll_recurrent(model, frames, observation_valid=valid, reset=reset, burn_in=burn)
    finally:
        for hook in hooks:
            hook.remove()

    assert result.outputs.shape == (size, 5, 7)
    assert result.final_outputs.shape == (size, 7)
    torch.testing.assert_close(result.outputs, expected_features, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(result.final_outputs, torch.cat(expected_finals), rtol=1e-5, atol=1e-5)
    for actual, expected in zip(state_parts(result.final_state), zip(*expected_states, strict=True), strict=True):
        assert actual.shape == (config.memory.layers, size, config.memory.hidden_size)
        torch.testing.assert_close(actual, torch.cat(expected, dim=1), rtol=1e-5, atol=1e-5)
    expected_visits = [(int(group[:, t].sum()), 1) for t in range(5)
                       for group in (valid & burn, valid & ~burn) if group[:, t].any()]
    assert vision_visits == memory_visits == expected_visits

    # The burn-in feature occurs in the causal history but has no backward path.
    with torch.no_grad():
        changed = frames.detach().clone()
        changed[0, 0] = 1 - changed[0, 0]
        perturbed = unroll_recurrent(model, changed, observation_valid=valid, reset=reset, burn_in=burn)
        assert not torch.allclose(result.outputs[0, 1], perturbed.outputs[0, 1])
    result.final_outputs.sum().backward()
    assert torch.isfinite(frames.grad).all()
    assert not frames.grad[~valid | burn].count_nonzero()
    assert frames.grad[0, 1].count_nonzero()
    if size == 3:
        assert not frames.grad[2, :2].count_nonzero()
        assert frames.grad[2, 3].count_nonzero()


def test_sampled_projection_keeps_lookahead_flags_and_independent_model_seeds():
    window = ReplayWindow(2, 2, 2)
    store = RecurrentReplayStore(RecurrentReplaySpec(
        capacity=3, window=window, observation_shape=(1,), observation_dtype="uint8",
        actions=4, cell="GRU", layers=2, hidden=5,
    ))
    store.append_many([
        build_replay_row(steps(5, start=55, reset=False), window=window, context=2, sequence_id=0),
        build_replay_row(steps(1, end=TERMINAL), window=window, context=0, sequence_id=1),
        build_replay_row(steps(1, end=TIMEOUT, have_final=False), window=window, context=0, sequence_id=2),
    ])
    replay = RecurrentUniformSampler(63).sample(store, 3)
    batch = ChronologyBatch.from_replay(replay)
    rows = {meta.sequence_id: lane for lane, meta in enumerate(replay.sequences)}
    ordered = [rows[n] for n in range(3)]
    assert batch.learning_indices[ordered].tolist() == [[2, 3], [2, -1], [2, -1]]
    assert batch.bootstrap_eligible[ordered].nonzero().tolist() == [[0, 3], [0, 4], [0, 5], [1, 3]]
    assert batch.terminated[ordered].nonzero().tolist() == [[1, 2]]
    assert batch.truncated[ordered].nonzero().tolist() == [[2, 2]]
    for key in ("observations", "observation_valid", "reset", "burn_in"):
        torch.testing.assert_close(getattr(batch, key), getattr(replay, key))

    online, target = Accumulator("GRU", 2, 99), Accumulator("GRU", 3, -99)
    with pytest.raises(ValueError, match="explicit seed"):
        readout_replay(online, replay)
    with pytest.raises(ValueError, match="both online_seed and target_seed"):
        build_recurrent_alignment(online, target, batch, horizon=1)
    online_seed = torch.full((3, 3, 1), 10.0)
    with pytest.raises(ValueError, match="independent storage"):
        build_recurrent_alignment(online, target, batch, horizon=1, online_seed=online_seed, target_seed=online_seed)

    result = readout_replay(online, replay, seed=online_seed)
    aligned = build_recurrent_alignment(online, target, batch, horizon=1, online_seed=online_seed,
                                        target_seed=torch.full_like(online_seed, 20.0))
    torch.testing.assert_close(aligned.online_outputs, result.outputs)
    assert aligned.bootstrap_indices[ordered].tolist() == [[3, 4], [3, -1], [-1, -1]]
    assert result.outputs[rows[0], 0, 0, 0, 0] == 90
    assert aligned.target_outputs[rows[0], 0, 0, 0, 0] == 140
    # The two lookahead-only observations are distinct and stay accessible.
    assert result.outputs[rows[0], 4, 0, 0, 0] != result.outputs[rows[0], 5, 0, 0, 0]


def test_trace_snapshots_are_detached_and_cannot_modify_the_live_carry():
    model = Accumulator("GRU", 2, 3)
    observations = torch.tensor([[[1.0], [2.0], [3.0]]], requires_grad=True)
    valid = torch.ones(1, 3, dtype=torch.bool)
    reset = torch.tensor([[True, False, False]])
    trace_log = []

    def trace(time, lanes, pre, post):
        assert not pre.requires_grad and not post.requires_grad
        trace_log.append((time, lanes.tolist(), pre, post))
        if time == 0:
            post.zero_()

    result = unroll_recurrent(model, observations, observation_valid=valid, reset=reset,
                              burn_in=torch.zeros_like(valid), trace=trace)
    assert [(t, lanes) for t, lanes, _, _ in trace_log] == [(0, [0]), (1, [0]), (2, [0])]
    assert [pre[0, 0, 0].item() for _, _, pre, _ in trace_log] == [3, 5, 9]
    assert [post[0, 0, 0].item() for _, _, _, post in trace_log] == [0, 9, 15]
    assert result.final_state[0, 0, 0] == 15
    result.final_outputs.sum().backward()
    assert observations.grad.count_nonzero() == 3
