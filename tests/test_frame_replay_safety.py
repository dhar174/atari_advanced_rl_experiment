"""Safety checks using independent actor histories and the public replay API."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import FrameReplaySpec, FrameReplayStore, FrameUniformSampler, StaleReferenceError
from test_frame_replay_materializer import _boundary, _make_step, _raw_frame


def replay(capacity=8, **kwargs):
    return FrameReplayStore(FrameReplaySpec(
        capacity_frames=capacity, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(0, 1, 1), stack_size=2, stack_boundary="episode", **kwargs,
    ))


def step(actor, t=0, pixel=1, segment=0, *, end=None, version=None):
    return _make_step(
        actor_id=actor, episode_id=0, segment_id=segment, step_id=t,
        obs=_raw_frame(pixel), next_obs=_raw_frame(pixel + 1),
        observation_reset=t == 0 or segment == 1 or t == 2**63 - 1,
        terminal_obs=_raw_frame(99) if end else None, boundary=end,
        behavior={"policy_version": version},
    )


def assert_same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        np.testing.assert_equal(a, b)


def test_old_start_cannot_follow_equal_counters_into_another_history():
    a, b = replay(), replay()
    a.append_tick([step(0)])
    b.append_tick([step(0, pixel=80)])
    old = a[0]
    original = a.state_dict()
    a.load_state_dict(b.state_dict())
    with pytest.raises(StaleReferenceError):
        a.index.validate_start(old)
    with pytest.raises(StaleReferenceError):
        a.materializer.materialize([old])
    a.load_state_dict(original)
    assert a.materializer.materialize([old]).observations[0, 0, -1, 0, 0] == 1


@pytest.mark.parametrize("pad", ["zero", "repeat_first"])
def test_evicted_life_loss_history_is_not_episode_padding(pad):
    r = replay(3, stack_pad_mode=pad)
    r.append_tick([step(0, end=_boundary(life_lost=True))])
    r.append_tick([step(1, pixel=50)])
    r.append_tick([step(0, 1, 10, 1)])
    assert len(r) == 0
    r.load_state_dict(r.state_dict())
    r.append_tick([replace(step(0, 2, 11, 1), observation_reset=False)])
    batch = FrameUniformSampler(3).sample(r, len(r))
    assert batch.observations[:, 0, :, 0, 0].tolist() == [[10, 11]]


@pytest.mark.parametrize("cause", ["successor_overflow", "predecessor_eviction"])
def test_rejected_vector_tick_is_atomic(cause):
    r = replay(3)
    if cause == "successor_overflow":
        records = [step(1), step(0, 2**63 - 1)]
    else:
        r.append_tick([step(0, end=_boundary(life_lost=True))])
        records = [step(1), step(0, 1, 10, 1)]
    before = r.state_dict()
    with pytest.raises((ValueError, StaleReferenceError)):
        r.append_tick(records)
    assert_same(before, r.state_dict())


@pytest.mark.parametrize("previous,current", [(None, 201), (200, None), (200, 201)])
def test_producer_version_keeps_unknown(previous, current):
    r = replay(cell="LSTM", hidden=3)
    r.append_tick([step(0, version=previous)])
    r.append_tick([step(0, 1, 2, version=current)])
    r.load_state_dict(r.state_dict())
    batch = r.materializer.materialize([r[1]])
    assert batch.sequences[0].behavior[0].policy_version == current
    assert batch.pre_state_policy_versions.item() == (-1 if previous is None else previous)


@pytest.mark.parametrize("field", ["lane", "publication"])
def test_failed_restore_preserves_previous_replay_and_handles(field):
    a, b = replay(), replay()
    a.append_tick([step(0)])
    b.append_tick([step(0, pixel=90)])
    before, old = a.state_dict(), a[0]
    bad = b.state_dict()
    if field == "lane":
        bad["lanes"][0]["last_decision_ref"] = before["lanes"][0]["last_decision_ref"]
    else:
        bad["index"]["published_seq_id"][0] += 1
    with pytest.raises(ValueError):
        a.load_state_dict(bad)
    assert_same(before, a.state_dict())
    assert a.index.validate_start(old).to_ref() == old
