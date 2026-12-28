"""Checkpoint forks and publication exhaustion at the public replay boundary."""

from dataclasses import replace

import pytest

from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import FrameReplaySpec, FrameReplayStore, StaleReferenceError
from test_frame_replay_materializer import _boundary
from test_frame_replay_safety import assert_same, replay, step


@pytest.mark.parametrize("width", [1, 2], ids=["frontier", "extended-short"])
@pytest.mark.parametrize("terminal", [False, True])
def test_forked_continuation_rejects_equal_counter_start(width, terminal):
    r = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), stack_size=1,
        window=ReplayWindow(0, width, 1), actions=2,
    ))
    r.append_tick([step(0)])
    r.drain()
    checkpoint = r.state_dict()
    original = r[0]
    follow = step(0, 1, 2, end=_boundary(terminated=True) if terminal else None)
    # A terminal without a successor isolates the transition write itself.
    follow = replace(follow, terminal_observation=None)
    slot = 1 if width == 1 else 0
    r.append_tick([replace(follow, action=0, reward=1.0)])
    old = r.index.get_plan_for_slot(slot).to_ref()
    assert r.materializer.materialize([old]).rewards[0, width - 1] == 1
    r.load_state_dict(checkpoint)
    r.index.validate_start(original)
    r.append_tick([replace(follow, action=1, reward=8.0)])
    current = r.index.get_plan_for_slot(slot).to_ref()
    assert current.start_ref == old.start_ref
    assert current.sequence_id == old.sequence_id
    assert current.transition_count == old.transition_count == width
    r.load_state_dict(r.state_dict())
    assert r.materializer.materialize([current]).rewards[0, width - 1] == 8
    if width == 1:
        r.index.validate_start(original)
    with pytest.raises(StaleReferenceError):
        r.index.validate_start(old)
    with pytest.raises(StaleReferenceError):
        r.materializer.materialize([old])


def test_migrated_store_preserves_frames_and_rejects_duplicate_transition_writes():
    r = replay()
    r.append_tick([step(0), step(1, pixel=10)])
    frame = r[0].start_ref
    legacy = r.state_dict()
    legacy["store"]["version"] = 2
    del legacy["store"]["state"]["transition_write_id"]
    r.load_state_dict(legacy)
    start = r[0]
    assert start.start_ref == frame
    before = r.state_dict()
    assert before["store"]["version"] == 3
    r.load_state_dict(before)
    r.index.validate_start(start)
    bad = r.state_dict()
    writes = bad["store"]["state"]["transition_write_id"]
    writes[2] = writes[0]
    with pytest.raises(ValueError, match="transition write identities"):
        r.load_state_dict(bad)
    assert_same(before, r.state_dict())
    r.index.validate_start(start)
