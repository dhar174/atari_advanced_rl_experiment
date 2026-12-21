"""Exercise the recurrent window assembler with deterministic actor records."""

from dataclasses import replace

import numpy as np
import pytest

from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay_windows import ReplayWindowAssembler
from test_recurrent_replay_row import LIFE_CUT, positions, steps


def learning_ids(row):
    origin = positions(row.transition_valid)[0]
    return [row.start_step_id + index - origin for index in positions(row.learning_mask)]


def test_boundary_flushes_lane_without_interrupting_its_neighbor():
    window = ReplayWindow(burn_in=2, learning=2, horizon=3)
    assembler = ReplayWindowAssembler(window, [17, 18], first_sequence_id=9)
    first_segment = steps(3, end=LIFE_CUT)
    second_segment = [replace(step, segment_id=32) for step in steps(3, start=13)]
    second_segment[0] = replace(second_segment[0], observation=np.array([250], dtype=np.uint8))
    neighbor = [
        replace(step, actor_id=18, observation=step.observation + 30, next_observation=step.next_observation + 30)
        for step in steps(6)
    ]
    ticks = [assembler.append_tick(pair) for pair in zip(first_segment + second_segment, neighbor, strict=True)]
    tail = assembler.drain()
    assert assembler.drain() == ()
    assert [len(rows) for rows in ticks] == [0, 0, 2, 1, 0, 1]
    assert len(tail) == 3
    rows = [row for tick in ticks for row in tick] + list(tail)
    assert [row.sequence_id for row in rows] == list(range(9, 16))
    for actor_id in (17, 18):
        assert [step for row in rows if row.actor_id == actor_id for step in learning_ids(row)] == list(range(10, 16))

    boundary_rows = ticks[2]
    assert [row.observations[positions(row.observation_valid)[-1]].item() for row in boundary_rows] == [93, 93]
    for row in boundary_rows:
        assert row.segment_id == 31 and row.episode_id == 23
        assert 250 not in row.observations
        assert row.life_lost.any() and row.segment_end.any() and not row.episode_reset.any()
    first_new = tail[0]
    assert first_new.segment_id == 32 and first_new.episode_id == 23
    assert positions(first_new.reset) == [2]
    assert not first_new.burn_in.any()
    assert first_new.observations[2].item() == 250
    assert first_new.pre_state.eq(0).all()
    overlapping = ticks[5][0]
    assert positions(overlapping.burn_in) == [0, 1]
    assert overlapping.pre_state.eq(0).all()
    assert overlapping.actor_id == 18


def test_explicit_reset_flushes_old_segment_and_missing_lookahead_stays_invalid():
    assembler = ReplayWindowAssembler(ReplayWindow(1, 2, 3), [17])
    first = steps(1)[0]
    assert assembler.append_tick([first]) == ()
    new = replace(steps(1, start=11)[0], segment_id=32, episode_id=24,
                  observation=np.array([180], dtype=np.uint8))
    previous, = assembler.append_tick([new])
    following, = assembler.drain()
    assert learning_ids(previous) == [10] and learning_ids(following) == [11]
    assert previous.segment_id == 31 and following.segment_id == 32
    assert previous.observations[:, 0].tolist() == [0, 40, 41, 0, 0, 0]
    assert positions(previous.lookahead_valid) == [2]
    assert not previous.segment_end.any() and not previous.terminated.any() and not previous.truncated.any()
    assert positions(following.reset) == [1]
    assert following.observations[1].item() == 180


def test_drain_keeps_owned_context_for_continuing_segment_without_reemitting_learning():
    assembler = ReplayWindowAssembler(ReplayWindow(2, 2, 2), [17])
    first, second = steps(2, lstm=True)
    assert assembler.append_tick([first]) == ()
    first.observation.fill(200)
    first.next_observation.fill(201)
    first.pre_state[0].fill_(-1)
    start, = assembler.drain()
    assert start.observations[2].item() == 40
    assert start.pre_state[0].eq(0).all()
    start.observations.zero_()
    start.pre_state[0].fill_(-2)
    assert assembler.drain() == ()
    assert assembler.append_tick([second]) == ()
    continuation, = assembler.drain()
    assert learning_ids(continuation) == [11]
    assert positions(continuation.burn_in) == [1]
    assert continuation.observations[:, 0].tolist() == [0, 40, 41, 42, 0, 0]
    assert continuation.pre_state[0].eq(0).all() and continuation.pre_state[1].eq(100).all()


def test_rejected_later_lane_preserves_earlier_lane_buffer_and_sequence_ids():
    assembler = ReplayWindowAssembler(ReplayWindow(0, 1, 1), [17, 18], first_sequence_id=3)
    first, second = steps(2)

    def neighbor(step):
        return replace(step, actor_id=18)

    assert [row.sequence_id for row in assembler.append_tick([first, neighbor(first)])] == [3, 4]
    with pytest.raises(ValueError, match="lane order"):
        assembler.append_tick([second])
    with pytest.raises(ValueError, match="decision gap for actor 18"):
        assembler.append_tick([second, replace(neighbor(second), step_id=12)])
    with pytest.raises(ValueError, match="finite float32"):
        assembler.append_tick([second, replace(neighbor(second), reward=float("nan"))])
    rows = assembler.append_tick([second, neighbor(second)])
    assert [(row.sequence_id, row.actor_id, learning_ids(row)) for row in rows] == [(5, 17, [11]), (6, 18, [11])]
