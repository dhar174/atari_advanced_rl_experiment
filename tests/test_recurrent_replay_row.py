"""Deterministic segment-local replay row contracts."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from atari_rl.actors import ActorBoundary, ActorStep
from atari_rl.recurrent_replay import BehaviorProvenance, RecurrentReplayRow, ReplayWindow, build_replay_row


ACTIVE = ActorBoundary(False, False, False, False, False, False)
TERMINAL = ActorBoundary(True, False, False, True, True, True)
TIMEOUT = ActorBoundary(False, True, False, True, True, True)
LIFE_CUT = ActorBoundary(False, False, True, True, True, False)


def positions(mask):
    return mask.nonzero(as_tuple=True)[0].tolist()


def steps(count, *, start=10, reset=True, end=ACTIVE, have_final=True, lstm=False):
    records = []
    for index in range(count):
        final_step = index == count - 1
        boundary = end if final_step else ACTIVE
        frame = 40 + index
        state = torch.full((2, 1, 5), float(index))
        seed = (state, state + 100) if lstm else state
        records.append(ActorStep(
            actor_id=17, episode_id=23, segment_id=31, step_id=start + index,
            observation=np.array([frame], dtype=np.uint8), observation_reset=reset and index == 0,
            pre_state=seed, post_state=seed, action=index % 4,
            behavior={"source": "warmup_random" if index == 0 else "noisy",
                      "head": 1 if index else None, "policy_version": 2},
            reward=float(index), terminated=boundary.terminated, truncated=boundary.truncated,
            next_observation=np.array([250 if boundary.autoreset else frame + 1], dtype=np.uint8),
            terminal_observation=np.array([93], dtype=np.uint8) if boundary.autoreset and have_final else None,
            info={}, autoreset_info={} if boundary.autoreset else None, boundary=boundary,
        ))
    return records


@pytest.mark.parametrize(("count", "boundary", "have_final"), [
    (1, TERMINAL, True),
    (2, TIMEOUT, False),
    (4, LIFE_CUT, True),
])
def test_short_segment_never_contains_autoreset_observation(count, boundary, have_final):
    row = build_replay_row(steps(count, end=boundary, have_final=have_final),
                           window=ReplayWindow(2, 3, 2), context=0, sequence_id=5)
    transition_slots = list(range(2, 2 + count))
    observation_slots = transition_slots + ([2 + count] if have_final else [])
    assert row.observations.shape == (7, 1)
    assert positions(row.reset) == [2]
    assert positions(row.burn_in) == []
    assert positions(row.observation_valid) == observation_slots
    assert positions(row.lookahead_valid) == observation_slots[1:]
    assert positions(row.transition_valid) == transition_slots
    assert positions(row.learning_mask) == transition_slots[:3]
    assert positions(row.segment_end) == positions(row.autoreset) == transition_slots[-1:]
    for name in ("terminated", "truncated", "life_lost", "episode_reset"):
        assert positions(getattr(row, name)) == (transition_slots[-1:] if getattr(boundary, name) else [])
    assert row.observations[2 + count].item() == (93 if have_final else 0)
    assert 250 not in row.observations
    assert row.behavior[0] == BehaviorProvenance("warmup_random", None, 2)


def test_mid_segment_context_and_versioned_roundtrip_own_state_and_observations():
    source = steps(5, reset=False, start=57, lstm=True)
    window = ReplayWindow(2, 2, 2)
    row = build_replay_row(source, window=window, context=2, sequence_id=7)
    assert (row.sequence_id, row.actor_id, row.episode_id, row.segment_id, row.start_step_id) == (7, 17, 23, 31, 57)
    assert positions(row.reset) == []
    assert positions(row.burn_in) == [0, 1]
    assert positions(row.learning_mask) == [2, 3]
    assert positions(row.lookahead_valid) == [3, 4, 5]
    assert row.observations[:, 0].tolist() == [40, 41, 42, 43, 44, 45]
    assert row.pre_state[0].eq(0).all()
    assert row.pre_state[1].eq(100).all()
    assert row.behavior[1] == BehaviorProvenance("noisy", 1, 2)
    state = row.state_dict()
    assert (state["version"], state["state_layout"]) == (2, 1)
    restored = RecurrentReplayRow.from_state_dict(state)
    row.observations.zero_()
    source[0].pre_state[0].fill_(-1)
    state["row"]["observations"].zero_()
    state["row"]["pre_state"][0].fill_(-5)
    assert restored.observations[:, 0].tolist() == [40, 41, 42, 43, 44, 45]
    assert restored.pre_state[0].shape == (2, 1, 5)
    assert restored.pre_state[0].eq(0).all()
    candidate = restored.state_dict()
    assert candidate["row"]["behavior"] == state["row"]["behavior"]
    for key in ("observation_valid", "reset", "burn_in", "lookahead_valid", "transition_valid", "learning_mask"):
        torch.testing.assert_close(candidate["row"][key], state["row"][key])


@pytest.mark.parametrize("change", [
    {"actor_id": 90},
    {"episode_id": 24},
    {"segment_id": 32},
    {"step_id": 12},
    {"observation_reset": True},
])
def test_builder_rejects_identity_or_chronology_break(change):
    records = steps(2)
    records[1] = replace(records[1], **change)
    with pytest.raises(ValueError, match="lane, segment, reset or decision gap"):
        build_replay_row(records, window=ReplayWindow(0, 2, 1), context=0, sequence_id=0)


def test_builder_rejects_internal_boundary_and_wrong_successor():
    cases = [
        (steps(1, end=TERMINAL) + steps(2)[1:], "invalid boundary"),
        ([*steps(2)[:1], replace(steps(2)[1], observation=np.array([250], dtype=np.uint8))],
         "previous successor"),
    ]
    for records, error in cases:
        with pytest.raises(ValueError, match=error):
            build_replay_row(records, window=ReplayWindow(0, 2, 1), context=0, sequence_id=0)


def test_row_restore_rejects_unknown_version_and_invalid_masks_or_state():
    original = build_replay_row(steps(1, end=TERMINAL), window=ReplayWindow(0, 2, 2), context=0, sequence_id=0)
    state = original.state_dict()
    with pytest.raises(ValueError, match="version"):
        RecurrentReplayRow.from_state_dict({**state, "version": 1})
    for name, corrupt in (
        ("observation_valid", torch.tensor([True, False, True, False])),
        ("reset", torch.tensor([True, True, False, False])),
        ("pre_state", torch.zeros(1, 2, 5)),
    ):
        with pytest.raises(ValueError, match="invalid recurrent replay row"):
            RecurrentReplayRow.from_state_dict({**state, "row": {**state["row"], name: corrupt}})
    assert original.observations[:, 0].tolist() == [40, 93, 0, 0]
