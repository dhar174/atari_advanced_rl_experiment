"""Contract tests for R12.2 SequenceIndex, oracle parity, wraparound, and R14 hooks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import (
    BoundaryPolicy,
    FrameRef,
    FrameStore,
    FrameStoreSpec,
    InvalidReason,
    SequenceIndex,
    SequenceStartRef,
    StaleReferenceError,
)


def _boundary(*, terminated=False, truncated=False, life_lost=False) -> ActorBoundary:
    seg_end = terminated or truncated or life_lost
    return ActorBoundary(
        terminated=terminated,
        truncated=truncated,
        life_lost=life_lost,
        segment_end=seg_end,
        autoreset=seg_end,
        episode_reset=terminated or truncated,
    )


def _frame(value: int) -> np.ndarray:
    return np.full((3, 3), value % 256, dtype=np.uint8)


def _state(value: float) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((1, 1, 2), value, dtype=torch.float32),
        torch.full((1, 1, 2), -value, dtype=torch.float32),
    )


class _RecordingListener:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, int]] = []
        self.active: dict[int, int] = {}

    def on_start_added(self, slot: int, ref: SequenceStartRef) -> None:
        self.events.append(("added", slot, ref.sequence_id))
        self.active[slot] = ref.sequence_id

    def on_start_updated(self, slot: int, ref: SequenceStartRef) -> None:
        self.events.append(("updated", slot, ref.sequence_id))
        self.active[slot] = ref.sequence_id

    def on_start_removed(self, slot: int, sequence_id: int, reason: InvalidReason) -> None:
        self.events.append(("removed", slot, sequence_id))
        assert self.active.pop(slot) == sequence_id


def _assert_matches_oracle(index: SequenceIndex) -> None:
    oracle = index.recompute_reference()
    live_slots = sorted(int(s) for s in index.valid_slot_array())
    assert live_slots == sorted(oracle.keys())
    assert index.valid_start_count == len(oracle)
    for slot in range(index.store.capacity_frames):
        if slot not in oracle:
            assert index.get_plan_for_slot(slot) is None
            assert index.explain_slot(slot) is not InvalidReason.VALID
            continue
        expected = oracle[slot]
        actual = index.get_plan_for_slot(slot)
        assert actual is not None
        assert actual.sequence_id == expected.sequence_id
        assert actual.start_ref == expected.start_ref
        assert actual.first_obs_ref == expected.first_obs_ref
        assert actual.context == expected.context
        assert actual.transition_count == expected.transition_count
        assert actual.observation_count == expected.observation_count
        assert actual.has_terminal_obs == expected.has_terminal_obs
        assert actual.has_open_tail_obs == expected.has_open_tail_obs
        index.validate_start(actual.to_ref())


def _push_frame(
    store: FrameStore,
    index: SequenceIndex,
    value: int,
    *,
    actor_id: int,
    episode_id: int,
    segment_id: int,
    step_id: int,
    observation_reset: bool = False,
    is_terminal_frame: bool = False,
    prev_ref: FrameRef | None = None,
    segment_step: int | None = None,
) -> FrameRef:
    affected: list[set[int]] = []
    ref, _ = store.append_frame(
        _frame(value),
        actor_id=actor_id,
        episode_id=episode_id,
        segment_id=segment_id,
        step_id=step_id,
        observation_reset=observation_reset,
        is_terminal_frame=is_terminal_frame,
        prev_ref=prev_ref,
        before_evict=lambda n: affected.append(index.prepare_eviction(n)),
    )
    if affected:
        index.finalize_eviction(affected[0])
    index.notify_slot_updated(ref.slot, segment_step=segment_step)
    return ref


@pytest.mark.parametrize("policy", ["pad_and_mask", "exclude_incomplete"])
@pytest.mark.parametrize("window", [
    ReplayWindow(burn_in=0, learning=1, horizon=1),
    ReplayWindow(burn_in=2, learning=3, horizon=2),
    ReplayWindow(burn_in=1, learning=2, horizon=3),
])
def test_incremental_index_matches_oracle_across_ten_wraparounds(
    policy: BoundaryPolicy, window: ReplayWindow,
) -> None:
    cap = 14
    store = FrameStore(FrameStoreSpec(
        capacity_frames=cap, frame_shape=(3, 3), actions=4, cell="LSTM", layers=1, hidden=2,
    ))
    index = SequenceIndex(store, window=window, stack_size=4, boundary_policy=policy)
    listener = _RecordingListener()
    index.add_listener(listener)

    rng = np.random.default_rng(123)
    # Mix 1-step episodes, short episodes, and episodes > 2x ring capacity across 2 interleaved actors.
    lengths = [1, 2, 3, 5, 31, 4, 2, 18, 1, 9, 30, 6, 3, 25, 8]
    step_ids = {0: 0, 1: 0}
    ep_id = 0
    seg_id = 0
    frame_val = 0

    for ep_len in lengths:
        actor = ep_id % 2
        prev_ref: FrameRef | None = None
        for t in range(ep_len):
            ref = _push_frame(
                store, index, frame_val,
                actor_id=actor, episode_id=ep_id, segment_id=seg_id, step_id=step_ids[actor],
                observation_reset=(t == 0), prev_ref=prev_ref, segment_step=t,
            )
            frame_val += 1
            _assert_matches_oracle(index)

            is_last = t == ep_len - 1
            boundary = (
                _boundary(terminated=(ep_id % 3 == 0), truncated=(ep_id % 3 != 0))
                if is_last else _boundary()
            )
            store.attach_transition(
                ref, action=int(rng.integers(0, 4)), reward=float(t), boundary=boundary,
                terminal_obs_available=(is_last and ep_id % 2 == 0),
                pre_state=_state(float(frame_val)),
            )
            index.notify_slot_updated(ref.slot, segment_step=t)
            _assert_matches_oracle(index)

            step_ids[actor] += 1
            prev_ref = ref

            if is_last and ep_id % 2 == 0:
                _push_frame(
                    store, index, frame_val,
                    actor_id=actor, episode_id=ep_id, segment_id=seg_id, step_id=step_ids[actor],
                    is_terminal_frame=True, prev_ref=prev_ref, segment_step=t + 1,
                )
                frame_val += 1
                _assert_matches_oracle(index)

        ep_id += 1
        seg_id += 1

    assert store.total_evicted >= 10 * cap
    # Listener active set must match live valid set exactly after heavy wraparound.
    assert sorted(listener.active.keys()) == sorted(int(s) for s in index.valid_slot_array())
    for pos in range(index.valid_start_count):
        ref = index.get_start_ref(pos)
        assert listener.active[ref.start_ref.slot] == ref.sequence_id
        assert store.is_alive(ref.start_ref)
        assert store.is_alive(ref.first_obs_ref)


def test_overwritten_predecessor_and_lookahead_invalidate_only_dependent_starts() -> None:
    window = ReplayWindow(burn_in=1, learning=2, horizon=2)  # max_fwd = 3 transitions + successor = 4 obs ahead
    store = FrameStore(FrameStoreSpec(capacity_frames=10, frame_shape=(3, 3), actions=2))
    index = SequenceIndex(store, window=window, stack_size=3, boundary_policy="exclude_incomplete")

    refs: list[FrameRef] = []
    prev: FrameRef | None = None
    for t in range(10):
        ref = _push_frame(
            store, index, t, actor_id=0, episode_id=0, segment_id=0, step_id=t,
            observation_reset=(t == 0), prev_ref=prev, segment_step=t,
        )
        if t < 9:
            store.attach_transition(ref, action=0, reward=1.0, boundary=_boundary())
            index.notify_slot_updated(ref.slot, segment_step=t)
        refs.append(ref)
        prev = ref

    _assert_matches_oracle(index)
    # Valid s_learn slots: t=1..6 (Wait: t=6 needs d6,d7,d8 + obs d9 -> exact! t=0 lacks burn-in in exclude_incomplete).
    valid_before = {index.get_plan_for_slot(s).start_ref.frame_id for s in index.valid_slot_array()}  # type: ignore[union-attr]
    assert valid_before == {1, 2, 3, 4, 5, 6}
    assert index.explain_slot(0) is InvalidReason.MISSING_BURN_IN
    assert index.explain_slot(7) is InvalidReason.MISSING_LOOKAHEAD
    assert index.explain_slot(9) is InvalidReason.NOT_A_DECISION

    # Save a known-valid start ref for t=1, then overwrite t=0 (slot 0).
    ref_t1 = index.get_plan_for_slot(refs[1].slot).to_ref()  # type: ignore[union-attr]
    ref_t4 = index.get_plan_for_slot(refs[4].slot).to_ref()  # type: ignore[union-attr]
    store.attach_transition(refs[9], action=0, reward=1.0, boundary=_boundary())
    index.notify_slot_updated(refs[9].slot, segment_step=9)
    _push_frame(store, index, 100, actor_id=0, episode_id=0, segment_id=0, step_id=10, prev_ref=refs[9], segment_step=10)
    _assert_matches_oracle(index)

    # t=1 lost burn-in predecessor (t=0); t=2 and t=3 lost C=3 stack history (first_obs=t=1,t=2 both need t=0)!
    assert index.explain_slot(refs[1].slot) is InvalidReason.MISSING_BURN_IN
    assert index.explain_slot(refs[2].slot) is InvalidReason.MISSING_STACK_HISTORY
    assert index.explain_slot(refs[3].slot) is InvalidReason.MISSING_STACK_HISTORY
    # Unaffected t=4 (first_obs=t=3, stack=[t=1,t=2,t=3]) remains valid and current.
    index.validate_start(ref_t4)
    with pytest.raises(StaleReferenceError):
        index.validate_start(ref_t1)
    assert index.get_plan_for_slot(refs[4].slot) is not None


def test_negative_fixture_incomplete_lookahead_rejected_without_terminal() -> None:
    window = ReplayWindow(burn_in=0, learning=2, horizon=3)  # needs 4 transitions + successor
    store = FrameStore(FrameStoreSpec(capacity_frames=8, frame_shape=(3, 3), actions=2))
    index = SequenceIndex(store, window=window, stack_size=2, boundary_policy="pad_and_mask")

    prev: FrameRef | None = None
    refs: list[FrameRef] = []
    for t in range(4):
        ref = _push_frame(
            store, index, t, actor_id=0, episode_id=0, segment_id=0, step_id=t,
            observation_reset=(t == 0), prev_ref=prev, segment_step=t,
        )
        if t < 3:
            store.attach_transition(ref, action=0, reward=0.0, boundary=_boundary())
            index.notify_slot_updated(ref.slot, segment_step=t)
        refs.append(ref)
        prev = ref

    # Only 3 real transitions exist in an open segment: no start may be valid before lookahead arrives.
    assert index.valid_start_count == 0
    assert index.explain_slot(refs[0].slot) is InvalidReason.MISSING_LOOKAHEAD

    # Flushing open tail explicitly permits sampling pending decisions without fabricating segment_end.
    published = index.mark_open_tail_flushed(refs[3].slot)
    assert published == 3
    assert index.valid_start_count == 3
    _assert_matches_oracle(index)


def test_missing_mid_segment_pre_state_invalidates_start() -> None:
    window = ReplayWindow(burn_in=0, learning=1, horizon=1)
    store = FrameStore(FrameStoreSpec(
        capacity_frames=6, frame_shape=(3, 3), actions=2, cell="GRU", layers=1, hidden=2,
        state_snapshot_stride=2,
    ))
    index = SequenceIndex(store, window=window, stack_size=2, boundary_policy="pad_and_mask")

    r0 = _push_frame(store, index, 0, actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True, segment_step=0)
    store.attach_transition(r0, action=0, reward=0.0, boundary=_boundary(),
                            pre_state=torch.zeros((1, 1, 2)))
    index.notify_slot_updated(r0.slot, segment_step=0)
    r1 = _push_frame(store, index, 1, actor_id=0, episode_id=0, segment_id=0, step_id=1, prev_ref=r0, segment_step=1)
    store.attach_transition(r1, action=0, reward=0.0, boundary=_boundary(),
                            pre_state=torch.ones((1, 1, 2)))  # skipped because step_id=1 % stride=2 != 0
    index.notify_slot_updated(r1.slot, segment_step=1)
    r2 = _push_frame(store, index, 2, actor_id=0, episode_id=0, segment_id=0, step_id=2, prev_ref=r1, segment_step=2)
    store.attach_transition(r2, action=0, reward=0.0, boundary=_boundary(terminated=True),
                            pre_state=torch.full((1, 1, 2), 2.0))
    index.notify_slot_updated(r2.slot, segment_step=2)

    assert index.explain_slot(r0.slot) is InvalidReason.VALID
    assert index.explain_slot(r1.slot) is InvalidReason.MISSING_PRE_STATE
    assert index.explain_slot(r2.slot) is InvalidReason.VALID
    _assert_matches_oracle(index)


def test_lookahead_overwrite_by_other_actor_and_multi_wrap_staleness() -> None:
    # Actor 0 has a valid window whose lookahead slot is overwritten by Actor 1 wrapping around.
    window = ReplayWindow(burn_in=0, learning=2, horizon=2)  # needs 3 trans + successor = 4 slots
    store = FrameStore(FrameStoreSpec(capacity_frames=6, frame_shape=(3, 3), actions=2))
    index = SequenceIndex(store, window=window, stack_size=1, boundary_policy="exclude_incomplete")

    refs0: list[FrameRef] = []
    prev: FrameRef | None = None
    for t in range(4):
        ref = _push_frame(store, index, t, actor_id=0, episode_id=0, segment_id=0, step_id=t,
                          observation_reset=(t == 0), prev_ref=prev, segment_step=t)
        if t < 3:
            store.attach_transition(ref, action=0, reward=1.0, boundary=_boundary())
            index.notify_slot_updated(ref.slot, segment_step=t)
        refs0.append(ref)
        prev = ref
    saved_ref = index.get_plan_for_slot(refs0[0].slot).to_ref()  # type: ignore[union-attr]
    assert index.valid_start_count == 1

    # Actor 1 writes 6 frames across the ring: first 2 occupy free slots 4,5; next 4 overwrite 0..3.
    prev1: FrameRef | None = None
    for k in range(6):
        r1 = _push_frame(store, index, 50 + k, actor_id=1, episode_id=1, segment_id=1, step_id=k,
                         observation_reset=(k == 0), prev_ref=prev1, segment_step=k)
        prev1 = r1
    # Verify ref stays stale across multiple generations (gen 1 -> 2 -> 3).
    for k in range(6, 12):
        r1 = _push_frame(store, index, 80 + k, actor_id=1, episode_id=1, segment_id=1, step_id=k,
                         prev_ref=prev1, segment_step=k)
        prev1 = r1
    with pytest.raises(StaleReferenceError):
        index.validate_start(saved_ref)
    _assert_matches_oracle(index)

    # Specifically overwrite ONLY lookahead slot (refs_a[3]) by writing 3 frames on a 7-slot ring.
    store7 = FrameStore(FrameStoreSpec(capacity_frames=7, frame_shape=(3, 3), actions=2))
    idx7 = SequenceIndex(store7, window=window, stack_size=1, boundary_policy="exclude_incomplete")
    # Put Actor 1 on slots 0..2, Actor 0 on slots 3..6 (s_learn=3, lookahead/succ=6).
    p1: FrameRef | None = None
    for k in range(3):
        p1 = _push_frame(store7, idx7, 10 + k, actor_id=1, episode_id=1, segment_id=1, step_id=k,
                         observation_reset=(k == 0), prev_ref=p1, segment_step=k)
    a_refs: list[FrameRef] = []
    pa: FrameRef | None = None
    for t in range(4):
        ra = _push_frame(store7, idx7, 20 + t, actor_id=0, episode_id=0, segment_id=0, step_id=t,
                         observation_reset=(t == 0), prev_ref=pa, segment_step=t)
        if t < 3:
            store7.attach_transition(ra, action=0, reward=0.0, boundary=_boundary())
            idx7.notify_slot_updated(ra.slot, segment_step=t)
        a_refs.append(ra)
        pa = ra
    assert idx7.explain_slot(a_refs[0].slot) is InvalidReason.VALID
    # Wrap slot 0..2 (Actor 1's old slots) leaves Actor 0 intact.
    for k in range(3):
        _push_frame(store7, idx7, 30 + k, actor_id=2, episode_id=2 + k, segment_id=2 + k, step_id=0,
                    observation_reset=True, segment_step=0)
    assert idx7.explain_slot(a_refs[0].slot) is InvalidReason.VALID
    # In a single FIFO ring, advancing write_cursor past a_refs[0] invalidates the start directly.
    for k in range(3, 7):
        _push_frame(store7, idx7, 30 + k, actor_id=2, episode_id=2 + k, segment_id=2 + k, step_id=0,
                    observation_reset=True, segment_step=0)
    assert idx7.explain_slot(a_refs[0].slot) is InvalidReason.NOT_A_DECISION
    _assert_matches_oracle(idx7)


def test_require_pre_state_false_rejected_when_states_enabled() -> None:
    store = FrameStore(FrameStoreSpec(capacity_frames=6, frame_shape=(3, 3), actions=2, cell="GRU", layers=1, hidden=2))
    with pytest.raises(ValueError, match="require_pre_state=False"):
        SequenceIndex(store, window=ReplayWindow(burn_in=0, learning=1, horizon=1), require_pre_state=False)


def test_repeated_drain_preserves_sequence_id_and_counter_invariant() -> None:
    window = ReplayWindow(burn_in=0, learning=2, horizon=2)
    store = FrameStore(FrameStoreSpec(capacity_frames=12, frame_shape=(3, 3), actions=2))
    index = SequenceIndex(store, window=window, stack_size=1, boundary_policy="pad_and_mask")
    listener = _RecordingListener()
    index.add_listener(listener)

    r0 = _push_frame(store, index, 0, actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True, segment_step=0)
    store.attach_transition(r0, action=0, reward=0.0, boundary=_boundary())
    r1 = _push_frame(store, index, 1, actor_id=0, episode_id=0, segment_id=0, step_id=1, prev_ref=r0, segment_step=1)
    assert index.mark_open_tail_flushed(r1.slot) == 1
    seq0 = index.get_plan_for_slot(r0.slot).sequence_id  # type: ignore[union-attr]

    store.attach_transition(r1, action=0, reward=0.0, boundary=_boundary())
    r2 = _push_frame(store, index, 2, actor_id=0, episode_id=0, segment_id=0, step_id=2, prev_ref=r1, segment_step=2)
    assert index.mark_open_tail_flushed(r2.slot) == 1
    assert index.get_plan_for_slot(r0.slot).sequence_id == seq0  # type: ignore[union-attr]
    assert index.published_starts == 2 <= store.total_transitions
    _assert_matches_oracle(index)


def test_interior_notify_and_index_restore_validation_and_exclude_flushed() -> None:
    from copy import deepcopy

    window = ReplayWindow(burn_in=1, learning=1, horizon=1)
    store = FrameStore(FrameStoreSpec(capacity_frames=8, frame_shape=(3, 3), actions=2))
    index = SequenceIndex(store, window=window, stack_size=1, boundary_policy="exclude_incomplete")

    r0 = _push_frame(store, index, 0, actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True, segment_step=0)
    r1 = _push_frame(store, index, 1, actor_id=0, episode_id=0, segment_id=0, step_id=1, prev_ref=r0, segment_step=1)
    r2 = _push_frame(store, index, 2, actor_id=0, episode_id=0, segment_id=0, step_id=2, prev_ref=r1, segment_step=2)
    store.attach_transition(r1, action=0, reward=0.0, boundary=_boundary())
    index.notify_slot_updated(r1.slot)
    assert index.explain_slot(r1.slot) is InvalidReason.MISSING_BURN_IN
    # Interior update to r0 must propagate forward to r1!
    store.attach_transition(r0, action=0, reward=0.0, boundary=_boundary())
    index.notify_slot_updated(r0.slot)
    assert index.explain_slot(r1.slot) is InvalidReason.VALID
    # Flushing r2 under exclude_incomplete must NOT make incomplete r2 valid (r2 has no transition).
    assert index.mark_open_tail_flushed(r2.slot) == 0
    _assert_matches_oracle(index)

    # Restore validation must reject duplicate sequence_ids, published_starts < len(plans), and bool-for-int config.
    saved = index.state_dict()
    bad_pub = deepcopy(saved)
    bad_pub["published_starts"] = 0
    with pytest.raises(ValueError, match="published_starts"):
        index.load_state_dict(bad_pub)

    bad_cfg = deepcopy(saved)
    bad_cfg["config"]["window"]["burn_in"] = True
    with pytest.raises(ValueError, match="configuration"):
        index.load_state_dict(bad_cfg)

    store.attach_transition(r2, action=0, reward=0.0, boundary=_boundary(terminated=True))
    index.notify_slot_updated(r2.slot)
    saved2 = index.state_dict()
    assert len(saved2["plans"]) == 2
    bad_dup = deepcopy(saved2)
    bad_dup["plans"][1]["sequence_id"] = bad_dup["plans"][0]["sequence_id"]
    with pytest.raises(ValueError, match="duplicate sequence_id"):
        index.load_state_dict(bad_dup)
