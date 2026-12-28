"""Unit and contract tests for R12.1 FrameStore and R12.3 generation-safe references."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.replay import (
    CAPACITY_UNIT,
    FrameRef,
    FrameStore,
    FrameStoreSpec,
    StaleReferenceError,
)


def _open_boundary() -> ActorBoundary:
    return ActorBoundary(
        terminated=False,
        truncated=False,
        life_lost=False,
        segment_end=False,
        autoreset=False,
        episode_reset=False,
    )


def _terminal_boundary() -> ActorBoundary:
    return ActorBoundary(
        terminated=True,
        truncated=False,
        life_lost=False,
        segment_end=True,
        autoreset=True,
        episode_reset=True,
    )


def _life_loss_boundary() -> ActorBoundary:
    return ActorBoundary(
        terminated=False,
        truncated=False,
        life_lost=True,
        segment_end=True,
        autoreset=True,
        episode_reset=False,
    )


def _frame(value: int, shape: tuple[int, int] = (4, 4)) -> np.ndarray:
    return np.full(shape, value % 256, dtype=np.uint8)


def _lstm_state(fill: float, layers: int = 1, hidden: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    h = torch.full((layers, 1, hidden), fill, dtype=torch.float32)
    c = torch.full((layers, 1, hidden), -fill, dtype=torch.float32)
    return h, c


def test_frame_store_spec_validation() -> None:
    spec = FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4), actions=4)
    assert spec.capacity_unit == CAPACITY_UNIT == "unique_frames"
    assert not spec.states_enabled
    assert spec.resolved_state_pool_capacity == 0

    with pytest.raises(ValueError, match="capacity_unit"):
        FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4), actions=4, capacity_unit="sequences")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capacity_frames"):
        FrameStoreSpec(capacity_frames=0, frame_shape=(4, 4), actions=4)
    with pytest.raises(ValueError, match="frame_shape"):
        FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4, 3), actions=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state_snapshot_stride"):
        FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4), actions=4, cell="LSTM", state_snapshot_stride=0)
    with pytest.raises(ValueError, match="state_pool_capacity"):
        FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4), actions=4, cell="GRU", state_pool_capacity=9)
    with pytest.raises(ValueError, match="bootstrap_heads"):
        FrameStoreSpec(capacity_frames=8, frame_shape=(4, 4), actions=4, bootstrap_heads=0)


def test_unique_frame_storage_and_write_once_transition() -> None:
    store = FrameStore(FrameStoreSpec(
        capacity_frames=10,
        frame_shape=(4, 4),
        actions=4,
        cell="LSTM",
        layers=2,
        hidden=3,
        bootstrap_heads=2,
    ))
    refs: list[FrameRef] = []
    # An episode of 3 transitions occupies 4 unique frames (no next_observation duplication).
    prev: FrameRef | None = None
    for t in range(4):
        ref, notice = store.append_frame(
            _frame(10 + t),
            actor_id=0,
            episode_id=1,
            segment_id=0,
            step_id=t,
            observation_reset=(t == 0),
            is_terminal_frame=(t == 3),
            prev_ref=prev,
        )
        assert notice is None
        refs.append(ref)
        prev = ref
        if t < 3:
            boundary = _terminal_boundary() if t == 2 else _open_boundary()
            stored = store.attach_transition(
                ref,
                action=t % 4,
                reward=float(t + 1),
                boundary=boundary,
                terminal_obs_available=(t == 2),
                behavior_source="greedy",
                behavior_head=1,
                behavior_policy_version=7,
                behavior_noise_ref=99 + t,
                pre_state=_lstm_state(float(t + 1), layers=2, hidden=3),
                bootstrap_mask=np.array([True, t % 2 == 0], dtype=bool),
            )
            assert stored is True

    assert store.occupied_frames == 4
    assert store.total_transitions == 3
    assert store.write_cursor == 4

    # Attaching a transition twice or on a terminal-only slot must fail.
    with pytest.raises(ValueError, match="already attached"):
        store.attach_transition(refs[0], action=0, reward=0.0, boundary=_open_boundary(),
                                bootstrap_mask=np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="terminal-only"):
        store.attach_transition(refs[3], action=0, reward=0.0, boundary=_open_boundary(),
                                bootstrap_mask=np.ones(2, dtype=bool))
    # Linking a frame after a terminal-only frame must fail.
    with pytest.raises(ValueError, match="terminal-only"):
        store.append_frame(
            _frame(99), actor_id=0, episode_id=1, segment_id=0, step_id=4, prev_ref=refs[3],
        )

    # Linking across distinct episodes must fail.
    with pytest.raises(ValueError, match="across episode"):
        store.append_frame(
            _frame(50), actor_id=0, episode_id=2, segment_id=1, step_id=4, prev_ref=refs[2],
        )

    view = store.resolve_frame(refs[1])
    assert np.array_equal(view.frame, _frame(11))
    assert view.has_transition
    assert view.action == 1
    assert view.reward == 2.0
    assert view.behavior_source == "greedy"
    assert view.behavior_head == 1
    assert view.behavior_policy_version == 7
    assert view.behavior_noise_ref == 100
    assert view.state_policy_version == 7
    assert np.array_equal(view.bootstrap_mask, np.array([True, False], dtype=bool))
    h, c = store.read_pre_state(refs[1].slot)
    assert torch.equal(h, torch.full((2, 1, 3), 2.0))
    assert torch.equal(c, torch.full((2, 1, 3), -2.0))

    # Mutating the returned view must not corrupt stored pixels.
    view.frame[:] = 0
    assert store.frame_matches(refs[1], _frame(11))


def test_generation_safe_wraparound_and_modular_slot_negative_fixture() -> None:
    store = FrameStore(FrameStoreSpec(capacity_frames=4, frame_shape=(2, 2), actions=3))
    old_refs: list[FrameRef] = []
    prev: FrameRef | None = None
    for t in range(4):
        ref, notice = store.append_frame(
            _frame(t, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=t,
            observation_reset=(t == 0), prev_ref=prev,
        )
        assert notice is None
        old_refs.append(ref)
        prev = ref

    # Wrap by 2 slots, overwriting old_refs[0] and old_refs[1].
    evictions = []
    for t in range(4, 6):
        ref, notice = store.append_frame(
            _frame(100 + t, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=t,
            prev_ref=prev, before_evict=evictions.append,
        )
        assert notice is not None
        assert notice.slot == t % 4
        assert notice.old_generation == 1
        assert notice.old_frame_id == t - 4
        prev = ref

    assert len(evictions) == 2
    assert not store.is_alive(old_refs[0])
    assert not store.is_alive(old_refs[1])
    assert store.is_alive(old_refs[2])
    assert store.is_alive(old_refs[3])

    # Negative fixture: modular slot index alone still sees an occupied slot with wrong data.
    current_slot0 = store.ref_for_slot(old_refs[0].slot)
    assert current_slot0 is not None
    assert current_slot0.slot == old_refs[0].slot
    assert current_slot0.generation == old_refs[0].generation + 1
    assert current_slot0.frame_id != old_refs[0].frame_id

    # Generation-safe access rejects stale refs and refuses to follow overwritten predecessors.
    with pytest.raises(StaleReferenceError):
        store.resolve_frame(old_refs[0])
    with pytest.raises(StaleReferenceError):
        store.attach_transition(old_refs[1], action=0, reward=0.0, boundary=_open_boundary())
    with pytest.raises(StaleReferenceError):
        store.append_frame(_frame(200, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=6, prev_ref=old_refs[1])

    assert store.prev_slot_if_alive(old_refs[2].slot) is None
    assert store.next_slot_if_alive(old_refs[2].slot) == old_refs[3].slot


def test_capacity_one_wraparound_has_no_self_loop() -> None:
    store = FrameStore(FrameStoreSpec(capacity_frames=1, frame_shape=(2, 2), actions=2))
    r0, _ = store.append_frame(_frame(1, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True)
    r1, notice = store.append_frame(_frame(2, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=1, prev_ref=r0)
    assert notice is not None
    assert not store.is_alive(r0)
    assert store.is_alive(r1)
    assert store.prev_slot_if_alive(r1.slot) is None
    assert store.next_slot_if_alive(r1.slot) is None


def test_segment_vs_episode_linkage() -> None:
    store = FrameStore(FrameStoreSpec(capacity_frames=8, frame_shape=(2, 2), actions=2))
    r0, _ = store.append_frame(_frame(1, (2, 2)), actor_id=0, episode_id=5, segment_id=0, step_id=0, observation_reset=True)
    store.attach_transition(r0, action=0, reward=0.0, boundary=_life_loss_boundary())
    # Same episode_id, incremented segment_id (episode-level visual stack linkage).
    r1, _ = store.append_frame(
        _frame(2, (2, 2)), actor_id=0, episode_id=5, segment_id=1, step_id=1,
        observation_reset=True, prev_ref=r0,
    )
    assert store.prev_slot_if_alive(r1.slot, require_same_segment=False) == r0.slot
    assert store.prev_slot_if_alive(r1.slot, require_same_segment=True) is None
    assert store.next_slot_if_alive(r0.slot, require_same_segment=True) is None
    assert store.next_slot_if_alive(r0.slot, require_same_segment=False) == r1.slot


def test_sparse_state_pool_freelist_and_exhaustion() -> None:
    store = FrameStore(FrameStoreSpec(
        capacity_frames=6,
        frame_shape=(2, 2),
        actions=2,
        cell="GRU",
        layers=1,
        hidden=4,
        state_snapshot_stride=2,
        state_pool_capacity=2,
    ))
    stored_flags = []
    for t in range(6):
        ref, _ = store.append_frame(_frame(t, (2, 2)), actor_id=t, episode_id=t, segment_id=t, step_id=0, observation_reset=True)
        stored = store.attach_transition(
            ref, action=0, reward=0.0, boundary=_open_boundary(),
            pre_state=torch.full((1, 1, 4), float(t + 1), dtype=torch.float32),
        )
        stored_flags.append(stored)
    # Pool capacity is 2: first two eligible slots get states; remaining 4 safely skip without aliasing.
    assert stored_flags == [True, True, False, False, False, False]
    assert store.state_pool_used == 2
    assert torch.equal(store.read_pre_state(0), torch.full((1, 1, 4), 1.0))
    assert torch.equal(store.read_pre_state(1), torch.full((1, 1, 4), 2.0))
    with pytest.raises(ValueError, match="no stored recurrent pre_state"):
        store.read_pre_state(2)

    # Evicting slot 0 frees its pool index for slot 6 (which lands at ring slot 0).
    ref6, _ = store.append_frame(_frame(60, (2, 2)), actor_id=9, episode_id=9, segment_id=9, step_id=0, observation_reset=True)
    assert store.attach_transition(
        ref6, action=1, reward=1.0, boundary=_open_boundary(),
        pre_state=torch.full((1, 1, 4), 99.0, dtype=torch.float32),
    ) is True
    assert store.state_pool_used == 2
    assert torch.equal(store.read_pre_state(ref6.slot), torch.full((1, 1, 4), 99.0))


def test_storage_bytes_breakdown_matches_backing_arrays() -> None:
    store = FrameStore(FrameStoreSpec(
        capacity_frames=16, frame_shape=(8, 8), actions=4, cell="LSTM", layers=1, hidden=5, bootstrap_heads=3,
    ))
    bytes_map = store.storage_bytes_breakdown()
    assert bytes_map["raw_frame_bytes"] == 16 * 8 * 8
    assert bytes_map["bootstrap_behavior_metadata_bytes"] == 16 * (2 + 4 + 8 + 8 + 3)
    expected_state = 16 * (1 + 4 + 8) + 2 * (16 * 1 * 5 * 4)
    assert bytes_map["recurrent_state_bytes"] == expected_state
    # 11 bools (11) + 4 int32 (16) + 12 int64 (96) + 1 float32 reward (4) + two write identities (32) + decision ID (8)
    assert bytes_map["transition_metadata_bytes"] == 16 * (11 + 16 + 96 + 4 + 32 + 8)


def test_frame_store_terminal_and_cross_segment_links_and_overflow_guards() -> None:
    store = FrameStore(FrameStoreSpec(
        capacity_frames=8, frame_shape=(2, 2), actions=2,
        cell="GRU", layers=1, hidden=2, state_snapshot_stride=2, state_pool_capacity=2,
    ))
    r0, _ = store.append_frame(_frame(1, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True)
    # Overflowing behavior_noise_ref must NOT leak a state_free_list slot or attach transition.
    with pytest.raises(ValueError, match="exceeds supported integer range"):
        store.attach_transition(
            r0, action=0, reward=0.0, boundary=_life_loss_boundary(), terminal_obs_available=True,
            behavior_noise_ref=2**63, pre_state=torch.ones((1, 1, 2)),
        )
    assert store.state_pool_used == 0
    assert store.total_transitions == 0

    store.attach_transition(
        r0, action=0, reward=0.0, boundary=_life_loss_boundary(), terminal_obs_available=True,
        pre_state=torch.ones((1, 1, 2)),
    )
    r_term, _ = store.append_frame(
        _frame(2, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=1,
        is_terminal_frame=True, prev_ref=r0,
    )
    # Duplicate terminal frame on same predecessor must fail.
    with pytest.raises(ValueError, match="live terminal frame"):
        store.append_frame(
            _frame(3, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=1,
            is_terminal_frame=True, prev_ref=r0,
        )
    # Cross-segment continuation keeps terminal_next link intact!
    r_seg1, _ = store.append_frame(
        _frame(4, (2, 2)), actor_id=0, episode_id=0, segment_id=1, step_id=1,
        observation_reset=True, prev_ref=r0,
    )
    assert store.terminal_slot_if_alive(r0.slot) == r_term.slot
    assert store.next_slot_if_alive(r0.slot, require_same_segment=False) == r_seg1.slot
    assert store.next_slot_if_alive(r0.slot, require_same_segment=True) is None

    # Intra-segment branching on a live successor must fail.
    with pytest.raises(ValueError, match="live successor link"):
        store.append_frame(
            _frame(5, (2, 2)), actor_id=0, episode_id=0, segment_id=1, step_id=2,
            observation_reset=True, prev_ref=r0,
        )

    # episode_id > int64.max must be rejected before mutating ring.
    before_ins = store.total_inserted
    with pytest.raises(ValueError, match="int64 range"):
        store.append_frame(
            _frame(6, (2, 2)), actor_id=0, episode_id=2**63, segment_id=0, step_id=0, observation_reset=True,
        )
    assert store.total_inserted == before_ins


def test_frame_store_state_dict_roundtrip_and_tamper_rejection() -> None:
    spec = FrameStoreSpec(
        capacity_frames=5, frame_shape=(3, 3), actions=4, cell="LSTM", layers=1, hidden=2,
        state_snapshot_stride=2, state_pool_capacity=2, bootstrap_heads=2,
    )
    store = FrameStore(spec)
    prev: FrameRef | None = None
    last_ref: FrameRef | None = None
    for t in range(8):
        ref, _ = store.append_frame(
            _frame(t * 3, (3, 3)), actor_id=0, episode_id=0, segment_id=0, step_id=t,
            observation_reset=(t == 0), prev_ref=prev,
        )
        store.attach_transition(
            ref, action=t % 4, reward=float(t), boundary=_open_boundary(),
            behavior_source="noisy", behavior_head=t % 2, behavior_policy_version=t,
            pre_state=_lstm_state(float(t + 1), layers=1, hidden=2),
            bootstrap_mask=np.array([True, t % 2 == 1], dtype=bool),
        )
        prev = ref
        last_ref = ref

    saved = store.state_dict()
    restored = FrameStore(spec)
    restored.load_state_dict(saved)

    assert restored.write_cursor == store.write_cursor
    assert restored.occupied_frames == store.occupied_frames
    assert restored.total_inserted == store.total_inserted
    assert restored.total_evicted == store.total_evicted
    assert restored.total_transitions == store.total_transitions
    assert restored.next_frame_id == store.next_frame_id
    assert restored.state_pool_used == store.state_pool_used
    assert restored.history_span() == store.history_span()
    assert restored.epoch == 1
    assert last_ref is not None
    assert restored.is_alive(last_ref)
    assert np.array_equal(restored.resolve_frame(last_ref).frame, store.resolve_frame(last_ref).frame)

    # Mutating original after export must not affect snapshot.
    store.append_frame(_frame(250, (3, 3)), actor_id=0, episode_id=0, segment_id=0, step_id=8, prev_ref=last_ref)
    assert restored.total_inserted == 8

    # Tamper fixtures must fail loudly.
    bad_ver = deepcopy(saved)
    bad_ver["version"] = 99
    with pytest.raises(ValueError, match="version"):
        restored.load_state_dict(bad_ver)

    bad_spec = deepcopy(saved)
    bad_spec["spec"]["actions"] = 99
    with pytest.raises(ValueError, match="spec"):
        restored.load_state_dict(bad_spec)

    bad_cursor = deepcopy(saved)
    bad_cursor["state"]["write_cursor"] = 0
    with pytest.raises(ValueError, match="write_cursor"):
        restored.load_state_dict(bad_cursor)

    bad_reward = deepcopy(saved)
    bad_reward["state"]["reward"][0] = np.float32("nan")
    with pytest.raises(ValueError, match="reward"):
        restored.load_state_dict(bad_reward)

    bad_gen = deepcopy(saved)
    bad_gen["state"]["generation"][0] = -1
    with pytest.raises(ValueError, match="generation"):
        restored.load_state_dict(bad_gen)

    bad_gen_max = deepcopy(saved)
    bad_gen_max["state"]["generation"][0] = np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="generation"):
        restored.load_state_dict(bad_gen_max)

    bad_neg_counters = deepcopy(saved)
    bad_neg_counters["state"]["total_inserted"] = -5
    bad_neg_counters["state"]["total_evicted"] = -5
    with pytest.raises(ValueError, match="nonnegative int"):
        restored.load_state_dict(bad_neg_counters)

    bad_missing_key = deepcopy(saved)
    del bad_missing_key["state"]["dropped_state_snapshots"]
    with pytest.raises(ValueError, match="missing or unexpected keys"):
        restored.load_state_dict(bad_missing_key)

    bad_action = deepcopy(saved)
    bad_action["state"]["action"][0] = 99
    with pytest.raises(ValueError, match="action out of range"):
        restored.load_state_dict(bad_action)

    bad_vocab = deepcopy(saved)
    bad_vocab["state"]["source_vocab"] = ["dup", "dup"]
    with pytest.raises(ValueError, match="source_vocab"):
        restored.load_state_dict(bad_vocab)

    # Dense state pool requires state_pool_index[slot] == slot.
    dense_spec = FrameStoreSpec(capacity_frames=4, frame_shape=(2, 2), actions=2, cell="GRU", layers=1, hidden=2)
    dense = FrameStore(dense_spec)
    dr0, _ = dense.append_frame(_frame(1, (2, 2)), actor_id=0, episode_id=0, segment_id=0, step_id=0, observation_reset=True)
    dense.attach_transition(dr0, action=0, reward=0.0, boundary=_open_boundary(), pre_state=torch.zeros((1, 1, 2)))
    bad_dense = deepcopy(dense.state_dict())
    bad_dense["state"]["state_pool_index"][0] = 1
    with pytest.raises(ValueError, match="state_pool_index"):
        dense.load_state_dict(bad_dense)


def test_checkpoint_history_rejects_foreign_equal_counters_and_divergent_writes():
    spec = FrameStoreSpec(capacity_frames=4, frame_shape=(2, 2), actions=2)
    a, b = FrameStore(spec), FrameStore(spec)

    def insert(store, pixel):
        return store.append_frame(_frame(pixel, (2, 2)), actor_id=0, episode_id=0,
                                  segment_id=0, step_id=store.total_inserted)[0]

    old = insert(a, 10)
    saved = a.state_dict()
    insert(b, 20)
    a.load_state_dict(b.state_dict())
    with pytest.raises(StaleReferenceError):
        a.resolve_frame(old)
    a.load_state_dict(saved)
    assert a.is_alive(old)
    abandoned = insert(a, 30)
    a.load_state_dict(saved)
    insert(a, 40)
    assert not a.is_alive(abandoned)


def test_actor_scoped_history_counts_decisions_without_terminal_pixels():
    s = FrameStore(FrameStoreSpec(capacity_frames=6, frame_shape=(2, 2), actions=2))
    for actor in (0, 1):
        ref, _ = s.append_frame(_frame(1, (2, 2)), actor_id=actor, episode_id=0,
                                segment_id=0, step_id=0, observation_reset=True)
        s.attach_transition(ref, action=0, reward=0., boundary=_terminal_boundary(), terminal_obs_available=True)
        s.append_frame(_frame(2, (2, 2)), actor_id=actor, episode_id=0, segment_id=0,
                       step_id=1, prev_ref=ref, is_terminal_frame=True)
    span = s.history_span()
    assert (span["retained_episodes"], span["retained_decision_span"]) == (2, 2)


def test_direct_bootstrap_membership_is_explicit_before_any_write():
    store = FrameStore(FrameStoreSpec(
        capacity_frames=3, frame_shape=(2, 2), actions=2, bootstrap_heads=2,
        cell="GRU", hidden=2, state_pool_capacity=1,
    ))
    ref, _ = store.append_frame(_frame(1, (2, 2)), actor_id=0, episode_id=0,
                                segment_id=0, step_id=0, observation_reset=True)
    fields = dict(action=0, reward=1., boundary=_open_boundary(), behavior_source="greedy",
                  pre_state=torch.ones((1, 1, 2)))
    before = store.state_dict()["state"]
    with pytest.raises(ValueError, match="bootstrap_mask"):
        store.attach_transition(ref, **fields)
    for key, value in store.state_dict()["state"].items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, before[key])
        else:
            np.testing.assert_equal(value, before[key])

    # Explicit exclusion is a valid membership choice for a transition.
    empty = np.zeros(2, dtype=bool)
    assert store.attach_transition(ref, **fields, bootstrap_mask=empty)
    empty[:] = True
    assert store.resolve_frame(ref).bootstrap_mask.tolist() == [False, False]
