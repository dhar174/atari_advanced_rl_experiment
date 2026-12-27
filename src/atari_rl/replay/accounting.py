"""Replay backing storage and configured sample assembly cost estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from .frame_store import CAPACITY_UNIT

if TYPE_CHECKING:
    from .frame_replay import FrameReplayStore


def estimate_frame_store_bytes(
    capacity_frames: int,
    frame_shape: tuple[int, int] = (84, 84),
) -> int:
    """Analytical raw uint8 image bytes for a unique-frame ring."""
    if type(capacity_frames) is not int or capacity_frames < 1:
        raise ValueError("capacity_frames must be a positive integer")
    if (type(frame_shape) is not tuple or len(frame_shape) != 2
            or any(type(d) is not int or d < 1 for d in frame_shape)):
        raise ValueError("frame_shape must be a 2-tuple of positive integers")
    return capacity_frames * frame_shape[0] * frame_shape[1]


def estimate_materialized_sequence_bytes(
    num_sequences: int,
    sequence_obs_len: int = 121,
    stack_size: int = 4,
    frame_shape: tuple[int, int] = (84, 84),
) -> int:
    """Analytical raw uint8 observation bytes for materialized sequence storage."""
    for name, value in (
        ("num_sequences", num_sequences),
        ("sequence_obs_len", sequence_obs_len),
        ("stack_size", stack_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (type(frame_shape) is not tuple or len(frame_shape) != 2
            or any(type(d) is not int or d < 1 for d in frame_shape)):
        raise ValueError("frame_shape must be a 2-tuple of positive integers")
    return num_sequences * sequence_obs_len * stack_size * frame_shape[0] * frame_shape[1]


@dataclass(frozen=True, kw_only=True)
class FrameReplayMemoryReport:
    """Structured separation of durable replay storage and ephemeral staging memory.

    ``index_bytes`` measures backing bytes for NumPy ``SequenceIndex`` arrays
    (excluding Python heap objects such as ``_plans``, ``_reasons``, and lane
    cursor dicts).
    """

    capacity_unit: str
    capacity_frames_or_transitions: int
    current_frames_or_transitions: int
    valid_sequence_starts: int
    raw_frame_bytes: int
    transition_metadata_bytes: int
    index_bytes: int
    recurrent_state_bytes: int
    bootstrap_behavior_metadata_bytes: int
    priority_bytes: int
    total_replay_bytes: int
    staging_pool_bytes: int
    max_batch_size: int
    staging_capacity_bytes: int
    owned_observation_bytes: int
    sample_metadata_bytes: int
    assembly_scratch_bytes: int
    sampler_permutation_bytes: int
    staging_inflight_batches: int
    staging_max_inflight_batches: int
    pin_memory_requested: bool
    pin_memory_active: bool
    feature_cache_bytes: int
    write_cursor: int
    total_inserted: int
    evicted_frames: int
    oldest_retained_id: int | None
    newest_retained_id: int | None
    retained_decisions: int
    retained_episodes: int
    retained_decision_span: int
    state_snapshot_stride: int
    state_pool_capacity: int
    state_pool_used: int

    def to_dict(self) -> dict[str, int | str | bool | None]:
        return asdict(self)


def build_memory_report(replay: FrameReplayStore) -> FrameReplayMemoryReport:
    """Measure backing arrays and estimate major temporary buffers at max_batch_size.

    Per-sample estimates exclude Python objects, allocator overhead, validation
    temporaries, and any batches kept alive by a caller after sampling.
    """
    spec = replay.spec
    b, t, c = spec.max_batch_size, spec.window.transitions, spec.stack_size
    pixels = estimate_materialized_sequence_bytes(b, t + 1, c, spec.frame_shape)
    # Per transition: action, reward, noise ID and eight masks. Four
    # observation masks plus two int64 IDs and two float32 scalars per row.
    metadata = b * (28 * t + 4 * (t + 1) + 24 + spec.window.learning * (spec.bootstrap_heads or 0))
    state_bytes = 0
    if spec.cell is not None:
        element = torch.empty((), device="cpu", dtype=getattr(torch, spec.state_dtype)).element_size()
        state_bytes = b * spec.layers * spec.hidden * element * (2 if spec.cell == "LSTM" else 1)
    # Slot map, padding bitmap and individual state copies before merge_lanes.
    scratch = b * (t + 1) * c * (np.dtype(np.intp).itemsize + 1) + state_bytes
    store = replay.store
    index = replay.index
    with store.lock:
        staging = replay.staging_pool.stats()
        breakdown = store.storage_bytes_breakdown()
        span = store.history_span()
        idx_bytes = index.index_bytes()
        priority_bytes = 0  # Reserved for R14 SumTree/MinTree priority indexing.

        total_durable = (
            breakdown["raw_frame_bytes"]
            + breakdown["transition_metadata_bytes"]
            + idx_bytes
            + breakdown["recurrent_state_bytes"]
            + breakdown["bootstrap_behavior_metadata_bytes"]
            + priority_bytes
        )
        return FrameReplayMemoryReport(
            capacity_unit=CAPACITY_UNIT,
            capacity_frames_or_transitions=store.capacity_frames,
            current_frames_or_transitions=span["occupied_frames"] or 0,
            valid_sequence_starts=index.valid_start_count,
            raw_frame_bytes=breakdown["raw_frame_bytes"],
            transition_metadata_bytes=breakdown["transition_metadata_bytes"],
            index_bytes=idx_bytes,
            recurrent_state_bytes=breakdown["recurrent_state_bytes"],
            bootstrap_behavior_metadata_bytes=breakdown["bootstrap_behavior_metadata_bytes"],
            priority_bytes=priority_bytes,
            total_replay_bytes=total_durable,
            staging_pool_bytes=int(staging["staging_pool_bytes"]),
            max_batch_size=b,
            staging_capacity_bytes=spec.max_inflight_batches * pixels,
            owned_observation_bytes=pixels,
            sample_metadata_bytes=metadata + state_bytes,
            assembly_scratch_bytes=scratch,
            sampler_permutation_bytes=8 * index.valid_start_count,
            staging_inflight_batches=int(staging["staging_inflight_batches"]),
            staging_max_inflight_batches=int(staging["staging_max_inflight_batches"]),
            pin_memory_requested=bool(staging["pin_memory_requested"]),
            pin_memory_active=bool(staging["pin_memory_active"]),
            feature_cache_bytes=0,  # Baseline R12 maintains no unversioned permanent feature cache.
            write_cursor=store.write_cursor,
            total_inserted=store.total_inserted,
            evicted_frames=store.total_evicted,
            oldest_retained_id=span["oldest_retained_frame_id"],
            newest_retained_id=span["newest_retained_frame_id"],
            retained_decisions=span["retained_decisions"] or 0,
            retained_episodes=span["retained_episodes"] or 0,
            retained_decision_span=span["retained_decision_span"] or 0,
            state_snapshot_stride=store.spec.state_snapshot_stride,
            state_pool_capacity=store.state_pool_capacity,
            state_pool_used=store.state_pool_used,
        )


def build_storage_report(replay: FrameReplayStore) -> dict[str, int | str | bool | None]:
    """Schema compatible with ``atari_rl.resources.replay_storage``."""
    report = build_memory_report(replay)
    metadata_bytes = (
        report.transition_metadata_bytes
        + report.index_bytes
        + report.bootstrap_behavior_metadata_bytes
    )
    return {
        "status": "measured",
        "unit": report.capacity_unit,
        "capacity_frames": report.capacity_frames_or_transitions,
        "occupied_slots": report.current_frames_or_transitions,
        "observation_layout": "frame_addressed_uint8_ring",
        "observation_bytes": report.raw_frame_bytes,
        "metadata_bytes": metadata_bytes,
        "total_bytes": report.total_replay_bytes,
        "unique_frames": report.current_frames_or_transitions,
        "sequence_starts": report.valid_sequence_starts,
        "hidden_state_bytes": report.recurrent_state_bytes,
        "priority_index_bytes": report.priority_bytes,
        "staging_bytes": report.staging_pool_bytes,
        "max_batch_size": report.max_batch_size,
        "staging_capacity_bytes": report.staging_capacity_bytes,
        "owned_observation_bytes": report.owned_observation_bytes,
        "sample_metadata_bytes": report.sample_metadata_bytes,
        "assembly_scratch_bytes": report.assembly_scratch_bytes,
        "sampler_permutation_bytes": report.sampler_permutation_bytes,
        "staging_inflight_batches": report.staging_inflight_batches,
        "staging_max_inflight_batches": report.staging_max_inflight_batches,
        "pin_memory_requested": report.pin_memory_requested,
        "pin_memory_active": report.pin_memory_active,
        "feature_cache_bytes": report.feature_cache_bytes,
        "retained_decisions": report.retained_decisions,
        "retained_episodes": report.retained_episodes,
        "retained_decision_span": report.retained_decision_span,
        "oldest_retained_id": report.oldest_retained_id,
        "newest_retained_id": report.newest_retained_id,
        "write_cursor": report.write_cursor,
        "total_inserted": report.total_inserted,
        "evicted_frames": report.evicted_frames,
    }
