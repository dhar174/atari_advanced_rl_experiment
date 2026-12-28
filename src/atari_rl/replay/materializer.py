"""Lazy frame-stack and recurrent sequence batch materialization with bounded staging."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import threading
from typing import ClassVar, Literal

import numpy as np
import torch
from torch import Tensor

from ..models.state import State, merge_lanes, state_parts
from ..recurrent_replay import BehaviorProvenance, ReplayWindow
from ..recurrent_replay_store import SampledSequence
from .frame_store import FrameStore
from .legacy import _cpu_tensor
from .refs import OverwriteRaceError, SequenceStartRef, StaleReferenceError
from .sequence_index import SequenceIndex

StackPadMode = Literal["zero", "repeat_first"]


class StagingPool:
    """Thread-safe bounded reusable host staging pool for uint8 observation batches.

    Limits concurrent in-flight buffers to ``max_inflight_batches``, tracks
    issued buffer identities to reject double-release or foreign tensors, and
    supports optional CUDA page-locked memory (falling back on CPU hosts).
    """

    def __init__(
        self,
        *,
        batch_shape: tuple[int, int, int, int, int],
        max_inflight_batches: int = 2,
        max_batch_size: int | None = None,
        pin_memory: bool = False,
    ):
        if (type(batch_shape) is not tuple or len(batch_shape) != 5
                or any(type(d) is not int or d < 1 for d in batch_shape)):
            raise ValueError("batch_shape must be a 5-tuple of positive ints (B, T_obs, C, H, W)")
        if type(max_inflight_batches) is not int or max_inflight_batches < 1:
            raise ValueError("max_inflight_batches must be a positive integer")
        if type(pin_memory) is not bool:
            raise ValueError("pin_memory must be boolean")

        self._lock = threading.Lock()
        self._shape = batch_shape
        self._max_batch_size = batch_shape[0] if max_batch_size is None else max_batch_size
        if type(self._max_batch_size) is not int or self._max_batch_size < batch_shape[0]:
            raise ValueError("max_batch_size must cover batch_shape")
        self._max_inflight = max_inflight_batches
        self._pin_requested = pin_memory
        self._pin_active = pin_memory and torch.cuda.is_available()
        self._buffers: dict[tuple[int, int, int, int, int], list[Tensor]] = {}
        self._inflight_ids: dict[int, Tensor] = {}
        self._allocated_count = 0
        self._total_allocated_bytes = 0

    @property
    def max_inflight_batches(self) -> int:
        return self._max_inflight

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    @property
    def inflight_count(self) -> int:
        with self._lock:
            return len(self._inflight_ids)

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._total_allocated_bytes

    @property
    def pin_memory_requested(self) -> bool:
        return self._pin_requested

    @property
    def pin_memory_active(self) -> bool:
        return self._pin_active

    def _allocate_tensor(self, shape: tuple[int, int, int, int, int]) -> Tensor:
        kwargs = {"dtype": torch.uint8, "device": "cpu"}
        if self._pin_active:
            kwargs["pin_memory"] = True
        tensor = torch.empty(shape, **kwargs)
        self._total_allocated_bytes += int(tensor.numel() * tensor.element_size())
        self._allocated_count += 1
        return tensor

    def acquire(self, shape: tuple[int, int, int, int, int] | None = None) -> Tensor:
        target = self._shape if shape is None else shape
        if (type(target) is not tuple or len(target) != 5
                or any(type(d) is not int or d < 1 for d in target)):
            raise ValueError("staging shape must be (B, T_obs, C, H, W)")
        if target[0] > self._max_batch_size or target[1:] != self._shape[1:]:
            raise ValueError("shape exceeds max_batch_size or differs from staging layout")
        with self._lock:
            if len(self._inflight_ids) >= self._max_inflight:
                raise RuntimeError(
                    f"staging pool exhausted: {len(self._inflight_ids)}/{self._max_inflight} batches in flight"
                )
            bucket = self._buffers.get(target)
            if bucket:
                tensor = bucket.pop()
                if not bucket:
                    del self._buffers[target]
            elif self._allocated_count < self._max_inflight:
                tensor = self._allocate_tensor(target)
            else:
                # Replace an idle buffer of a different shape rather than growing unboundedly.
                for key, idle in list(self._buffers.items()):
                    if idle:
                        victim = idle.pop()
                        if not idle:
                            del self._buffers[key]
                        self._total_allocated_bytes -= int(victim.numel() * victim.element_size())
                        self._allocated_count -= 1
                        break
                tensor = self._allocate_tensor(target)
            self._inflight_ids[id(tensor)] = tensor
            return tensor

    def release(self, tensor: Tensor) -> None:
        with self._lock:
            issued = self._inflight_ids.pop(id(tensor), None)
            if issued is None or issued is not tensor:
                raise RuntimeError("staging pool release for unknown or already-released buffer")
            shape = tuple(tensor.shape)
            self._buffers.setdefault(shape, []).append(tensor)

    @contextmanager
    def lease(self, shape: tuple[int, int, int, int, int] | None = None):
        buffer = self.acquire(shape)
        try:
            yield buffer
        finally:
            self.release(buffer)

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "staging_pool_bytes": self._total_allocated_bytes,
                "staging_inflight_batches": len(self._inflight_ids),
                "staging_max_inflight_batches": self._max_inflight,
                "pin_memory_requested": self._pin_requested,
                "pin_memory_active": self._pin_active,
            }


@dataclass(frozen=True, kw_only=True)
class FrameReplayBatch:
    """Materialized batch satisfying R06 Batch, R07 readout, R08 chronology, and R11/R14 hooks."""

    VERSION: ClassVar[int] = 1
    window: ReplayWindow
    sequences: tuple[SampledSequence, ...]
    start_refs: tuple[SequenceStartRef, ...]
    pre_state: State | None
    pre_state_policy_versions: Tensor
    behavior_noise_refs: Tensor
    bootstrap_mask: Tensor | None
    sample_ids: Tensor
    sampling_probabilities: Tensor
    importance_weights: Tensor
    observations: Tensor
    actions: Tensor
    rewards: Tensor
    observation_valid: Tensor
    reset: Tensor
    burn_in: Tensor
    lookahead_valid: Tensor
    transition_valid: Tensor
    learning_mask: Tensor
    terminated: Tensor
    truncated: Tensor
    life_lost: Tensor
    segment_end: Tensor
    autoreset: Tensor
    episode_reset: Tensor

    @property
    def burn_in_mask(self) -> Tensor:
        return self.burn_in[:, :-1]

    def validate(self) -> None:
        b = len(self.sequences)
        if b < 1 or len(self.start_refs) != b:
            raise ValueError("expected matching nonempty sequences and start_refs")
        t = self.window.transitions
        burn_width = self.window.burn_in
        learn_width = self.window.learning
        if (not _cpu_tensor(self.observations) or self.observations.dtype != torch.uint8
                or self.observations.ndim != 5 or self.observations.shape[:2] != (b, t + 1)
                or 0 in self.observations.shape):
            raise ValueError("observations must be nonempty CPU uint8 [B, T+1, C, H, W]")
        for name, dtype in (
            ("actions", torch.long),
            ("rewards", torch.float32),
            ("behavior_noise_refs", torch.long),
            ("transition_valid", torch.bool),
            ("learning_mask", torch.bool),
            ("terminated", torch.bool),
            ("truncated", torch.bool),
            ("life_lost", torch.bool),
            ("segment_end", torch.bool),
            ("autoreset", torch.bool),
            ("episode_reset", torch.bool),
        ):
            tensor = getattr(self, name)
            if not _cpu_tensor(tensor) or tensor.dtype != dtype or tensor.shape != (b, t):
                raise ValueError(f"{name} must be CPU {dtype} [{b}, {t}]")
        if not torch.isfinite(self.rewards).all():
            raise ValueError("rewards must be finite")
        if (self.actions[self.transition_valid] < 0).any():
            raise ValueError("real actions must be nonnegative")
        if (self.behavior_noise_refs < -1).any():
            raise ValueError("behavior_noise_refs must be >= -1")
        if (self.behavior_noise_refs[~self.transition_valid] != -1).any():
            raise ValueError("invalid transition slots must have behavior_noise_ref == -1")
        for name in ("observation_valid", "reset", "burn_in", "lookahead_valid"):
            tensor = getattr(self, name)
            if not _cpu_tensor(tensor) or tensor.dtype != torch.bool or tensor.shape != (b, t + 1):
                raise ValueError(f"{name} must be CPU bool [{b}, {t + 1}]")
        for name, dtype in (
            ("sample_ids", torch.long),
            ("pre_state_policy_versions", torch.long),
            ("sampling_probabilities", torch.float32),
            ("importance_weights", torch.float32),
        ):
            tensor = getattr(self, name)
            if not _cpu_tensor(tensor) or tensor.dtype != dtype or tensor.shape != (b,):
                raise ValueError(f"{name} must be CPU {dtype} [{b}]")
        if (self.pre_state_policy_versions < -1).any():
            raise ValueError("pre_state_policy_versions must be >= -1")
        if (not torch.isfinite(self.sampling_probabilities).all()
                or (self.sampling_probabilities <= 0).any()):
            raise ValueError("sampling_probabilities must be finite and positive")
        if (not torch.isfinite(self.importance_weights).all()
                or (self.importance_weights <= 0).any()):
            raise ValueError("importance_weights must be finite and positive")
        if self.bootstrap_mask is not None:
            if (not _cpu_tensor(self.bootstrap_mask) or self.bootstrap_mask.dtype != torch.bool
                    or self.bootstrap_mask.ndim != 3
                    or self.bootstrap_mask.shape[:2] != (b, learn_width)
                    or self.bootstrap_mask.shape[2] < 1):
                raise ValueError("bootstrap_mask must be nonempty CPU bool [B, U, K]")
            if (self.bootstrap_mask & ~self.learning_mask[:, burn_width:burn_width + learn_width].unsqueeze(-1)).any():
                raise ValueError("bootstrap_mask cannot be True outside learning_mask")
        if self.pre_state is not None:
            parts = state_parts(self.pre_state, batch_size=b, device=torch.device("cpu"), name="batch pre_state")
            if any(not torch.isfinite(part).all() for part in parts):
                raise ValueError("batch pre_state must be finite")
        elif (self.pre_state_policy_versions != -1).any():
            raise ValueError("pre_state_policy_versions require pre_state")

        obs_slots = torch.arange(t + 1, device="cpu")
        for lane in range(b):
            meta = self.sequences[lane]
            ref = self.start_refs[lane]
            if not isinstance(meta, SampledSequence) or not isinstance(ref, SequenceStartRef):
                raise ValueError("invalid sequence metadata or start_ref")
            if (int(self.sample_ids[lane]) != meta.sequence_id
                    or meta.sequence_id != ref.sequence_id
                    or meta.actor_id < 0 or meta.episode_id < 0
                    or meta.segment_id < 0 or meta.start_step_id < 0):
                raise ValueError("inconsistent sequence metadata identity")
            positions, = self.transition_valid[lane].nonzero(as_tuple=True)
            if (not positions.numel() or int(positions[0]) > burn_width or int(positions[-1]) < burn_width
                    or int(positions[-1] - positions[0] + 1) != int(positions.numel())):
                raise ValueError("real transitions must be contiguous and cover the first learning slot")
            start, end = int(positions[0]), int(positions[-1])
            available = (obs_slots >= start) & (obs_slots <= end + int(self.observation_valid[lane, end + 1]))
            if (not torch.equal(self.observation_valid[lane], available)
                    or (not self.observation_valid[lane, end + 1] and not self.segment_end[lane, end])):
                raise ValueError("observations must align with transitions and their available successor")
            if (not torch.equal(self.burn_in[lane], available & (obs_slots < burn_width))
                    or not torch.equal(self.lookahead_valid[lane], available & (obs_slots > burn_width))
                    or not torch.equal(
                        self.learning_mask[lane],
                        self.transition_valid[lane] & (obs_slots[:-1] >= burn_width)
                        & (obs_slots[:-1] < burn_width + learn_width),
                    )):
                raise ValueError("invalid burn-in, learning or lookahead mask")
            if (self.reset[lane] & (obs_slots != start)).any() or (self.segment_end[lane] & (obs_slots[:-1] != end)).any():
                raise ValueError("a replay row cannot cross a segment reset or end")
            if (any((getattr(self, flag)[lane] & ~self.transition_valid[lane]).any()
                    for flag in ("terminated", "truncated", "life_lost", "segment_end", "autoreset", "episode_reset"))
                    or not torch.equal(self.autoreset[lane], self.segment_end[lane])
                    or ((self.terminated[lane] | self.truncated[lane]) & ~self.episode_reset[lane]).any()
                    or (self.episode_reset[lane] & ~self.autoreset[lane]).any()
                    or (self.segment_end[lane] & ~(self.terminated[lane] | self.truncated[lane] | self.life_lost[lane])).any()):
                raise ValueError("invalid transition boundary flags")
            if (type(meta.behavior) is not tuple or len(meta.behavior) != int(positions.numel())
                    or any(not isinstance(entry, BehaviorProvenance) for entry in meta.behavior)):
                raise ValueError("one behavior entry is required per real transition")


class SequenceMaterializer:
    """Reconstruct lazy uint8 frame stacks and R07-aligned windows with race safety."""

    def __init__(
        self,
        store: FrameStore,
        index: SequenceIndex,
        *,
        stack_pad_mode: StackPadMode = "zero",
        staging_pool: StagingPool | None = None,
        before_revalidate: Callable[[], None] | None = None,
    ):
        if stack_pad_mode not in ("zero", "repeat_first"):
            raise ValueError("stack_pad_mode must be 'zero' or 'repeat_first'")
        if index.store is not store:
            raise ValueError("SequenceIndex must reference the same FrameStore")
        self._store = store
        self._index = index
        self._stack_pad_mode: StackPadMode = stack_pad_mode
        self._staging_pool = staging_pool
        self._before_revalidate = before_revalidate

    @property
    def stack_pad_mode(self) -> StackPadMode:
        return self._stack_pad_mode

    def _build_stack_indices_unlocked(
        self, obs_slot: int, touched: dict[int, tuple[int, int]],
    ) -> tuple[list[int], list[bool]]:
        """Return chronological channel slots [oldest .. newest] and zero-pad flags."""
        s = self._store
        c = self._index.stack_size
        same_segment = self._index.stack_boundary == "segment"
        slots = [0] * c
        zero_pad = [False] * c
        cur = obs_slot
        boundary_slot = obs_slot
        hit_boundary = False

        for ch in range(c - 1, -1, -1):
            if hit_boundary:
                if self._stack_pad_mode == "repeat_first":
                    slots[ch] = boundary_slot
                else:
                    slots[ch] = 0
                    zero_pad[ch] = True
                continue

            if not s._occupied[cur]:
                raise StaleReferenceError(f"stack frame slot {cur} is not occupied")
            touched[cur] = (int(s._generation[cur]), int(s._frame_id[cur]))
            slots[ch] = cur
            boundary_slot = cur
            if ch == 0:
                break

            raw_prev = int(s._prev_slot[cur])
            if raw_prev < 0:
                if not s._observation_reset[cur]:
                    raise StaleReferenceError(f"missing stack predecessor before slot {cur}")
                hit_boundary = True
                continue
            if same_segment and s._observation_reset[cur]:
                hit_boundary = True
                continue
            prev = self._index._prev_if_alive_unlocked(cur, require_same_segment=same_segment)
            if prev is None:
                if same_segment and s._observation_reset[cur] and s._check_alive_tuple_unlocked(
                    raw_prev, int(s._prev_gen[cur]), int(s._prev_frame_id[cur])
                ) and s._episode_id[raw_prev] == s._episode_id[cur] and s._segment_id[raw_prev] != s._segment_id[cur]:
                    hit_boundary = True
                    continue
                raise StaleReferenceError(f"overwritten stack predecessor for slot {cur}")
            if s._is_terminal_frame[prev]:
                raise StaleReferenceError(f"stack crossed terminal frame {prev}")
            cur = prev

        return slots, zero_pad

    def materialize(
        self,
        start_refs: Sequence[SequenceStartRef],
        *,
        sampling_probabilities: Sequence[float] | None = None,
        importance_weights: Sequence[float] | None = None,
        staging_buffer: Tensor | None = None,
        own_observations: bool = True,
    ) -> FrameReplayBatch:
        """Materialize ``start_refs`` into a validated ``FrameReplayBatch``.

        Frame references and ``store.epoch`` are snapshotted under
        ``store.lock``, pixels are gathered outside the lock into a bounded
        staging buffer, and every touched ``(slot, generation, frame_id)`` plus
        ``store.epoch`` are revalidated before return.
        """
        pool = self._staging_pool
        limit = pool.max_batch_size if pool is not None else self._store.capacity_frames
        if not 1 <= len(start_refs) <= limit:
            raise ValueError("expected nonempty starts within max_batch_size")
        refs = tuple(start_refs)
        b = len(refs)
        if not 1 <= b <= limit:
            raise ValueError("invalid number of starts for max_batch_size")
        for values in (sampling_probabilities, importance_weights):
            if values is not None and len(values) != b:
                raise ValueError("sampling metadata must have shape [B]")
        shape = (b, self._index.window.transitions + 1, self._index.stack_size, *self._store.spec.frame_shape)
        leased = pool is not None and staging_buffer is None
        buf = staging_buffer
        if buf is None:
            buf = pool.acquire(shape) if pool is not None else torch.empty(shape, dtype=torch.uint8, device="cpu")
        elif tuple(buf.shape) != shape or buf.dtype != torch.uint8 or buf.device.type != "cpu":
            raise ValueError(f"staging_buffer must be CPU uint8 with shape {shape}")

        # Reserve the lease before allocating metadata and scratch space.
        transfer = False
        try:
            batch = self._assemble(refs, sampling_probabilities, importance_weights, buf,
                                   clone=leased and own_observations)
            transfer = not own_observations
            return batch
        finally:
            if leased and not transfer:
                assert pool is not None
                pool.release(buf)

    def _assemble(
        self, refs: tuple[SequenceStartRef, ...], sampling_probabilities: Sequence[float] | None,
        importance_weights: Sequence[float] | None, buf: Tensor, *, clone: bool,
    ) -> FrameReplayBatch:
        b = len(refs)
        s = self._store
        w = self._index.window
        t = w.transitions
        t_obs = t + 1
        c = self._index.stack_size
        heads = s.spec.bootstrap_heads

        probs_np = (
            np.full(b, 1.0, dtype=np.float32) if sampling_probabilities is None
            else np.array(sampling_probabilities, dtype=np.float32, copy=True)
        )
        weights_np = (
            np.full(b, 1.0, dtype=np.float32) if importance_weights is None
            else np.array(importance_weights, dtype=np.float32, copy=True)
        )
        if probs_np.shape != (b,) or weights_np.shape != (b,):
            raise ValueError("sampling_probabilities and importance_weights must have shape [B]")
        if not np.isfinite(probs_np).all() or (probs_np <= 0).any():
            raise ValueError("sampling_probabilities must be finite and positive")
        if not np.isfinite(weights_np).all() or (weights_np <= 0).any():
            raise ValueError("importance_weights must be finite and positive")

        stack_slots = np.zeros((b, t_obs, c), dtype=np.intp)
        pad_mask = np.ones((b, t_obs, c), dtype=bool)

        actions = np.zeros((b, t), dtype=np.int64)
        rewards = np.zeros((b, t), dtype=np.float32)
        obs_valid = np.zeros((b, t_obs), dtype=bool)
        reset = np.zeros((b, t_obs), dtype=bool)
        burn_in = np.zeros((b, t_obs), dtype=bool)
        lookahead_valid = np.zeros((b, t_obs), dtype=bool)
        trans_valid = np.zeros((b, t), dtype=bool)
        learning_mask = np.zeros((b, t), dtype=bool)
        terminated = np.zeros((b, t), dtype=bool)
        truncated = np.zeros((b, t), dtype=bool)
        life_lost = np.zeros((b, t), dtype=bool)
        segment_end = np.zeros((b, t), dtype=bool)
        autoreset = np.zeros((b, t), dtype=bool)
        episode_reset = np.zeros((b, t), dtype=bool)

        sample_ids = np.zeros(b, dtype=np.int64)
        state_versions = np.full(b, -1, dtype=np.int64)
        behavior_noise_refs = np.full((b, t), -1, dtype=np.int64)
        bmask = np.zeros((b, w.learning, heads), dtype=bool) if heads is not None else None

        touched: dict[int, tuple[int, int]] = {}
        sequences: list[SampledSequence] = []
        pre_states: list[State] = []

        # Step 1: validate and snapshot topology + tiny metadata under lock.
        with s.lock:
            snapshot_epoch = s._epoch
            for lane, ref in enumerate(refs):
                plan = self._index.validate_start(ref)
                sample_ids[lane] = plan.sequence_id
                start_pos = w.burn_in - plan.context
                first_slot = plan.first_obs_ref.slot

                # Collect transition slots in chronological order.
                t_slots: list[int] = []
                cur = first_slot
                for idx in range(plan.transition_count):
                    if not s._occupied[cur] or not s._has_transition[cur]:
                        raise StaleReferenceError(f"missing transition at slot {cur}")
                    touched[cur] = (int(s._generation[cur]), int(s._frame_id[cur]))
                    t_slots.append(cur)
                    if idx < plan.transition_count - 1:
                        nxt = self._index._next_if_alive_unlocked(cur, require_same_segment=True)
                        if nxt is None:
                            raise StaleReferenceError(f"broken forward chain after slot {cur}")
                        cur = nxt

                obs_slots = list(t_slots)
                if plan.observation_count == plan.transition_count + 1:
                    last_t = t_slots[-1]
                    if plan.has_terminal_obs:
                        nxt = self._index._terminal_if_alive_unlocked(last_t)
                    else:
                        nxt = self._index._next_if_alive_unlocked(last_t, require_same_segment=True)
                    if nxt is None:
                        raise StaleReferenceError(f"missing successor observation after slot {last_t}")
                    touched[nxt] = (int(s._generation[nxt]), int(s._frame_id[nxt]))
                    obs_slots.append(nxt)

                for rel_idx, o_slot in enumerate(obs_slots):
                    pos = start_pos + rel_idx
                    ch_slots, ch_pad = self._build_stack_indices_unlocked(o_slot, touched)
                    stack_slots[lane, pos] = ch_slots
                    pad_mask[lane, pos] = ch_pad
                    obs_valid[lane, pos] = True
                    if rel_idx == 0:
                        reset[lane, pos] = bool(s._observation_reset[o_slot])
                    burn_in[lane, pos] = pos < w.burn_in
                    lookahead_valid[lane, pos] = pos > w.burn_in

                behavior_entries: list[BehaviorProvenance] = []
                for rel_idx, t_slot in enumerate(t_slots):
                    pos = start_pos + rel_idx
                    trans_valid[lane, pos] = True
                    actions[lane, pos] = s._action[t_slot]
                    rewards[lane, pos] = s._reward[t_slot]
                    terminated[lane, pos] = s._terminated[t_slot]
                    truncated[lane, pos] = s._truncated[t_slot]
                    life_lost[lane, pos] = s._life_lost[t_slot]
                    segment_end[lane, pos] = s._segment_end[t_slot]
                    autoreset[lane, pos] = s._autoreset[t_slot]
                    episode_reset[lane, pos] = s._episode_reset[t_slot]
                    behavior_noise_refs[lane, pos] = s._behavior_noise_ref[t_slot]
                    if w.burn_in <= pos < w.burn_in + w.learning:
                        learning_mask[lane, pos] = True
                        if bmask is not None and s._bootstrap_mask is not None:
                            bmask[lane, pos - w.burn_in] = s._bootstrap_mask[t_slot]

                    src_id = int(s._behavior_source_id[t_slot])
                    head_id = int(s._behavior_head[t_slot])
                    pol_ver = int(s._behavior_policy_version[t_slot])
                    behavior_entries.append(BehaviorProvenance(
                        source=s._source_vocab[src_id] if src_id >= 0 else None,
                        head=head_id if head_id >= 0 else None,
                        policy_version=pol_ver if pol_ver >= 0 else None,
                    ))

                sequences.append(SampledSequence(
                    sequence_id=plan.sequence_id,
                    actor_id=int(s._actor_id[first_slot]),
                    episode_id=int(s._episode_id[first_slot]),
                    segment_id=int(s._segment_id[first_slot]),
                    start_step_id=int(s._step_id[first_slot]),
                    behavior=tuple(behavior_entries),
                ))

                if s.spec.states_enabled:
                    if s._has_state[first_slot]:
                        pre_states.append(s.read_pre_state(first_slot))
                        state_versions[lane] = int(s._state_policy_version[first_slot])
                    elif s._observation_reset[first_slot]:
                        dtype = getattr(torch, s.spec.state_dtype)
                        z = torch.zeros((s.spec.layers, 1, s.spec.hidden), dtype=dtype, device="cpu")
                        pre_states.append((z, z.clone()) if s.spec.cell == "LSTM" else z)
                        state_versions[lane] = -1
                    else:
                        raise StaleReferenceError(f"mid-segment start slot {first_slot} missing pre_state")

        # Gather outside the lock and revalidate all touched frames.
        obs_np = buf.numpy()
        # Slots come from validated live links. Write directly into staging
        # without constructing a second batch of advanced-indexed pixels.
        np.take(s._frames, stack_slots, axis=0, out=obs_np, mode="clip")
        obs_np[pad_mask] = 0

        # Step 3: deterministic race-injection hook for tests.
        if self._before_revalidate is not None:
            self._before_revalidate()

        # Step 4: revalidate store epoch and every touched slot generation before publishing.
        with s.lock:
            if s._epoch != snapshot_epoch:
                raise OverwriteRaceError("frame store restored concurrently during materialization")
            for slot, (expected_gen, expected_fid) in touched.items():
                if not s._check_alive_tuple_unlocked(slot, expected_gen, expected_fid):
                    raise OverwriteRaceError(
                        f"concurrent overwrite detected at slot {slot} "
                        f"(expected gen={expected_gen}, fid={expected_fid})"
                    )

        observations = buf.clone() if clone else buf
        merged_state = merge_lanes(pre_states) if pre_states else None
        batch = FrameReplayBatch(
            window=w,
            sequences=tuple(sequences),
            start_refs=refs,
            pre_state=merged_state,
            pre_state_policy_versions=torch.from_numpy(state_versions),
            behavior_noise_refs=torch.from_numpy(behavior_noise_refs),
            bootstrap_mask=torch.from_numpy(bmask) if bmask is not None else None,
            sample_ids=torch.from_numpy(sample_ids),
            sampling_probabilities=torch.from_numpy(probs_np),
            importance_weights=torch.from_numpy(weights_np),
            observations=observations,
            actions=torch.from_numpy(actions),
            rewards=torch.from_numpy(rewards),
            observation_valid=torch.from_numpy(obs_valid),
            reset=torch.from_numpy(reset),
            burn_in=torch.from_numpy(burn_in),
            lookahead_valid=torch.from_numpy(lookahead_valid),
            transition_valid=torch.from_numpy(trans_valid),
            learning_mask=torch.from_numpy(learning_mask),
            terminated=torch.from_numpy(terminated),
            truncated=torch.from_numpy(truncated),
            life_lost=torch.from_numpy(life_lost),
            segment_end=torch.from_numpy(segment_end),
            autoreset=torch.from_numpy(autoreset),
            episode_reset=torch.from_numpy(episode_reset),
        )
        batch.validate()
        return batch
