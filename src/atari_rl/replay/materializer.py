"""Lazy frame-stack and recurrent sequence batch materialization with bounded staging."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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
    """Bounded reusable host staging pool for uint8 observation batches.

    Limits concurrent in-flight buffers to ``max_inflight_batches`` and supports
    optional CUDA page-locked memory (falling back transparently on CPU hosts).
    """

    def __init__(
        self,
        *,
        batch_shape: tuple[int, int, int, int, int],
        max_inflight_batches: int = 2,
        pin_memory: bool = False,
    ):
        if (type(batch_shape) is not tuple or len(batch_shape) != 5
                or any(type(d) is not int or d < 1 for d in batch_shape)):
            raise ValueError("batch_shape must be a 5-tuple of positive ints (B, T_obs, C, H, W)")
        if type(max_inflight_batches) is not int or max_inflight_batches < 1:
            raise ValueError("max_inflight_batches must be a positive integer")
        if type(pin_memory) is not bool:
            raise ValueError("pin_memory must be boolean")

        self._shape = batch_shape
        self._max_inflight = max_inflight_batches
        self._pin_requested = pin_memory
        self._pin_active = pin_memory and torch.cuda.is_available()
        self._buffers: dict[tuple[int, int, int, int, int], list[Tensor]] = {}
        self._allocated_count = 0
        self._inflight = 0
        self._total_allocated_bytes = 0

    @property
    def max_inflight_batches(self) -> int:
        return self._max_inflight

    @property
    def inflight_count(self) -> int:
        return self._inflight

    @property
    def allocated_bytes(self) -> int:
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
        if self._inflight >= self._max_inflight:
            raise RuntimeError(
                f"staging pool exhausted: {self._inflight}/{self._max_inflight} batches in flight"
            )
        bucket = self._buffers.setdefault(target, [])
        if bucket:
            tensor = bucket.pop()
        elif self._allocated_count < self._max_inflight:
            tensor = self._allocate_tensor(target)
        else:
            # Replace an idle buffer of a different shape rather than growing unboundedly.
            for key, idle in list(self._buffers.items()):
                if idle:
                    victim = idle.pop()
                    self._total_allocated_bytes -= int(victim.numel() * victim.element_size())
                    self._allocated_count -= 1
                    break
            tensor = self._allocate_tensor(target)
        self._inflight += 1
        return tensor

    def release(self, tensor: Tensor) -> None:
        if self._inflight <= 0:
            raise RuntimeError("staging pool release without matching acquire")
        shape = tuple(tensor.shape)
        self._buffers.setdefault(shape, []).append(tensor)
        self._inflight -= 1

    @contextmanager
    def lease(self, shape: tuple[int, int, int, int, int] | None = None):
        buffer = self.acquire(shape)
        try:
            yield buffer
        finally:
            self.release(buffer)

    def stats(self) -> dict[str, int | bool]:
        return {
            "staging_pool_bytes": self._total_allocated_bytes,
            "staging_inflight_batches": self._inflight,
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
        if (not _cpu_tensor(self.observations) or self.observations.dtype != torch.uint8
                or self.observations.ndim != 5 or self.observations.shape[:2] != (b, t + 1)):
            raise ValueError("observations must be CPU uint8 [B, T+1, C, H, W]")
        for name, dtype in (
            ("actions", torch.long),
            ("rewards", torch.float32),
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
        for name in ("observation_valid", "reset", "burn_in", "lookahead_valid"):
            tensor = getattr(self, name)
            if not _cpu_tensor(tensor) or tensor.dtype != torch.bool or tensor.shape != (b, t + 1):
                raise ValueError(f"{name} must be CPU bool [{b}, {t + 1}]")
        for name, dtype in (
            ("sample_ids", torch.long),
            ("pre_state_policy_versions", torch.long),
            ("behavior_noise_refs", torch.long),
            ("sampling_probabilities", torch.float32),
            ("importance_weights", torch.float32),
        ):
            tensor = getattr(self, name)
            if not _cpu_tensor(tensor) or tensor.dtype != dtype or tensor.shape != (b,):
                raise ValueError(f"{name} must be CPU {dtype} [{b}]")
        if (not torch.isfinite(self.sampling_probabilities).all()
                or (self.sampling_probabilities <= 0).any()):
            raise ValueError("sampling_probabilities must be finite and positive")
        if (not torch.isfinite(self.importance_weights).all()
                or (self.importance_weights <= 0).any()):
            raise ValueError("importance_weights must be finite and positive")
        if self.bootstrap_mask is not None:
            if (not _cpu_tensor(self.bootstrap_mask) or self.bootstrap_mask.dtype != torch.bool
                    or self.bootstrap_mask.ndim != 3 or self.bootstrap_mask.shape[:2] != (b, self.window.learning)):
                raise ValueError("bootstrap_mask must be CPU bool [B, U, K]")
        if self.pre_state is not None:
            parts = state_parts(self.pre_state, batch_size=b, device=torch.device("cpu"), name="batch pre_state")
            if any(not torch.isfinite(part).all() for part in parts):
                raise ValueError("batch pre_state must be finite")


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
            prev = self._index._prev_if_alive_unlocked(cur, require_same_segment=same_segment)
            if prev is None:
                # Only treat as boundary when linked across life loss in segment mode.
                if same_segment and s._check_alive_tuple_unlocked(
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

        Frame references are snapshotted under ``store.lock``, pixels are
        gathered outside the lock into a bounded staging buffer, and every
        touched ``(slot, generation, frame_id)`` is revalidated before return.
        """
        refs = tuple(start_refs)
        b = len(refs)
        if b < 1:
            raise ValueError("expected at least one SequenceStartRef")
        s = self._store
        w = self._index.window
        t = w.transitions
        t_obs = t + 1
        c = self._index.stack_size
        h, width = s.spec.frame_shape
        heads = s.spec.bootstrap_heads

        probs_np = (
            np.full(b, 1.0, dtype=np.float32) if sampling_probabilities is None
            else np.asarray(sampling_probabilities, dtype=np.float32)
        )
        weights_np = (
            np.full(b, 1.0, dtype=np.float32) if importance_weights is None
            else np.asarray(importance_weights, dtype=np.float32)
        )
        if probs_np.shape != (b,) or weights_np.shape != (b,):
            raise ValueError("sampling_probabilities and importance_weights must have shape [B]")

        stack_slots = np.zeros((b, t_obs, c), dtype=np.int32)
        pad_mask = np.zeros((b, t_obs, c), dtype=bool)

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
        behavior_noise_refs = np.full(b, -1, dtype=np.int64)
        bmask = np.zeros((b, w.learning, heads), dtype=bool) if heads is not None else None

        touched: dict[int, tuple[int, int]] = {}
        sequences: list[SampledSequence] = []
        pre_states: list[State] = []

        # Step 1: validate and snapshot topology + tiny metadata under lock.
        with s.lock:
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
                    nxt = self._index._next_if_alive_unlocked(t_slots[-1], require_same_segment=True)
                    if nxt is None:
                        raise StaleReferenceError(f"missing successor observation after slot {t_slots[-1]}")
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
                    if w.burn_in <= pos < w.burn_in + w.learning:
                        learning_mask[lane, pos] = True
                        if bmask is not None and s._bootstrap_mask is not None:
                            bmask[lane, pos - w.burn_in] = s._bootstrap_mask[t_slot]
                    if pos == w.burn_in:
                        behavior_noise_refs[lane] = s._behavior_noise_ref[t_slot]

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

        # Step 2: gather pixel stacks outside the lock into a bounded staging buffer.
        target_shape = (b, t_obs, c, h, width)
        leased = False
        buf = staging_buffer
        if buf is None:
            if self._staging_pool is not None:
                buf = self._staging_pool.acquire(target_shape)
                leased = True
            else:
                buf = torch.empty(target_shape, dtype=torch.uint8, device="cpu")
        elif tuple(buf.shape) != target_shape or buf.dtype != torch.uint8 or buf.device.type != "cpu":
            raise ValueError(f"staging_buffer must be CPU uint8 with shape {target_shape}")

        try:
            obs_np = buf.numpy()
            obs_np.fill(0)
            valid_coords = np.nonzero(obs_valid)
            gathered_slots = stack_slots[valid_coords]
            gathered = s._frames[gathered_slots]
            if pad_mask[valid_coords].any():
                gathered = gathered.copy()
                gathered[pad_mask[valid_coords]] = 0
            obs_np[valid_coords] = gathered

            # Step 3: deterministic race-injection hook for tests.
            if self._before_revalidate is not None:
                self._before_revalidate()

            # Step 4: revalidate every touched slot generation before publishing batch.
            with s.lock:
                for slot, (expected_gen, expected_fid) in touched.items():
                    if not s._check_alive_tuple_unlocked(slot, expected_gen, expected_fid):
                        raise OverwriteRaceError(
                            f"concurrent overwrite detected at slot {slot} "
                            f"(expected gen={expected_gen}, fid={expected_fid})"
                        )

            observations = buf.clone() if (leased and own_observations) else buf
        except Exception:
            if leased:
                assert self._staging_pool is not None
                self._staging_pool.release(buf)
            raise
        else:
            if leased and own_observations:
                assert self._staging_pool is not None
                self._staging_pool.release(buf)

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
