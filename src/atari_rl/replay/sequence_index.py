"""Incremental, generation-safe sequence-start index over FrameStore slots."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import blake2b
from typing import ClassVar, Literal, Protocol

import numpy as np

from ..recurrent_replay import ReplayWindow
from .frame_store import EvictionNotice, FrameStore
from .refs import FrameRef, SequenceStartRef, StaleReferenceError

# The Python counter may reach this exhausted sentinel. Stored IDs may not.
_SEQUENCE_LIMIT = 1 << 63

BoundaryPolicy = Literal["pad_and_mask", "exclude_incomplete"]
StackBoundary = Literal["segment", "episode"]


class InvalidReason(str, Enum):
    """Diagnostic reason why a FrameStore slot is not a valid sequence start."""

    VALID = "valid"
    UNOCCUPIED = "unoccupied"
    NOT_A_DECISION = "not_a_decision"
    STRIDE_EXCLUDED = "stride_excluded"
    MISSING_STACK_HISTORY = "missing_stack_history"
    MISSING_BURN_IN = "missing_burn_in"
    MISSING_PRE_STATE = "missing_pre_state"
    MISSING_LOOKAHEAD = "missing_lookahead"
    INCOMPLETE_EPISODE = "incomplete_episode"
    BROKEN_CHAIN = "broken_chain"


@dataclass(frozen=True, slots=True)
class SequenceWindowPlan:
    """Validated window geometry anchored at a slot's first learning decision."""

    start_ref: FrameRef
    first_obs_ref: FrameRef
    sequence_id: int
    context: int
    transition_count: int
    observation_count: int
    has_terminal_obs: bool
    has_open_tail_obs: bool
    window_id: bytes

    def to_ref(self) -> SequenceStartRef:
        return SequenceStartRef(
            start_ref=self.start_ref,
            first_obs_ref=self.first_obs_ref,
            sequence_id=self.sequence_id,
            window_id=self.window_id,
            context=self.context,
            transition_count=self.transition_count,
            observation_count=self.observation_count,
        )


class SequenceIndexListener(Protocol):
    """R14 forward-compatibility hook notified on sequence-start lifecycle events."""

    def on_start_added(self, slot: int, ref: SequenceStartRef) -> None: ...
    def on_start_updated(self, slot: int, ref: SequenceStartRef) -> None: ...
    def on_start_removed(self, slot: int, sequence_id: int, reason: InvalidReason) -> None: ...


class SequenceIndex:
    """Track valid recurrent window starts separately from physical frame capacity.

    Every candidate is anchored at ``s_learn``, the ring slot of its first
    learning transition (transition index ``burn_in`` inside the window).
    """

    VERSION: ClassVar[int] = 1

    def __init__(
        self,
        store: FrameStore,
        *,
        window: ReplayWindow,
        stack_size: int = 4,
        stack_boundary: StackBoundary = "segment",
        boundary_policy: BoundaryPolicy = "pad_and_mask",
        start_stride: int = 1,
        require_pre_state: bool = True,
        allow_open_tail: bool = False,
        first_sequence_id: int = 0,
    ):
        if not isinstance(store, FrameStore):
            raise ValueError("expected a FrameStore")
        if not isinstance(window, ReplayWindow):
            raise ValueError("expected a ReplayWindow")
        if type(stack_size) is not int or stack_size < 1:
            raise ValueError("stack_size must be a positive integer")
        if stack_boundary not in ("segment", "episode"):
            raise ValueError("stack_boundary must be 'segment' or 'episode'")
        if boundary_policy not in ("pad_and_mask", "exclude_incomplete"):
            raise ValueError("boundary_policy must be 'pad_and_mask' or 'exclude_incomplete'")
        if type(start_stride) is not int or start_stride < 1:
            raise ValueError("start_stride must be a positive integer")
        if type(require_pre_state) is not bool or type(allow_open_tail) is not bool:
            raise ValueError("require_pre_state and allow_open_tail must be booleans")
        if not require_pre_state and store.spec.states_enabled:
            raise ValueError(
                "require_pre_state=False is only supported when cell is None; "
                "mid-segment recurrent starts require a stored pre_state snapshot"
            )
        if type(first_sequence_id) is not int or not 0 <= first_sequence_id < _SEQUENCE_LIMIT:
            raise ValueError("first_sequence_id must fit nonnegative int64")

        self._store = store
        self._window = window
        self._stack_size = stack_size
        self._stack_boundary: StackBoundary = stack_boundary
        self._boundary_policy: BoundaryPolicy = boundary_policy
        self._start_stride = start_stride
        self._require_pre_state = require_pre_state
        self._allow_open_tail = allow_open_tail

        cap = store.capacity_frames
        self._valid_slots = np.full(cap, -1, dtype=np.int32)
        self._pos_in_valid = np.full(cap, -1, dtype=np.int32)
        self._valid_count = 0

        self._plans: list[SequenceWindowPlan | None] = [None] * cap
        self._reasons: list[InvalidReason] = [InvalidReason.UNOCCUPIED] * cap
        self._segment_step = np.full(cap, -1, dtype=np.int64)
        self._flushed_tail_gen = np.full(cap, -1, dtype=np.int64)
        self._published_gen = np.full(cap, -1, dtype=np.int64)
        self._published_seq_id = np.full(cap, -1, dtype=np.int64)

        self._next_sequence_id = first_sequence_id
        self._published_starts = 0
        self._listeners: list[SequenceIndexListener] = []

    @property
    def store(self) -> FrameStore:
        return self._store

    @property
    def window(self) -> ReplayWindow:
        return self._window

    @property
    def stack_size(self) -> int:
        return self._stack_size

    @property
    def stack_boundary(self) -> StackBoundary:
        return self._stack_boundary

    @property
    def boundary_policy(self) -> BoundaryPolicy:
        return self._boundary_policy

    @property
    def start_stride(self) -> int:
        return self._start_stride

    @property
    def valid_start_count(self) -> int:
        with self._store.lock:
            return self._valid_count

    @property
    def published_starts(self) -> int:
        with self._store.lock:
            return self._published_starts

    @property
    def next_sequence_id(self) -> int:
        with self._store.lock:
            return self._next_sequence_id

    def _preflight_publications_unlocked(self, incoming: int) -> None:
        """Reserve an upper bound for all lanes, including previously pending tails."""
        remaining = _SEQUENCE_LIMIT - self._next_sequence_id
        s = self._store
        if remaining >= s.capacity_frames + incoming:
            return
        # Only scan at exhaustion. Each resident or incoming transition can
        # publish at most once, even when a drained window is extended.
        pending = np.count_nonzero(
            s._occupied & s._has_transition
            & ((self._published_gen != s._generation) | (self._published_seq_id < 0))
        )
        if pending + incoming > remaining:
            raise OverflowError("insufficient int64 sequence IDs for replay publication")

    def add_listener(self, listener: SequenceIndexListener) -> None:
        with self._store.lock:
            self._listeners.append(listener)

    def remove_listener(self, listener: SequenceIndexListener) -> None:
        with self._store.lock:
            self._listeners.remove(listener)

    def can_sample(self, batch_size: int) -> bool:
        if type(batch_size) is not int or batch_size < 1:
            return False
        with self._store.lock:
            return self._valid_count >= batch_size

    def explain_slot(self, slot: int) -> InvalidReason:
        with self._store.lock:
            if not 0 <= slot < self._store.capacity_frames:
                raise IndexError(f"slot {slot} out of range")
            return self._reasons[slot]

    def valid_slot_array(self) -> np.ndarray:
        """Return an owned int32 copy of all currently valid start ring slots."""
        with self._store.lock:
            return self._valid_slots[:self._valid_count].copy()

    def get_start_ref(self, valid_pos: int) -> SequenceStartRef:
        with self._store.lock:
            if not 0 <= valid_pos < self._valid_count:
                raise IndexError(f"valid_pos {valid_pos} out of range [0, {self._valid_count})")
            slot = int(self._valid_slots[valid_pos])
            plan = self._plans[slot]
            assert plan is not None
            return plan.to_ref()

    def get_plan_for_slot(self, slot: int) -> SequenceWindowPlan | None:
        with self._store.lock:
            if not 0 <= slot < self._store.capacity_frames:
                raise IndexError(f"slot {slot} out of range")
            return self._plans[slot]

    def validate_start(self, ref: SequenceStartRef) -> SequenceWindowPlan:
        """Verify that ``ref`` is currently alive, indexed, and matches its live window plan."""
        if not isinstance(ref, SequenceStartRef):
            raise ValueError("expected a SequenceStartRef")
        with self._store.lock:
            slot = ref.start_ref.slot
            if not 0 <= slot < self._store.capacity_frames:
                raise StaleReferenceError(f"start slot {slot} out of range")
            if not self._store._is_alive_unlocked(ref.start_ref):
                raise StaleReferenceError(f"stale start_ref {ref.start_ref}")
            if not self._store._is_alive_unlocked(ref.first_obs_ref):
                raise StaleReferenceError(f"stale first_obs_ref {ref.first_obs_ref}")
            plan = self._plans[slot]
            if plan is None or self._pos_in_valid[slot] < 0:
                raise StaleReferenceError(f"start slot {slot} is no longer valid ({self._reasons[slot].value})")
            if (plan.sequence_id != ref.sequence_id
                    or plan.window_id != ref.window_id
                    or plan.start_ref != ref.start_ref
                    or plan.first_obs_ref != ref.first_obs_ref
                    or plan.context != ref.context
                    or plan.transition_count != ref.transition_count
                    or plan.observation_count != ref.observation_count):
                raise StaleReferenceError(f"sequence plan mismatch at slot {slot}")
            return plan

    def _prev_if_alive_unlocked(self, slot: int, *, require_same_segment: bool) -> int | None:
        s = self._store
        p = int(s._prev_slot[slot])
        if p < 0:
            return None
        if not s._check_alive_tuple_unlocked(p, int(s._prev_gen[slot]), int(s._prev_frame_id[slot])):
            return None
        if s._episode_id[p] != s._episode_id[slot]:
            return None
        if require_same_segment and s._segment_id[p] != s._segment_id[slot]:
            return None
        return p

    def _next_if_alive_unlocked(self, slot: int, *, require_same_segment: bool) -> int | None:
        s = self._store
        n = int(s._next_slot[slot])
        if n < 0:
            return None
        if not s._check_alive_tuple_unlocked(n, int(s._next_gen[slot]), int(s._next_frame_id[slot])):
            return None
        if s._episode_id[n] != s._episode_id[slot]:
            return None
        if require_same_segment and s._segment_id[n] != s._segment_id[slot]:
            return None
        return n

    def _terminal_if_alive_unlocked(self, slot: int) -> int | None:
        s = self._store
        t = int(s._terminal_next_slot[slot])
        if t < 0:
            return None
        if not s._check_alive_tuple_unlocked(
            t, int(s._terminal_next_gen[slot]), int(s._terminal_next_frame_id[slot])
        ):
            return None
        if (s._episode_id[t] != s._episode_id[slot]
                or s._segment_id[t] != s._segment_id[slot]
                or not s._is_terminal_frame[t]):
            return None
        return t

    def _check_stack_history_unlocked(self, obs_slot: int) -> bool:
        """Verify ``obs_slot`` has either full C-frame history or legitimate boundary padding."""
        s = self._store
        cur = obs_slot
        same_segment = self._stack_boundary == "segment"
        for _ in range(self._stack_size - 1):
            raw_prev = int(s._prev_slot[cur])
            if raw_prev < 0:
                # Padding is permitted only at a true reset boundary.
                return bool(s._observation_reset[cur])
            if same_segment and s._observation_reset[cur]:
                return True
            prev = self._prev_if_alive_unlocked(cur, require_same_segment=same_segment)
            if prev is None:
                if same_segment and s._observation_reset[cur] and s._check_alive_tuple_unlocked(
                    raw_prev, int(s._prev_gen[cur]), int(s._prev_frame_id[cur])
                ) and s._episode_id[raw_prev] == s._episode_id[cur] and s._segment_id[raw_prev] != s._segment_id[cur]:
                    return True
                return False
            if s._is_terminal_frame[prev]:
                return False
            cur = prev
        return True

    def _evaluate_slot_unlocked(self, slot: int) -> tuple[InvalidReason, SequenceWindowPlan | None]:
        """Pure window-validity evaluator over live FrameStore state."""
        s = self._store
        if not s._occupied[slot]:
            return InvalidReason.UNOCCUPIED, None
        if not s._has_transition[slot] or s._is_terminal_frame[slot]:
            return InvalidReason.NOT_A_DECISION, None

        if self._start_stride > 1:
            seg_step = int(self._segment_step[slot])
            key = seg_step if seg_step >= 0 else int(s._step_id[slot])
            if key % self._start_stride != 0:
                return InvalidReason.STRIDE_EXCLUDED, None

        # 1. Backward walk for burn-in context within the same segment.
        b = self._window.burn_in
        cur = slot
        context = 0
        # Include each decision write, even when the first observation
        # predates a rollback. An observation-only endpoint contributes its
        # frame identity, so attaching a later decision leaves this window valid.
        identity = blake2b(digest_size=16)
        while context < b:
            if s._observation_reset[cur]:
                break
            raw_prev = int(s._prev_slot[cur])
            if raw_prev < 0:
                return InvalidReason.BROKEN_CHAIN, None
            prev = self._prev_if_alive_unlocked(cur, require_same_segment=True)
            if (prev is None or not s._has_transition[prev]
                    or s._is_terminal_frame[prev] or s._segment_end[prev]):
                return InvalidReason.MISSING_BURN_IN, None
            if int(s._next_slot[prev]) != cur or int(s._next_gen[prev]) != int(s._generation[cur]):
                return InvalidReason.BROKEN_CHAIN, None
            if int(s._step_id[prev]) + 1 != int(s._step_id[cur]):
                return InvalidReason.BROKEN_CHAIN, None
            cur = prev
            identity.update(s._transition_write_id[prev])
            context += 1

        first_obs = cur
        if self._boundary_policy == "exclude_incomplete" and context < b:
            return InvalidReason.MISSING_BURN_IN, None
        if not self._check_stack_history_unlocked(first_obs):
            return InvalidReason.MISSING_STACK_HISTORY, None

        # 2. Recurrent pre-state check (mid-segment starts require a stored snapshot).
        if self._require_pre_state and s.spec.states_enabled:
            if not s._observation_reset[first_obs] and not s._has_state[first_obs]:
                return InvalidReason.MISSING_PRE_STATE, None

        # 3. Forward walk from s_learn covering learning + (horizon - 1) transitions.
        max_fwd = self._window.learning + self._window.horizon - 1
        fwd_cur = slot
        fwd_trans = 1
        has_terminal_obs = False
        has_open_tail_obs = False
        ended_segment = bool(s._segment_end[fwd_cur])

        while True:
            identity.update(s._transition_write_id[fwd_cur])
            if ended_segment:
                if s._terminal_obs_available[fwd_cur]:
                    term = self._terminal_if_alive_unlocked(fwd_cur)
                    if term is None or int(s._prev_slot[term]) != fwd_cur:
                        return InvalidReason.MISSING_LOOKAHEAD, None
                    if int(s._step_id[term]) != int(s._step_id[fwd_cur]) + 1:
                        return InvalidReason.BROKEN_CHAIN, None
                    identity.update(s._write_id[term])
                    has_terminal_obs = True
                break

            nxt = self._next_if_alive_unlocked(fwd_cur, require_same_segment=True)
            # Non-ending transition always requires its live successor observation.
            if nxt is None:
                return InvalidReason.MISSING_LOOKAHEAD, None
            if (s._observation_reset[nxt] or s._is_terminal_frame[nxt]
                    or int(s._prev_slot[nxt]) != fwd_cur
                    or int(s._prev_gen[nxt]) != int(s._generation[fwd_cur])
                    or int(s._step_id[nxt]) != int(s._step_id[fwd_cur]) + 1):
                return InvalidReason.BROKEN_CHAIN, None

            identity.update(s._write_id[nxt])
            if fwd_trans == max_fwd:
                has_open_tail_obs = not s._has_transition[nxt]
                break

            if not s._has_transition[nxt]:
                flushed = self._allow_open_tail or (
                    int(self._flushed_tail_gen[nxt]) == int(s._generation[nxt])
                )
                if flushed:
                    has_open_tail_obs = True
                    break
                return InvalidReason.MISSING_LOOKAHEAD, None

            fwd_cur = nxt
            fwd_trans += 1
            ended_segment = bool(s._segment_end[fwd_cur])

        if self._boundary_policy == "exclude_incomplete" and fwd_trans < max_fwd:
            return InvalidReason.INCOMPLETE_EPISODE, None

        total_trans = context + fwd_trans
        if ended_segment:
            total_obs = total_trans + (1 if has_terminal_obs else 0)
        else:
            total_obs = total_trans + 1

        cur_gen = int(s._generation[slot])
        start_ref = s.ref_for_slot(slot)
        first_obs_ref = s.ref_for_slot(first_obs)
        assert start_ref is not None and first_obs_ref is not None
        if int(self._published_gen[slot]) == cur_gen and int(self._published_seq_id[slot]) >= 0:
            seq_id = int(self._published_seq_id[slot])
        else:
            seq_id = self._next_sequence_id
        return InvalidReason.VALID, SequenceWindowPlan(
            start_ref=start_ref,
            first_obs_ref=first_obs_ref,
            sequence_id=seq_id,
            context=context,
            window_id=identity.digest(),
            transition_count=total_trans,
            observation_count=total_obs,
            has_terminal_obs=has_terminal_obs,
            has_open_tail_obs=has_open_tail_obs,
        )

    def _insert_valid_unlocked(self, slot: int) -> None:
        if self._pos_in_valid[slot] >= 0:
            return
        pos = self._valid_count
        self._valid_slots[pos] = slot
        self._pos_in_valid[slot] = pos
        self._valid_count += 1

    def _remove_valid_unlocked(self, slot: int) -> None:
        pos = int(self._pos_in_valid[slot])
        if pos < 0:
            return
        last_pos = self._valid_count - 1
        last_slot = int(self._valid_slots[last_pos])
        self._valid_slots[pos] = last_slot
        self._pos_in_valid[last_slot] = pos
        self._valid_slots[last_pos] = -1
        self._pos_in_valid[slot] = -1
        self._valid_count = last_pos

    def _refresh_slot_unlocked(self, slot: int) -> bool:
        """Re-evaluate ``slot`` and return True if a new sequence_id was newly published."""
        old_plan = self._plans[slot]
        reason, new_plan = self._evaluate_slot_unlocked(slot)
        self._reasons[slot] = reason

        if new_plan is None:
            self._plans[slot] = None
            self._remove_valid_unlocked(slot)
            if old_plan is not None:
                for listener in list(self._listeners):
                    listener.on_start_removed(slot, old_plan.sequence_id, reason)
            return False

        if old_plan is not None and old_plan.start_ref == new_plan.start_ref:
            self._plans[slot] = new_plan
            if new_plan != old_plan:
                for listener in list(self._listeners):
                    listener.on_start_updated(slot, new_plan.to_ref())
            return False

        # Re-using the same (slot, generation) after a transient drain/extend does not republish.
        cur_gen = new_plan.start_ref.generation
        already_published = (
            int(self._published_gen[slot]) == cur_gen and int(self._published_seq_id[slot]) >= 0
        )
        if not already_published:
            if new_plan.sequence_id >= _SEQUENCE_LIMIT:
                raise OverflowError("sequence ID exhausted")
            self._published_gen[slot] = cur_gen
            self._published_seq_id[slot] = new_plan.sequence_id
            self._next_sequence_id += 1
            self._published_starts += 1
            newly_published = True
        else:
            newly_published = False

        # Commit all index mutations before dispatching listener notifications.
        self._plans[slot] = new_plan
        self._insert_valid_unlocked(slot)
        if old_plan is not None:
            remove_reason = (
                InvalidReason.UNOCCUPIED if not self._store._occupied[slot] else InvalidReason.NOT_A_DECISION
            )
            for listener in list(self._listeners):
                listener.on_start_removed(slot, old_plan.sequence_id, remove_reason)
        for listener in list(self._listeners):
            listener.on_start_added(slot, new_plan.to_ref())
        return newly_published

    def _collect_neighborhood_unlocked(
        self, root: int, *, backward_hops: int, forward_hops: int,
    ) -> set[int]:
        """Collect all ring slots within bounded live predecessor/successor hops."""
        affected: set[int] = {root}
        s = self._store
        if not s._occupied[root]:
            return affected

        if backward_hops > 0:
            q: deque[tuple[int, int]] = deque([(root, 0)])
            while q:
                cur, depth = q.popleft()
                if depth >= backward_hops:
                    continue
                prev = self._prev_if_alive_unlocked(cur, require_same_segment=False)
                if prev is not None and prev not in affected:
                    affected.add(prev)
                    q.append((prev, depth + 1))

        if forward_hops > 0:
            q = deque([(root, 0)])
            while q:
                cur, depth = q.popleft()
                if depth >= forward_hops:
                    continue
                for nxt in (
                    self._next_if_alive_unlocked(cur, require_same_segment=False),
                    self._terminal_if_alive_unlocked(cur),
                ):
                    if nxt is not None and nxt not in affected:
                        affected.add(nxt)
                        q.append((nxt, depth + 1))

        return affected

    def record_segment_step(self, slot: int, segment_step: int) -> None:
        """Record a slot's 0-based step offset within its segment for stride alignment."""
        with self._store.lock:
            self._segment_step[slot] = segment_step

    def prepare_eviction(self, notice: EvictionNotice) -> set[int]:
        """Capture every candidate slot that could depend on ``notice.slot`` before overwrite."""
        with self._store.lock:
            max_fwd = self._window.learning + self._window.horizon
            max_bwd_dependents = self._window.burn_in + self._stack_size - 1
            affected = self._collect_neighborhood_unlocked(
                notice.slot,
                backward_hops=max_fwd,
                forward_hops=max_bwd_dependents,
            )
            self._flushed_tail_gen[notice.slot] = -1
            self._segment_step[notice.slot] = -1
            self._published_gen[notice.slot] = -1
            self._published_seq_id[notice.slot] = -1
            return affected

    def finalize_eviction(self, affected: set[int]) -> int:
        """Re-evaluate slots captured by ``prepare_eviction`` after overwrite completes."""
        published = 0
        with self._store.lock:
            for slot in sorted(affected):
                if self._refresh_slot_unlocked(slot):
                    published += 1
        return published

    def notify_slot_updated(
        self,
        slot: int,
        *,
        segment_step: int | None = None,
        forward_hops: int | None = None,
    ) -> int:
        """Re-evaluate ``slot`` and dependent neighbors after insert or transition update."""
        published = 0
        with self._store.lock:
            if segment_step is not None:
                self._segment_step[slot] = segment_step
            elif self._store._occupied[slot] and self._segment_step[slot] < 0:
                if self._store._observation_reset[slot]:
                    self._segment_step[slot] = 0
                else:
                    prev = self._prev_if_alive_unlocked(slot, require_same_segment=True)
                    if prev is not None and self._segment_step[prev] >= 0:
                        self._segment_step[slot] = int(self._segment_step[prev]) + 1
            max_fwd = self._window.learning + self._window.horizon
            fwd = (self._window.burn_in + self._stack_size - 1) if forward_hops is None else forward_hops
            affected = self._collect_neighborhood_unlocked(
                slot, backward_hops=max_fwd, forward_hops=fwd,
            )
            for candidate in sorted(affected):
                if self._refresh_slot_unlocked(candidate):
                    published += 1
        return published

    def mark_open_tail_flushed(self, slot: int) -> int:
        """Allow pending decisions ending at live frontier ``slot`` to be sampled."""
        published = 0
        with self._store.lock:
            if not self._store._occupied[slot] or self._store._is_terminal_frame[slot]:
                return 0
            self._flushed_tail_gen[slot] = int(self._store._generation[slot])
            max_fwd = self._window.learning + self._window.horizon
            affected = self._collect_neighborhood_unlocked(
                slot, backward_hops=max_fwd, forward_hops=0,
            )
            for candidate in sorted(affected):
                if self._refresh_slot_unlocked(candidate):
                    published += 1
        return published

    def recompute_reference(self) -> dict[int, SequenceWindowPlan]:
        """Brute-force full-ring oracle returning all valid slot -> window plan mappings."""
        with self._store.lock:
            result: dict[int, SequenceWindowPlan] = {}
            for slot in range(self._store.capacity_frames):
                reason, plan = self._evaluate_slot_unlocked(slot)
                if reason is InvalidReason.VALID and plan is not None:
                    result[slot] = plan
            return result

    def index_bytes(self) -> int:
        """Exact backing bytes for NumPy index arrays (excludes Python heap plan objects)."""
        with self._store.lock:
            return int(
                self._valid_slots.nbytes
                + self._pos_in_valid.nbytes
                + self._segment_step.nbytes
                + self._flushed_tail_gen.nbytes
                + self._published_gen.nbytes
                + self._published_seq_id.nbytes
            )

    def config_dict(self) -> dict:
        return {
            "window": asdict(self._window),
            "stack_size": self._stack_size,
            "stack_boundary": self._stack_boundary,
            "boundary_policy": self._boundary_policy,
            "start_stride": self._start_stride,
            "require_pre_state": self._require_pre_state,
            "allow_open_tail": self._allow_open_tail,
        }

    def state_dict(self) -> dict:
        with self._store.lock:
            plans_payload = []
            for pos in range(self._valid_count):
                slot = int(self._valid_slots[pos])
                plan = self._plans[slot]
                assert plan is not None
                plans_payload.append({
                    "slot": slot,
                    "sequence_id": plan.sequence_id,
                    "start_ref": asdict(plan.start_ref),
                })
            return {
                "version": self.VERSION,
                "config": self.config_dict(),
                "next_sequence_id": self._next_sequence_id,
                "published_starts": self._published_starts,
                "segment_step": self._segment_step.copy(),
                "flushed_tail_gen": self._flushed_tail_gen.copy(),
                "published_gen": self._published_gen.copy(),
                "published_seq_id": self._published_seq_id.copy(),
                "plans": plans_payload,
            }

    def load_state_dict(self, state: Mapping) -> None:
        """Restore index metadata and verify exact agreement with the live FrameStore."""
        expected_keys = {
            "version", "config", "next_sequence_id", "published_starts",
            "segment_step", "flushed_tail_gen", "published_gen", "published_seq_id", "plans",
        }
        if (not isinstance(state, Mapping)
                or set(state.keys()) != expected_keys
                or type(state["version"]) is not int or state["version"] != self.VERSION):
            raise ValueError("missing or unsupported sequence index version")
        raw_cfg = state["config"]
        expected_cfg = self.config_dict()
        if not isinstance(raw_cfg, Mapping) or set(raw_cfg.keys()) != set(expected_cfg.keys()):
            raise ValueError("incompatible sequence index configuration")
        if not isinstance(raw_cfg["window"], Mapping) or set(raw_cfg["window"].keys()) != set(expected_cfg["window"].keys()):
            raise ValueError("incompatible sequence index configuration")
        if (any(type(raw_cfg["window"][k]) is not int or raw_cfg["window"][k] != expected_cfg["window"][k]
                for k in expected_cfg["window"])
                or any(type(raw_cfg[k]) is not type(expected_cfg[k]) or raw_cfg[k] != expected_cfg[k]
                       for k in expected_cfg if k != "window")):
            raise ValueError("incompatible sequence index configuration")

        cap = self._store.capacity_frames
        next_seq = state["next_sequence_id"]
        pub = state["published_starts"]
        if (type(next_seq) is not int or not 0 <= next_seq <= _SEQUENCE_LIMIT
                or type(pub) is not int or not 0 <= pub <= next_seq):
            raise ValueError("invalid sequence index counters")
        seg_step = state["segment_step"]
        flushed = state["flushed_tail_gen"]
        pub_gen = state["published_gen"]
        pub_seq = state["published_seq_id"]
        for label, arr in (
            ("segment_step", seg_step),
            ("flushed_tail_gen", flushed),
            ("published_gen", pub_gen),
            ("published_seq_id", pub_seq),
        ):
            if not isinstance(arr, np.ndarray) or arr.shape != (cap,) or arr.dtype != np.int64:
                raise ValueError(f"invalid {label} array in sequence index state")
            if (arr < -1).any():
                raise ValueError(f"negative value below -1 in {label}")
        plans_payload = state["plans"]
        if type(plans_payload) is not list:
            raise ValueError("invalid plans list in sequence index state")
        if pub < len(plans_payload):
            raise ValueError("published_starts cannot be less than valid plan count")

        with self._store.lock:
            occ = self._store._occupied
            if (seg_step[~occ] != -1).any() or (flushed[~occ] != -1).any():
                raise ValueError("unoccupied slot cannot carry segment_step or flushed_tail_gen")
            if (pub_gen[~occ] != -1).any() or (pub_seq[~occ] != -1).any():
                raise ValueError("unoccupied slot cannot carry published metadata")
            saved_order: list[int] = []
            saved_ids: dict[int, tuple[int, FrameRef]] = {}
            seen_seq_ids: set[int] = set()
            for entry in plans_payload:
                if not isinstance(entry, Mapping) or set(entry.keys()) != {"slot", "sequence_id", "start_ref"}:
                    raise ValueError("invalid saved sequence plan entry")
                slot = entry["slot"]
                seq_id = entry["sequence_id"]
                raw_ref = entry["start_ref"]
                if type(slot) is not int or not 0 <= slot < cap or type(seq_id) is not int or seq_id < 0:
                    raise ValueError("invalid saved sequence plan slot or sequence_id")
                if slot in saved_ids:
                    raise ValueError("duplicate saved sequence plan slot")
                if seq_id in seen_seq_ids:
                    raise ValueError("duplicate sequence_id in saved sequence index")
                if pub_gen[slot] != self._store._generation[slot] or pub_seq[slot] != seq_id:
                    raise ValueError("inconsistent published start identity")
                if not isinstance(raw_ref, Mapping):
                    raise ValueError("invalid saved sequence start_ref")
                saved_order.append(slot)
                seen_seq_ids.add(seq_id)
                saved_ids[slot] = (seq_id, FrameRef(**raw_ref))

            # Stage into temporary arrays before swapping live state.
            old_seg, old_flushed = self._segment_step, self._flushed_tail_gen
            self._segment_step = seg_step.copy()
            self._flushed_tail_gen = flushed.copy()
            try:
                recomputed = self.recompute_reference()
            except Exception:
                self._segment_step, self._flushed_tail_gen = old_seg, old_flushed
                raise
            if set(recomputed.keys()) != set(saved_ids.keys()):
                self._segment_step, self._flushed_tail_gen = old_seg, old_flushed
                raise ValueError("saved sequence index valid set disagrees with FrameStore")

            new_plans: list[SequenceWindowPlan | None] = [None] * cap
            new_reasons: list[InvalidReason] = [InvalidReason.UNOCCUPIED] * cap
            new_valid = np.full(cap, -1, dtype=np.int32)
            new_pos = np.full(cap, -1, dtype=np.int32)
            for slot in range(cap):
                reason, _ = self._evaluate_slot_unlocked(slot)
                new_reasons[slot] = reason

            for count, slot in enumerate(saved_order):
                plan = recomputed[slot]
                seq_id, expected_ref = saved_ids[slot]
                if expected_ref != plan.start_ref or seq_id >= next_seq:
                    self._segment_step, self._flushed_tail_gen = old_seg, old_flushed
                    raise ValueError("saved sequence plan disagrees with FrameStore occupant")
                new_plans[slot] = SequenceWindowPlan(
                    start_ref=plan.start_ref,
                    first_obs_ref=plan.first_obs_ref,
                    sequence_id=seq_id,
                    context=plan.context,
                    window_id=plan.window_id,
                    transition_count=plan.transition_count,
                    observation_count=plan.observation_count,
                    has_terminal_obs=plan.has_terminal_obs,
                    has_open_tail_obs=plan.has_open_tail_obs,
                )
                new_valid[count] = slot
                new_pos[slot] = count

            self._plans = new_plans
            self._reasons = new_reasons
            self._valid_slots = new_valid
            self._pos_in_valid = new_pos
            self._valid_count = len(saved_order)
            self._published_gen = pub_gen.copy()
            self._published_seq_id = pub_seq.copy()
            self._next_sequence_id = next_seq
            self._published_starts = pub
