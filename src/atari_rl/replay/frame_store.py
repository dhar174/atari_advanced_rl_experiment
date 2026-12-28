"""Structure-of-arrays uint8 ring storage for unique frames and aligned transitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import math
import threading
from uuid import uuid4
from typing import ClassVar, Literal

import numpy as np
import torch

from ..actors.boundaries import ActorBoundary
from ..models.state import STATE_LAYOUT_VERSION, State, state_parts
from .refs import FrameRef, StaleReferenceError

_STATE_NUMPY_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

CAPACITY_UNIT = "unique_frames"


class _UseBehaviorVersion:
    """Direct writes default to behavior version. Explicit None means unknown."""


_DEFAULT_VERSION = _UseBehaviorVersion()


def _backing_nbytes(arrays: list[object]) -> int:
    """Sum unique raw backing bytes across NumPy arrays and CPU tensors."""
    seen: set[int] = set()
    total = 0
    for item in arrays:
        if isinstance(item, np.ndarray):
            owner = item
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            ptr = int(owner.__array_interface__["data"][0])
            if ptr not in seen:
                seen.add(ptr)
                total += int(owner.nbytes)
        elif isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr not in seen:
                seen.add(ptr)
                total += int(storage.nbytes())
    return total


@dataclass(frozen=True, kw_only=True)
class FrameStoreSpec:
    """Explicit physical capacity and schema for a frame-addressed uint8 ring."""

    capacity_frames: int
    frame_shape: tuple[int, int]
    actions: int
    capacity_unit: Literal["unique_frames"] = CAPACITY_UNIT
    cell: Literal["GRU", "LSTM"] | None = None
    layers: int = 1
    hidden: int = 1
    state_dtype: Literal["float32", "float16", "bfloat16", "float64"] = "float32"
    state_snapshot_stride: int = 1
    state_pool_capacity: int | None = None
    bootstrap_heads: int | None = None

    def __post_init__(self) -> None:
        if self.capacity_unit != CAPACITY_UNIT:
            raise ValueError(f"capacity_unit must be {CAPACITY_UNIT!r}")
        for name in ("capacity_frames", "actions", "layers", "hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (type(self.frame_shape) is not tuple or len(self.frame_shape) != 2
                or any(type(dim) is not int or dim < 1 for dim in self.frame_shape)):
            raise ValueError("frame_shape must be a 2-tuple of positive integers (H, W)")
        if self.cell is not None and self.cell not in ("GRU", "LSTM"):
            raise ValueError("cell must be 'GRU', 'LSTM', or None")
        if type(self.state_dtype) is not str or self.state_dtype not in _STATE_NUMPY_DTYPES:
            raise ValueError(f"unsupported state_dtype {self.state_dtype!r}")
        if type(self.state_snapshot_stride) is not int or self.state_snapshot_stride < 0:
            raise ValueError("state_snapshot_stride must be a nonnegative integer")
        if self.cell is not None and self.state_snapshot_stride < 1:
            raise ValueError("state_snapshot_stride must be >= 1 when cell is configured")
        if self.state_pool_capacity is not None:
            if type(self.state_pool_capacity) is not int or self.state_pool_capacity < 1:
                raise ValueError("state_pool_capacity must be a positive integer or None")
            if self.state_pool_capacity > self.capacity_frames:
                raise ValueError("state_pool_capacity cannot exceed capacity_frames")
        if self.bootstrap_heads is not None and (type(self.bootstrap_heads) is not int or self.bootstrap_heads < 1):
            raise ValueError("bootstrap_heads must be a positive integer or None")

    @property
    def states_enabled(self) -> bool:
        return self.cell is not None and self.state_snapshot_stride >= 1

    @property
    def resolved_state_pool_capacity(self) -> int:
        if not self.states_enabled:
            return 0
        if self.state_pool_capacity is not None:
            return self.state_pool_capacity
        if self.state_snapshot_stride == 1:
            return self.capacity_frames
        return min(self.capacity_frames, max(16, math.ceil(self.capacity_frames / self.state_snapshot_stride) + 16))


@dataclass(frozen=True, slots=True)
class EvictionNotice:
    """Snapshot of a ring slot's topology immediately before overwrite."""

    slot: int
    old_generation: int
    old_frame_id: int
    old_episode_id: int
    old_segment_id: int
    old_prev_slot: int
    old_next_slot: int
    old_terminal_next_slot: int


@dataclass(frozen=True, slots=True)
class SlotView:
    """Read-only snapshot of one live FrameStore slot."""

    ref: FrameRef
    frame: np.ndarray
    actor_id: int
    step_id: int
    observation_reset: bool
    is_terminal_frame: bool
    prev_slot: int
    prev_generation: int
    prev_frame_id: int
    next_slot: int
    next_generation: int
    next_frame_id: int
    terminal_next_slot: int
    terminal_next_generation: int
    terminal_next_frame_id: int
    has_transition: bool
    action: int
    reward: float
    terminated: bool
    truncated: bool
    life_lost: bool
    segment_end: bool
    autoreset: bool
    episode_reset: bool
    terminal_obs_available: bool
    behavior_source: str | None
    behavior_head: int | None
    behavior_policy_version: int | None
    behavior_noise_ref: int | None
    state_policy_version: int | None
    has_state: bool
    bootstrap_mask: np.ndarray | None


def _validate_boundary_flags(boundary: ActorBoundary) -> None:
    if (not isinstance(boundary, ActorBoundary)
            or boundary.segment_end != boundary.autoreset
            or ((boundary.terminated or boundary.truncated) and not boundary.episode_reset)
            or (boundary.episode_reset and not boundary.autoreset)
            or (boundary.segment_end and not (boundary.terminated or boundary.truncated or boundary.life_lost))):
        raise ValueError("invalid boundary flags for frame-addressed replay")


def _validate_optional_nonneg_int(name: str, value: int | None, *, max_value: int | None = None) -> int:
    if value is None:
        return -1
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} exceeds supported integer range")
    return value


class FrameStore:
    """Preallocated ring storing each unique uint8 [H, W] frame exactly once.

    Slot reuse increments the slot's 64-bit generation before clearing occupancy
    and writing new payload, so stale FrameRefs and stale neighbor links can
    never alias a newer occupant. Within-segment terminal lookahead links are
    stored separately from cross-segment visual-stack forward links so life-loss
    continuation cannot overwrite a terminal observation link.
    """

    VERSION: ClassVar[int] = 3

    def __init__(self, spec: FrameStoreSpec):
        if not isinstance(spec, FrameStoreSpec):
            raise ValueError("expected a FrameStoreSpec")
        self._spec = spec
        self._lock = threading.RLock()
        cap = spec.capacity_frames
        h, w = spec.frame_shape

        self._frames = np.zeros((cap, h, w), dtype=np.uint8)
        self._occupied = np.zeros(cap, dtype=bool)
        self._generation = np.zeros(cap, dtype=np.int64)
        # Checkpoints retain individual writes. Forked continuations can reuse all counters.
        self._write_id = np.zeros((cap, 16), dtype=np.uint8)
        self._transition_write_id = np.zeros_like(self._write_id)
        self._decision_id = np.full(cap, -1, dtype=np.int64)
        self._frame_id = np.full(cap, -1, dtype=np.int64)

        self._actor_id = np.full(cap, -1, dtype=np.int32)
        self._episode_id = np.full(cap, -1, dtype=np.int64)
        self._segment_id = np.full(cap, -1, dtype=np.int64)
        self._step_id = np.full(cap, -1, dtype=np.int64)
        self._observation_reset = np.zeros(cap, dtype=bool)
        self._is_terminal_frame = np.zeros(cap, dtype=bool)

        self._prev_slot = np.full(cap, -1, dtype=np.int32)
        self._prev_gen = np.full(cap, -1, dtype=np.int64)
        self._prev_frame_id = np.full(cap, -1, dtype=np.int64)
        self._next_slot = np.full(cap, -1, dtype=np.int32)
        self._next_gen = np.full(cap, -1, dtype=np.int64)
        self._next_frame_id = np.full(cap, -1, dtype=np.int64)
        self._terminal_next_slot = np.full(cap, -1, dtype=np.int32)
        self._terminal_next_gen = np.full(cap, -1, dtype=np.int64)
        self._terminal_next_frame_id = np.full(cap, -1, dtype=np.int64)

        self._has_transition = np.zeros(cap, dtype=bool)
        self._action = np.zeros(cap, dtype=np.int64)
        self._reward = np.zeros(cap, dtype=np.float32)
        self._terminated = np.zeros(cap, dtype=bool)
        self._truncated = np.zeros(cap, dtype=bool)
        self._life_lost = np.zeros(cap, dtype=bool)
        self._segment_end = np.zeros(cap, dtype=bool)
        self._autoreset = np.zeros(cap, dtype=bool)
        self._episode_reset = np.zeros(cap, dtype=bool)
        self._terminal_obs_available = np.zeros(cap, dtype=bool)

        self._behavior_source_id = np.full(cap, -1, dtype=np.int16)
        self._behavior_head = np.full(cap, -1, dtype=np.int32)
        self._behavior_policy_version = np.full(cap, -1, dtype=np.int64)
        self._behavior_noise_ref = np.full(cap, -1, dtype=np.int64)
        self._source_vocab: list[str] = []
        self._source_to_id: dict[str, int] = {}

        if spec.bootstrap_heads is not None:
            self._bootstrap_mask: np.ndarray | None = np.zeros((cap, spec.bootstrap_heads), dtype=bool)
        else:
            self._bootstrap_mask = None

        self._has_state = np.zeros(cap, dtype=bool)
        self._state_pool_index = np.full(cap, -1, dtype=np.int32)
        self._state_policy_version = np.full(cap, -1, dtype=np.int64)
        self._state_free_list: list[int] = []
        self._state_h: torch.Tensor | None = None
        self._state_c: torch.Tensor | None = None
        if spec.states_enabled:
            pool_cap = spec.resolved_state_pool_capacity
            dtype = _STATE_NUMPY_DTYPES[spec.state_dtype]
            self._state_h = torch.zeros((pool_cap, spec.layers, spec.hidden), dtype=dtype, device="cpu")
            if spec.cell == "LSTM":
                self._state_c = torch.zeros((pool_cap, spec.layers, spec.hidden), dtype=dtype, device="cpu")
            if spec.state_snapshot_stride > 1 or pool_cap < cap:
                self._state_free_list = list(range(pool_cap - 1, -1, -1))

        self._write_cursor = 0
        self._occupied_count = 0
        self._next_frame_id_seq = 0
        self._total_inserted = 0
        self._total_evicted = 0
        self._total_transitions = 0
        self._dropped_state_snapshots = 0
        self._epoch = 0

    @property
    def spec(self) -> FrameStoreSpec:
        return self._spec

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def capacity_frames(self) -> int:
        return self._spec.capacity_frames

    @property
    def capacity_unit(self) -> str:
        return self._spec.capacity_unit

    @property
    def occupied_frames(self) -> int:
        with self._lock:
            return self._occupied_count

    @property
    def write_cursor(self) -> int:
        with self._lock:
            return self._write_cursor

    @property
    def total_inserted(self) -> int:
        with self._lock:
            return self._total_inserted

    @property
    def total_evicted(self) -> int:
        with self._lock:
            return self._total_evicted

    @property
    def total_transitions(self) -> int:
        with self._lock:
            return self._total_transitions

    @property
    def dropped_state_snapshots(self) -> int:
        with self._lock:
            return self._dropped_state_snapshots

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def next_frame_id(self) -> int:
        with self._lock:
            return self._next_frame_id_seq

    @property
    def state_pool_capacity(self) -> int:
        return self._spec.resolved_state_pool_capacity

    @property
    def state_pool_used(self) -> int:
        with self._lock:
            if not self._spec.states_enabled:
                return 0
            if self._spec.state_snapshot_stride == 1 and self.state_pool_capacity == self.capacity_frames:
                return int(self._has_state.sum())
            return self.state_pool_capacity - len(self._state_free_list)

    def _intern_source(self, source: str | None) -> int:
        if source is None:
            return -1
        if type(source) is not str or not source.strip():
            raise ValueError("behavior source must be a nonempty string or None")
        if source in self._source_to_id:
            return self._source_to_id[source]
        if len(self._source_vocab) >= np.iinfo(np.int16).max:
            raise ValueError("behavior source vocabulary exceeded int16 limit")
        idx = len(self._source_vocab)
        self._source_vocab.append(source)
        self._source_to_id[source] = idx
        return idx

    def _check_source_unlocked(self, source: str | None) -> None:
        if source is None:
            return
        if type(source) is not str or not source.strip():
            raise ValueError("behavior source must be a nonempty string or None")
        if source not in self._source_to_id and len(self._source_vocab) >= np.iinfo(np.int16).max:
            raise ValueError("behavior source vocabulary exceeded int16 limit")

    def _is_alive_unlocked(self, ref: FrameRef) -> bool:
        slot = ref.slot
        if not 0 <= slot < self._spec.capacity_frames:
            return False
        return bool(
            self._occupied[slot]
            and self._generation[slot] == ref.generation
            and self._frame_id[slot] == ref.frame_id
            and self._write_id[slot].tobytes() == ref.write_id
            and self._episode_id[slot] == ref.episode_id
            and self._segment_id[slot] == ref.segment_id
        )

    def is_alive(self, ref: FrameRef) -> bool:
        if not isinstance(ref, FrameRef):
            return False
        with self._lock:
            return self._is_alive_unlocked(ref)

    def ref_for_slot(self, slot: int) -> FrameRef | None:
        with self._lock:
            if not 0 <= slot < self._spec.capacity_frames or not self._occupied[slot]:
                return None
            return FrameRef(
                write_id=self._write_id[slot].tobytes(),
                slot=int(slot),
                generation=int(self._generation[slot]),
                frame_id=int(self._frame_id[slot]),
                episode_id=int(self._episode_id[slot]),
                segment_id=int(self._segment_id[slot]),
            )

    def _check_alive_tuple_unlocked(self, slot: int, generation: int, frame_id: int) -> bool:
        return bool(
            0 <= slot < self._spec.capacity_frames
            and self._occupied[slot]
            and self._generation[slot] == generation
            and self._frame_id[slot] == frame_id
        )

    def prev_slot_if_alive(self, slot: int, *, require_same_segment: bool = False) -> int | None:
        with self._lock:
            if not 0 <= slot < self._spec.capacity_frames or not self._occupied[slot]:
                return None
            p = int(self._prev_slot[slot])
            if p < 0:
                return None
            if not self._check_alive_tuple_unlocked(p, int(self._prev_gen[slot]), int(self._prev_frame_id[slot])):
                return None
            if self._episode_id[p] != self._episode_id[slot]:
                return None
            if require_same_segment and self._segment_id[p] != self._segment_id[slot]:
                return None
            return p

    def next_slot_if_alive(self, slot: int, *, require_same_segment: bool = True) -> int | None:
        with self._lock:
            if not 0 <= slot < self._spec.capacity_frames or not self._occupied[slot]:
                return None
            n = int(self._next_slot[slot])
            if n < 0:
                return None
            if not self._check_alive_tuple_unlocked(n, int(self._next_gen[slot]), int(self._next_frame_id[slot])):
                return None
            if self._episode_id[n] != self._episode_id[slot]:
                return None
            if require_same_segment and self._segment_id[n] != self._segment_id[slot]:
                return None
            return n

    def terminal_slot_if_alive(self, slot: int) -> int | None:
        with self._lock:
            if not 0 <= slot < self._spec.capacity_frames or not self._occupied[slot]:
                return None
            t = int(self._terminal_next_slot[slot])
            if t < 0:
                return None
            if not self._check_alive_tuple_unlocked(
                t, int(self._terminal_next_gen[slot]), int(self._terminal_next_frame_id[slot])
            ):
                return None
            if (self._episode_id[t] != self._episode_id[slot]
                    or self._segment_id[t] != self._segment_id[slot]
                    or not self._is_terminal_frame[t]):
                return None
            return t

    def _release_state_slot_unlocked(self, slot: int) -> None:
        pool_idx = int(self._state_pool_index[slot])
        if pool_idx >= 0 and (self._spec.state_snapshot_stride > 1 or self.state_pool_capacity < self.capacity_frames):
            self._state_free_list.append(pool_idx)
        self._state_pool_index[slot] = -1
        self._has_state[slot] = False
        self._state_policy_version[slot] = -1

    def _clear_slot_payload_unlocked(self, slot: int) -> None:
        self._actor_id[slot] = -1
        self._episode_id[slot] = -1
        self._segment_id[slot] = -1
        self._step_id[slot] = -1
        self._observation_reset[slot] = False
        self._is_terminal_frame[slot] = False
        self._prev_slot[slot] = -1
        self._prev_gen[slot] = -1
        self._prev_frame_id[slot] = -1
        self._next_slot[slot] = -1
        self._next_gen[slot] = -1
        self._next_frame_id[slot] = -1
        self._terminal_next_slot[slot] = -1
        self._terminal_next_gen[slot] = -1
        self._terminal_next_frame_id[slot] = -1
        self._has_transition[slot] = False
        self._transition_write_id[slot].fill(0)
        self._decision_id[slot] = -1
        self._action[slot] = 0
        self._reward[slot] = 0.0
        self._terminated[slot] = False
        self._truncated[slot] = False
        self._life_lost[slot] = False
        self._segment_end[slot] = False
        self._autoreset[slot] = False
        self._episode_reset[slot] = False
        self._terminal_obs_available[slot] = False
        self._behavior_source_id[slot] = -1
        self._behavior_head[slot] = -1
        self._behavior_policy_version[slot] = -1
        self._behavior_noise_ref[slot] = -1
        if self._bootstrap_mask is not None:
            self._bootstrap_mask[slot] = False
        self._release_state_slot_unlocked(slot)

    def _validate_frame(self, frame: np.ndarray) -> None:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.shape != self._spec.frame_shape):
            raise ValueError(f"expected uint8 frame with shape {self._spec.frame_shape}")

    def validate_transition_fields(
        self,
        *,
        action: int,
        reward: float,
        boundary: ActorBoundary,
        terminal_obs_available: bool = False,
        behavior_source: str | None = None,
        behavior_head: int | None = None,
        behavior_policy_version: int | None = None,
        behavior_noise_ref: int | None = None,
        pre_state: State | None = None,
        state_policy_version: int | None | _UseBehaviorVersion = _DEFAULT_VERSION,
        bootstrap_mask: np.ndarray | None = None,
    ) -> tuple[int, int, int, int, tuple[torch.Tensor, ...] | None]:
        """Validate transition arguments without mutating the store."""
        if type(action) is not int or not 0 <= action < self._spec.actions:
            raise ValueError(f"action must be an int in [0, {self._spec.actions})")
        if (type(reward) not in (int, float) or not math.isfinite(reward)
                or abs(reward) > torch.finfo(torch.float32).max):
            raise ValueError("reward must be finite float32")
        _validate_boundary_flags(boundary)
        if type(terminal_obs_available) is not bool:
            raise ValueError("terminal_obs_available must be boolean")
        if terminal_obs_available and not boundary.autoreset:
            raise ValueError("terminal_obs_available requires autoreset boundary")

        int64_max = int(np.iinfo(np.int64).max)
        head_val = _validate_optional_nonneg_int("behavior_head", behavior_head, max_value=int(np.iinfo(np.int32).max))
        policy_ver_val = _validate_optional_nonneg_int("behavior_policy_version", behavior_policy_version, max_value=int64_max)
        noise_ref_val = _validate_optional_nonneg_int("behavior_noise_ref", behavior_noise_ref, max_value=int64_max)
        state_ver_val = _validate_optional_nonneg_int(
            "state_policy_version",
            behavior_policy_version if state_policy_version is _DEFAULT_VERSION else state_policy_version,
            max_value=int64_max,
        )
        if behavior_source is not None and (type(behavior_source) is not str or not behavior_source.strip()):
            raise ValueError("behavior source must be a nonempty string or None")

        if self._spec.bootstrap_heads is not None:
            if (not isinstance(bootstrap_mask, np.ndarray)
                    or bootstrap_mask.dtype != np.bool_
                    or bootstrap_mask.shape != (self._spec.bootstrap_heads,)):
                raise ValueError(f"bootstrap_mask must be explicit bool [{self._spec.bootstrap_heads}]")
        elif bootstrap_mask is not None:
            raise ValueError("bootstrap_mask supplied when FrameStoreSpec.bootstrap_heads is None")

        validated_parts: tuple[torch.Tensor, ...] | None = None
        if pre_state is not None:
            if not self._spec.states_enabled:
                raise ValueError("pre_state supplied when recurrent state snapshots are disabled")
            expected_dtype = _STATE_NUMPY_DTYPES[self._spec.state_dtype]
            validated_parts = state_parts(
                pre_state,
                name="replay pre-state",
                shape=(self._spec.layers, 1, self._spec.hidden),
                lstm=self._spec.cell == "LSTM",
                dtypes=(expected_dtype,),
            )
            if any(part.layout != torch.strided or not torch.isfinite(part).all() for part in validated_parts):
                raise ValueError("expected finite strided replay pre-state")
        return head_val, policy_ver_val, noise_ref_val, state_ver_val, validated_parts

    def append_frame(
        self,
        frame: np.ndarray,
        *,
        actor_id: int,
        episode_id: int,
        segment_id: int,
        step_id: int,
        observation_reset: bool = False,
        is_terminal_frame: bool = False,
        prev_ref: FrameRef | None = None,
        before_evict: Callable[[EvictionNotice], None] | None = None,
    ) -> tuple[FrameRef, EvictionNotice | None]:
        """Write one unique uint8 frame into the next ring slot.

        If ``before_evict`` is provided and the target slot is currently occupied,
        it is invoked with the pre-overwrite topology snapshot while holding the
        store lock and before the slot's generation is bumped.
        """
        self._validate_frame(frame)
        int32_max = int(np.iinfo(np.int32).max)
        int64_max = int(np.iinfo(np.int64).max)
        for name, value in (("actor_id", actor_id), ("episode_id", episode_id),
                            ("segment_id", segment_id), ("step_id", step_id)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if actor_id > int32_max:
            raise ValueError("actor_id exceeds int32 range")
        for name, value in (("episode_id", episode_id), ("segment_id", segment_id), ("step_id", step_id)):
            if value > int64_max:
                raise ValueError(f"{name} exceeds int64 range")
        if type(observation_reset) is not bool or type(is_terminal_frame) is not bool:
            raise ValueError("observation_reset and is_terminal_frame must be booleans")
        if observation_reset and is_terminal_frame:
            raise ValueError("a terminal-only frame cannot mark observation_reset")

        with self._lock:
            target = self._write_cursor
            if int(self._generation[target]) >= int64_max:
                raise OverflowError(f"generation counter exhausted at slot {target}")
            if self._next_frame_id_seq >= int64_max:
                raise OverflowError("frame_id counter exhausted")
            if prev_ref is not None:
                if not isinstance(prev_ref, FrameRef):
                    raise ValueError("prev_ref must be a FrameRef or None")
                if not self._is_alive_unlocked(prev_ref):
                    raise StaleReferenceError(f"stale predecessor reference {prev_ref}")
                if prev_ref.episode_id != episode_id:
                    raise ValueError("cannot link frames across episode boundary")
                if self._is_terminal_frame[prev_ref.slot]:
                    raise ValueError("cannot link a frame after a terminal-only frame")
                if is_terminal_frame:
                    if prev_ref.segment_id != segment_id:
                        raise ValueError("terminal frame must share segment_id with its predecessor")
                    t_existing = int(self._terminal_next_slot[prev_ref.slot])
                    if t_existing >= 0 and self._check_alive_tuple_unlocked(
                        t_existing,
                        int(self._terminal_next_gen[prev_ref.slot]),
                        int(self._terminal_next_frame_id[prev_ref.slot]),
                    ):
                        raise ValueError("predecessor already has a live terminal frame")
                else:
                    n_existing = int(self._next_slot[prev_ref.slot])
                    if n_existing >= 0 and self._check_alive_tuple_unlocked(
                        n_existing,
                        int(self._next_gen[prev_ref.slot]),
                        int(self._next_frame_id[prev_ref.slot]),
                    ):
                        raise ValueError("predecessor already has a live successor link")
                    if prev_ref.segment_id == segment_id and self._segment_end[prev_ref.slot]:
                        raise ValueError("cannot link a non-terminal frame in the same segment after segment_end")

            write_id = uuid4().bytes
            notice: EvictionNotice | None = None
            if self._occupied[target]:
                notice = EvictionNotice(
                    slot=int(target),
                    old_generation=int(self._generation[target]),
                    old_frame_id=int(self._frame_id[target]),
                    old_episode_id=int(self._episode_id[target]),
                    old_segment_id=int(self._segment_id[target]),
                    old_prev_slot=int(self._prev_slot[target]),
                    old_next_slot=int(self._next_slot[target]),
                    old_terminal_next_slot=int(self._terminal_next_slot[target]),
                )
                if before_evict is not None:
                    before_evict(notice)

            # Bump generation and clear occupancy before mutating payload.
            self._occupied[target] = False
            self._generation[target] += 1
            new_gen = int(self._generation[target])
            self._clear_slot_payload_unlocked(target)
            if notice is None:
                self._occupied_count += 1
            else:
                self._total_evicted += 1

            new_frame_id = self._next_frame_id_seq
            self._next_frame_id_seq += 1
            self._frames[target] = frame
            self._write_id[target] = np.frombuffer(write_id, dtype=np.uint8)
            self._frame_id[target] = new_frame_id
            self._actor_id[target] = actor_id
            self._episode_id[target] = episode_id
            self._segment_id[target] = segment_id
            self._step_id[target] = step_id
            self._observation_reset[target] = observation_reset
            self._is_terminal_frame[target] = is_terminal_frame

            if prev_ref is not None:
                self._prev_slot[target] = prev_ref.slot
                self._prev_gen[target] = prev_ref.generation
                self._prev_frame_id[target] = prev_ref.frame_id
                # Only update the predecessor's forward link if it was not just evicted by target.
                if prev_ref.slot != target and self._is_alive_unlocked(prev_ref):
                    if is_terminal_frame:
                        self._terminal_next_slot[prev_ref.slot] = target
                        self._terminal_next_gen[prev_ref.slot] = new_gen
                        self._terminal_next_frame_id[prev_ref.slot] = new_frame_id
                    else:
                        self._next_slot[prev_ref.slot] = target
                        self._next_gen[prev_ref.slot] = new_gen
                        self._next_frame_id[prev_ref.slot] = new_frame_id

            self._occupied[target] = True
            self._write_cursor = (target + 1) % self._spec.capacity_frames
            self._total_inserted += 1
            ref = FrameRef(
                write_id=write_id,
                slot=int(target),
                generation=new_gen,
                frame_id=int(new_frame_id),
                episode_id=episode_id,
                segment_id=segment_id,
            )
            return ref, notice

    def attach_transition(
        self,
        ref: FrameRef,
        *,
        action: int,
        reward: float,
        boundary: ActorBoundary,
        terminal_obs_available: bool = False,
        behavior_source: str | None = None,
        behavior_head: int | None = None,
        behavior_policy_version: int | None = None,
        behavior_noise_ref: int | None = None,
        pre_state: State | None = None,
        state_policy_version: int | None | _UseBehaviorVersion = _DEFAULT_VERSION,
        bootstrap_mask: np.ndarray | None = None,
        segment_step: int | None = None,
        always_snapshot: bool = False,
    ) -> bool:
        """Attach write-once transition metadata to an open frontier frame slot.

        Configured heads require explicit membership. An all-false mask
        excludes this transition from every head and remains valid.
        Returns True if a recurrent pre_state snapshot was stored on this slot.
        """
        if not isinstance(ref, FrameRef):
            raise ValueError("ref must be a FrameRef")
        if segment_step is not None and (type(segment_step) is not int or segment_step < 0):
            raise ValueError("segment_step must be a nonnegative integer or None")
        if type(always_snapshot) is not bool:
            raise ValueError("always_snapshot must be boolean")
        head_val, policy_ver_val, noise_ref_val, state_ver_val, validated_parts = (
            self.validate_transition_fields(
                action=action,
                reward=reward,
                boundary=boundary,
                terminal_obs_available=terminal_obs_available,
                behavior_source=behavior_source,
                behavior_head=behavior_head,
                behavior_policy_version=behavior_policy_version,
                behavior_noise_ref=behavior_noise_ref,
                pre_state=pre_state,
                state_policy_version=state_policy_version,
                bootstrap_mask=bootstrap_mask,
            )
        )

        with self._lock:
            if not self._is_alive_unlocked(ref):
                raise StaleReferenceError(f"stale frame reference {ref}")
            slot = ref.slot
            if self._is_terminal_frame[slot]:
                raise ValueError("cannot attach a transition to a terminal-only frame")
            if self._has_transition[slot]:
                raise ValueError(f"transition already attached to frame {ref.frame_id}")
            self._check_source_unlocked(behavior_source)

            # A saved frontier can receive different decisions after rollback.
            transition_write = uuid4().bytes
            # Decide whether to store recurrent pre-state before mutating slot.
            stored_state = False
            pool_idx = -1
            if validated_parts is not None and self._state_h is not None:
                stride = self._spec.state_snapshot_stride
                stride_coord = int(self._step_id[slot]) if segment_step is None else segment_step
                eligible = always_snapshot or (stride == 1) or (stride_coord % stride == 0)
                if eligible:
                    if stride == 1 and self.state_pool_capacity == self.capacity_frames:
                        pool_idx = slot
                    elif self._state_free_list:
                        pool_idx = self._state_free_list.pop()
                    else:
                        self._dropped_state_snapshots += 1
                    if pool_idx >= 0:
                        self._state_h[pool_idx].copy_(validated_parts[0][:, 0, :].detach().to("cpu"))
                        if self._state_c is not None:
                            self._state_c[pool_idx].copy_(validated_parts[1][:, 0, :].detach().to("cpu"))
                        stored_state = True

            source_id = self._intern_source(behavior_source)
            self._action[slot] = action
            self._reward[slot] = float(reward)
            self._terminated[slot] = boundary.terminated
            self._truncated[slot] = boundary.truncated
            self._life_lost[slot] = boundary.life_lost
            self._segment_end[slot] = boundary.segment_end
            self._autoreset[slot] = boundary.autoreset
            self._episode_reset[slot] = boundary.episode_reset
            self._terminal_obs_available[slot] = terminal_obs_available
            self._behavior_source_id[slot] = source_id
            self._behavior_head[slot] = head_val
            self._behavior_policy_version[slot] = policy_ver_val
            self._behavior_noise_ref[slot] = noise_ref_val
            if self._bootstrap_mask is not None and bootstrap_mask is not None:
                self._bootstrap_mask[slot] = bootstrap_mask
            if stored_state:
                self._state_pool_index[slot] = pool_idx
                self._has_state[slot] = True
                self._state_policy_version[slot] = state_ver_val
            self._decision_id[slot] = self._total_transitions
            self._transition_write_id[slot] = np.frombuffer(transition_write, dtype=np.uint8)
            self._has_transition[slot] = True
            self._total_transitions += 1
            return stored_state

    def resolve_frame(self, ref: FrameRef) -> SlotView:
        """Validate ``ref`` and return an owned read-only snapshot of its slot."""
        with self._lock:
            if not isinstance(ref, FrameRef) or not self._is_alive_unlocked(ref):
                raise StaleReferenceError(f"stale frame reference {ref}")
            s = ref.slot
            src_id = int(self._behavior_source_id[s])
            head = int(self._behavior_head[s])
            pver = int(self._behavior_policy_version[s])
            nref = int(self._behavior_noise_ref[s])
            sver = int(self._state_policy_version[s])
            return SlotView(
                ref=ref,
                frame=self._frames[s].copy(),
                actor_id=int(self._actor_id[s]),
                step_id=int(self._step_id[s]),
                observation_reset=bool(self._observation_reset[s]),
                is_terminal_frame=bool(self._is_terminal_frame[s]),
                prev_slot=int(self._prev_slot[s]),
                prev_generation=int(self._prev_gen[s]),
                prev_frame_id=int(self._prev_frame_id[s]),
                next_slot=int(self._next_slot[s]),
                next_generation=int(self._next_gen[s]),
                next_frame_id=int(self._next_frame_id[s]),
                terminal_next_slot=int(self._terminal_next_slot[s]),
                terminal_next_generation=int(self._terminal_next_gen[s]),
                terminal_next_frame_id=int(self._terminal_next_frame_id[s]),
                has_transition=bool(self._has_transition[s]),
                action=int(self._action[s]),
                reward=float(self._reward[s]),
                terminated=bool(self._terminated[s]),
                truncated=bool(self._truncated[s]),
                life_lost=bool(self._life_lost[s]),
                segment_end=bool(self._segment_end[s]),
                autoreset=bool(self._autoreset[s]),
                episode_reset=bool(self._episode_reset[s]),
                terminal_obs_available=bool(self._terminal_obs_available[s]),
                behavior_source=self._source_vocab[src_id] if src_id >= 0 else None,
                behavior_head=head if head >= 0 else None,
                behavior_policy_version=pver if pver >= 0 else None,
                behavior_noise_ref=nref if nref >= 0 else None,
                state_policy_version=sver if sver >= 0 else None,
                has_state=bool(self._has_state[s]),
                bootstrap_mask=self._bootstrap_mask[s].copy() if self._bootstrap_mask is not None else None,
            )

    def read_pre_state(self, slot: int) -> State:
        """Return an owned [layers, 1, hidden] CPU copy of slot's stored pre_state."""
        with self._lock:
            if not 0 <= slot < self._spec.capacity_frames or not self._occupied[slot] or not self._has_state[slot]:
                raise ValueError(f"slot {slot} has no stored recurrent pre_state")
            pool_idx = int(self._state_pool_index[slot])
            assert self._state_h is not None
            h = self._state_h[pool_idx:pool_idx + 1].permute(1, 0, 2).contiguous().clone()
            if self._state_c is not None:
                c = self._state_c[pool_idx:pool_idx + 1].permute(1, 0, 2).contiguous().clone()
                return (h, c)
            return h

    def frame_matches(self, ref: FrameRef, frame: np.ndarray) -> bool:
        """Return True iff ``ref`` is alive and its stored pixels equal ``frame``."""
        with self._lock:
            if not self._is_alive_unlocked(ref):
                raise StaleReferenceError(f"stale frame reference {ref}")
            return bool(np.array_equal(self._frames[ref.slot], frame))

    def history_span(self) -> dict[str, int | None]:
        """Summarize oldest/newest retained IDs, decisions, and distinct episodes."""
        with self._lock:
            occ = self._occupied
            if not occ.any():
                return {
                    "occupied_frames": 0,
                    "oldest_retained_frame_id": None,
                    "newest_retained_frame_id": None,
                    "retained_decisions": 0,
                    "retained_episodes": 0,
                    "retained_decision_span": 0,
                }
            fids = self._frame_id[occ]
            trans = occ & self._has_transition
            decisions = int(trans.sum())
            pairs = np.column_stack((self._actor_id[occ], self._episode_id[occ]))
            episodes = int(np.unique(pairs, axis=0).shape[0])
            if decisions:
                ids = self._decision_id[trans]
                decision_span = int(ids.max() - ids.min() + 1)
            else:
                decision_span = 0
            return {
                "occupied_frames": int(self._occupied_count),
                "oldest_retained_frame_id": int(fids.min()),
                "newest_retained_frame_id": int(fids.max()),
                "retained_decisions": decisions,
                "retained_episodes": episodes,
                "retained_decision_span": decision_span,
            }

    def storage_bytes_breakdown(self) -> dict[str, int]:
        """Exact deduplicated backing bytes across durable FrameStore domains."""
        with self._lock:
            frame_bytes = _backing_nbytes([self._frames])
            metadata_arrays: list[object] = [
                self._occupied, self._generation, self._frame_id, self._write_id, self._decision_id,
                self._transition_write_id,
                self._actor_id, self._episode_id, self._segment_id, self._step_id,
                self._observation_reset, self._is_terminal_frame,
                self._prev_slot, self._prev_gen, self._prev_frame_id,
                self._next_slot, self._next_gen, self._next_frame_id,
                self._terminal_next_slot, self._terminal_next_gen, self._terminal_next_frame_id,
                self._has_transition, self._action, self._reward,
                self._terminated, self._truncated, self._life_lost,
                self._segment_end, self._autoreset, self._episode_reset,
                self._terminal_obs_available,
            ]
            behavior_arrays: list[object] = [
                self._behavior_source_id, self._behavior_head,
                self._behavior_policy_version, self._behavior_noise_ref,
            ]
            if self._bootstrap_mask is not None:
                behavior_arrays.append(self._bootstrap_mask)
            state_meta_arrays: list[object] = [
                self._has_state, self._state_pool_index, self._state_policy_version,
            ]
            state_tensor_arrays: list[object] = []
            if self._state_h is not None:
                state_tensor_arrays.append(self._state_h)
            if self._state_c is not None:
                state_tensor_arrays.append(self._state_c)
            metadata_bytes = _backing_nbytes(metadata_arrays)
            behavior_bytes = _backing_nbytes(behavior_arrays)
            hidden_state_bytes = _backing_nbytes(state_meta_arrays + state_tensor_arrays)
            return {
                "raw_frame_bytes": frame_bytes,
                "transition_metadata_bytes": metadata_bytes,
                "bootstrap_behavior_metadata_bytes": behavior_bytes,
                "recurrent_state_bytes": hidden_state_bytes,
            }

    def state_dict(self) -> dict:
        """Export an owned, versioned snapshot preserving generations, IDs, and links."""
        with self._lock:
            payload = {
                "frames": self._frames.copy(),
                "decision_id": self._decision_id.copy(),
                "write_id": self._write_id.copy(),
                "transition_write_id": self._transition_write_id.copy(),
                "occupied": self._occupied.copy(),
                "generation": self._generation.copy(),
                "frame_id": self._frame_id.copy(),
                "actor_id": self._actor_id.copy(),
                "episode_id": self._episode_id.copy(),
                "segment_id": self._segment_id.copy(),
                "step_id": self._step_id.copy(),
                "observation_reset": self._observation_reset.copy(),
                "is_terminal_frame": self._is_terminal_frame.copy(),
                "prev_slot": self._prev_slot.copy(),
                "prev_gen": self._prev_gen.copy(),
                "prev_frame_id": self._prev_frame_id.copy(),
                "next_slot": self._next_slot.copy(),
                "next_gen": self._next_gen.copy(),
                "next_frame_id": self._next_frame_id.copy(),
                "terminal_next_slot": self._terminal_next_slot.copy(),
                "terminal_next_gen": self._terminal_next_gen.copy(),
                "terminal_next_frame_id": self._terminal_next_frame_id.copy(),
                "has_transition": self._has_transition.copy(),
                "action": self._action.copy(),
                "reward": self._reward.copy(),
                "terminated": self._terminated.copy(),
                "truncated": self._truncated.copy(),
                "life_lost": self._life_lost.copy(),
                "segment_end": self._segment_end.copy(),
                "autoreset": self._autoreset.copy(),
                "episode_reset": self._episode_reset.copy(),
                "terminal_obs_available": self._terminal_obs_available.copy(),
                "behavior_source_id": self._behavior_source_id.copy(),
                "behavior_head": self._behavior_head.copy(),
                "behavior_policy_version": self._behavior_policy_version.copy(),
                "behavior_noise_ref": self._behavior_noise_ref.copy(),
                "source_vocab": list(self._source_vocab),
                "bootstrap_mask": self._bootstrap_mask.copy() if self._bootstrap_mask is not None else None,
                "has_state": self._has_state.copy(),
                "state_pool_index": self._state_pool_index.copy(),
                "state_policy_version": self._state_policy_version.copy(),
                "state_free_list": list(self._state_free_list),
                "state_h": self._state_h.detach().clone() if self._state_h is not None else None,
                "state_c": self._state_c.detach().clone() if self._state_c is not None else None,
                "write_cursor": self._write_cursor,
                "occupied_count": self._occupied_count,
                "next_frame_id_seq": self._next_frame_id_seq,
                "total_inserted": self._total_inserted,
                "total_evicted": self._total_evicted,
                "total_transitions": self._total_transitions,
                "dropped_state_snapshots": self._dropped_state_snapshots,
            }
            return {
                "version": self.VERSION,
                "state_layout": STATE_LAYOUT_VERSION,
                "spec": asdict(self._spec),
                "state": payload,
            }

    def load_state_dict(self, state: Mapping) -> None:
        """Validate and atomically restore FrameStore contents and generation history."""
        if (not isinstance(state, Mapping)
                or set(state.keys()) != {"version", "state_layout", "spec", "state"}
                or type(state["version"]) is not int or state["version"] not in (2, self.VERSION)
                or type(state["state_layout"]) is not int or state["state_layout"] != STATE_LAYOUT_VERSION):
            raise ValueError("missing or unsupported frame store state version")
        raw_spec = state["spec"]
        if not isinstance(raw_spec, Mapping) or set(raw_spec.keys()) != set(asdict(self._spec).keys()):
            raise ValueError("invalid saved frame store spec")
        try:
            saved_spec = FrameStoreSpec(**{**raw_spec, "frame_shape": tuple(raw_spec["frame_shape"])})
        except (TypeError, ValueError) as error:
            raise ValueError("invalid saved frame store spec") from error
        if saved_spec != self._spec:
            raise ValueError("incompatible frame store spec")

        data = state["state"]
        if not isinstance(data, Mapping):
            raise ValueError("invalid frame store state payload")
        cap = self._spec.capacity_frames
        h, w = self._spec.frame_shape
        required_arrays = {
            "frames": ((cap, h, w), np.uint8),
            "write_id": ((cap, 16), np.uint8),
            "decision_id": ((cap,), np.int64),
            "occupied": ((cap,), np.bool_),
            "generation": ((cap,), np.int64),
            "frame_id": ((cap,), np.int64),
            "actor_id": ((cap,), np.int32),
            "episode_id": ((cap,), np.int64),
            "segment_id": ((cap,), np.int64),
            "step_id": ((cap,), np.int64),
            "observation_reset": ((cap,), np.bool_),
            "is_terminal_frame": ((cap,), np.bool_),
            "prev_slot": ((cap,), np.int32),
            "prev_gen": ((cap,), np.int64),
            "prev_frame_id": ((cap,), np.int64),
            "next_slot": ((cap,), np.int32),
            "next_gen": ((cap,), np.int64),
            "next_frame_id": ((cap,), np.int64),
            "terminal_next_slot": ((cap,), np.int32),
            "terminal_next_gen": ((cap,), np.int64),
            "terminal_next_frame_id": ((cap,), np.int64),
            "has_transition": ((cap,), np.bool_),
            "action": ((cap,), np.int64),
            "reward": ((cap,), np.float32),
            "terminated": ((cap,), np.bool_),
            "truncated": ((cap,), np.bool_),
            "life_lost": ((cap,), np.bool_),
            "segment_end": ((cap,), np.bool_),
            "autoreset": ((cap,), np.bool_),
            "episode_reset": ((cap,), np.bool_),
            "terminal_obs_available": ((cap,), np.bool_),
            "behavior_source_id": ((cap,), np.int16),
            "behavior_head": ((cap,), np.int32),
            "behavior_policy_version": ((cap,), np.int64),
            "behavior_noise_ref": ((cap,), np.int64),
            "has_state": ((cap,), np.bool_),
            "state_pool_index": ((cap,), np.int32),
            "state_policy_version": ((cap,), np.int64),
        }
        if state["version"] == self.VERSION:
            required_arrays["transition_write_id"] = ((cap, 16), np.uint8)
        scalar_keys = {
            "write_cursor", "occupied_count", "next_frame_id_seq",
            "total_inserted", "total_evicted", "total_transitions",
            "dropped_state_snapshots",
        }
        extra_keys = {"source_vocab", "bootstrap_mask", "state_free_list", "state_h", "state_c"}
        expected_keys = set(required_arrays.keys()) | scalar_keys | extra_keys
        if set(data.keys()) != expected_keys:
            raise ValueError("missing or unexpected keys in saved frame store payload")

        for key, (shape, dtype) in required_arrays.items():
            arr = data[key]
            if not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"invalid frame store array {key!r}")

        for k in scalar_keys:
            if type(data[k]) is not int or data[k] < 0:
                raise ValueError(f"frame store scalar {k!r} must be a nonnegative int")

        occ = data["occupied"]
        occ_count = data["occupied_count"]
        write_cursor = data["write_cursor"]
        next_fid = data["next_frame_id_seq"]
        total_ins = data["total_inserted"]
        total_evict = data["total_evicted"]
        total_trans = data["total_transitions"]
        dropped_states = data["dropped_state_snapshots"]
        int64_max = int(np.iinfo(np.int64).max)

        if not np.isfinite(data["reward"]).all():
            raise ValueError("nonfinite reward in saved frame store")
        if ((data["generation"] < 0) | (data["generation"] >= int64_max)).any():
            raise ValueError("invalid generation in saved frame store")
        if (data["generation"][occ] < 1).any():
            raise ValueError("occupied slot must have generation >= 1")
        if not 0 <= write_cursor < cap:
            raise ValueError("invalid write_cursor in saved frame store")
        if occ_count != int(occ.sum()) or total_ins - total_evict != occ_count or next_fid < total_ins:
            raise ValueError("inconsistent frame store occupancy counters")
        if total_trans < int((occ & data["has_transition"]).sum()) or total_trans > total_ins:
            raise ValueError("inconsistent frame store transition counter")
        if total_ins == 0 and write_cursor != 0:
            raise ValueError("empty frame store must have write_cursor == 0")
        if total_ins > 0 and write_cursor != total_ins % cap:
            raise ValueError("write_cursor disagrees with total_inserted")

        # Validate per-slot invariants for occupied entries.
        occ_fids = data["frame_id"][occ]
        if ((occ_fids < 0) | (occ_fids >= next_fid)).any():
            raise ValueError("occupied frame_id out of range")
        if np.unique(occ_fids).size != int(occ_fids.size):
            raise ValueError("duplicate frame_id among occupied slots")
        for id_key in ("actor_id", "episode_id", "segment_id", "step_id"):
            if (data[id_key][occ] < 0).any():
                raise ValueError(f"negative {id_key} on occupied slot")
        if (occ & data["observation_reset"] & data["is_terminal_frame"]).any():
            raise ValueError("terminal-only frame cannot mark observation_reset")
        if (occ & data["has_transition"] & data["is_terminal_frame"]).any():
            raise ValueError("terminal-only frame cannot carry a transition")
        for link_key in ("prev_slot", "next_slot", "terminal_next_slot"):
            if ((data[link_key] < -1) | (data[link_key] >= cap)).any():
                raise ValueError(f"{link_key} out of range")

        trans_occ = occ & data["has_transition"]
        writes = data["write_id"][occ]
        if not writes.any(axis=1).all() or np.unique(writes.view("V16")).size != occ_count:
            raise ValueError("invalid frame write identities")
        if state["version"] == 2:
            # Old snapshots have no transition identities. Mint them once on
            # migration, preserving frame handles and all replay contents.
            migrated = np.zeros_like(data["write_id"])
            for slot in np.flatnonzero(trans_occ):
                migrated[slot] = np.frombuffer(uuid4().bytes, dtype=np.uint8)
            data = {**data, "transition_write_id": migrated}
            required_arrays["transition_write_id"] = ((cap, 16), np.uint8)
        transitions = data["transition_write_id"]
        live = transitions[trans_occ]
        if (transitions[~trans_occ].any() or not live.any(axis=1).all()
                or np.unique(live.view("V16")).size != len(live)):
            raise ValueError("invalid transition write identities")
        ids = data["decision_id"][trans_occ]
        if ((ids < 0).any() or (ids >= total_trans).any() or np.unique(ids).size != ids.size
                or (data["decision_id"][~trans_occ] != -1).any()):
            raise ValueError("invalid decision identities")
        if trans_occ.any():
            acts = data["action"][trans_occ]
            if ((acts < 0) | (acts >= self._spec.actions)).any():
                raise ValueError("saved action out of range")
            seg_end = data["segment_end"][trans_occ]
            autoreset = data["autoreset"][trans_occ]
            term = data["terminated"][trans_occ]
            trunc = data["truncated"][trans_occ]
            life = data["life_lost"][trans_occ]
            ep_reset = data["episode_reset"][trans_occ]
            term_avail = data["terminal_obs_available"][trans_occ]
            if (not np.array_equal(seg_end, autoreset)
                    or ((term | trunc) & ~ep_reset).any()
                    or (ep_reset & ~autoreset).any()
                    or (seg_end & ~(term | trunc | life)).any()
                    or (term_avail & ~autoreset).any()):
                raise ValueError("invalid boundary flags in saved frame store")
        if (occ & ~data["has_transition"] & (
            data["terminated"] | data["truncated"] | data["life_lost"]
            | data["segment_end"] | data["autoreset"] | data["episode_reset"]
            | data["terminal_obs_available"]
        )).any():
            raise ValueError("non-transition slot cannot carry boundary flags")

        for meta_key in ("behavior_head", "behavior_policy_version", "behavior_noise_ref", "state_policy_version"):
            if (data[meta_key] < -1).any():
                raise ValueError(f"invalid negative {meta_key} in saved frame store")

        vocab = data["source_vocab"]
        if type(vocab) is not list or any(type(item) is not str or not item.strip() for item in vocab):
            raise ValueError("invalid source_vocab in saved frame store")
        if len(vocab) != len(set(vocab)):
            raise ValueError("duplicate entries in source_vocab")
        if ((data["behavior_source_id"] < -1) | (data["behavior_source_id"] >= len(vocab))).any():
            raise ValueError("behavior_source_id out of vocab range")

        bmask = data["bootstrap_mask"]
        if self._spec.bootstrap_heads is not None:
            if (not isinstance(bmask, np.ndarray) or bmask.dtype != np.bool_
                    or bmask.shape != (cap, self._spec.bootstrap_heads)):
                raise ValueError("invalid bootstrap_mask in saved frame store")
        elif bmask is not None:
            raise ValueError("unexpected bootstrap_mask in saved frame store")

        state_h = data["state_h"]
        state_c = data["state_c"]
        free_list = data["state_free_list"]
        if type(free_list) is not list or any(type(x) is not int for x in free_list):
            raise ValueError("invalid state_free_list in saved frame store")
        if (data["has_state"] & ~trans_occ).any():
            raise ValueError("has_state requires an occupied transition slot")
        if self._spec.states_enabled:
            pool_cap = self.state_pool_capacity
            expected_shape = (pool_cap, self._spec.layers, self._spec.hidden)
            expected_dtype = _STATE_NUMPY_DTYPES[self._spec.state_dtype]
            for label, tensor, required in (("state_h", state_h, True), ("state_c", state_c, self._spec.cell == "LSTM")):
                if required:
                    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                            or tensor.layout != torch.strided
                            or tensor.shape != expected_shape or tensor.dtype != expected_dtype
                            or not torch.isfinite(tensor).all()):
                        raise ValueError(f"invalid {label} in saved frame store")
                elif tensor is not None:
                    raise ValueError(f"unexpected {label} for GRU frame store")
            used_slots = np.nonzero(occ & data["has_state"])[0]
            used_indices = data["state_pool_index"][used_slots]
            if ((used_indices < 0) | (used_indices >= pool_cap)).any():
                raise ValueError("state_pool_index out of range")
            if len(set(used_indices.tolist())) != int(used_indices.size):
                raise ValueError("duplicate state_pool_index in saved frame store")
            if self._spec.state_snapshot_stride > 1 or pool_cap < cap:
                if (len(set(free_list)) != len(free_list)
                        or any(not 0 <= x < pool_cap for x in free_list)
                        or (set(free_list) & set(used_indices.tolist()))
                        or len(free_list) + int(used_indices.size) != pool_cap):
                    raise ValueError("inconsistent state_free_list in saved frame store")
            else:
                if free_list:
                    raise ValueError("unexpected state_free_list entries for dense state pool")
                if not np.array_equal(used_indices, used_slots):
                    raise ValueError("dense state pool requires state_pool_index[slot] == slot")
        elif state_h is not None or state_c is not None or free_list or data["has_state"].any():
            raise ValueError("unexpected recurrent state payload when states are disabled")

        with self._lock:
            for key in required_arrays:
                setattr(self, f"_{key}", data[key].copy())
            self._source_vocab = list(vocab)
            self._source_to_id = {name: idx for idx, name in enumerate(self._source_vocab)}
            self._bootstrap_mask = bmask.copy() if bmask is not None else None
            self._state_free_list = list(free_list)
            self._state_h = state_h.detach().clone() if state_h is not None else None
            self._state_c = state_c.detach().clone() if state_c is not None else None
            self._write_cursor = write_cursor
            self._occupied_count = occ_count
            self._next_frame_id_seq = next_fid
            self._total_inserted = total_ins
            self._total_evicted = total_evict
            self._total_transitions = total_trans
            self._dropped_state_snapshots = dropped_states
            self._epoch += 1
