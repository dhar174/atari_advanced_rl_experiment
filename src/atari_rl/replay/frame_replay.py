"""Unified frame-addressed replay store and deterministic uniform sampler."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
import torch

from ..actors.boundaries import ActorBoundary
from ..actors.collector import ActorStep
from ..recurrent_replay import ReplayWindow
from .frame_store import CAPACITY_UNIT, FrameStore, FrameStoreSpec
from .legacy import _cpu_tensor
from .materializer import FrameReplayBatch, SequenceMaterializer, StackPadMode, StagingPool
from .refs import FrameRef, OverwriteRaceError, SequenceStartRef, StaleReferenceError
from .sequence_index import BoundaryPolicy, SequenceIndex, StackBoundary

if TYPE_CHECKING:
    from ..learners.recurrent_learner import Counters


@dataclass(frozen=True, kw_only=True)
class FrameReplaySpec:
    """Complete configuration for frame-addressed recurrent replay."""

    capacity_frames: int
    frame_shape: tuple[int, int]
    actions: int
    window: ReplayWindow
    capacity_unit: Literal["unique_frames"] = CAPACITY_UNIT
    stack_size: int = 4
    stack_pad_mode: StackPadMode = "zero"
    stack_boundary: StackBoundary = "segment"
    boundary_policy: BoundaryPolicy = "pad_and_mask"
    start_stride: int = 1
    cell: Literal["GRU", "LSTM"] | None = None
    layers: int = 1
    hidden: int = 1
    state_dtype: Literal["float32", "float16", "bfloat16", "float64"] = "float32"
    state_snapshot_stride: int = 1
    state_pool_capacity: int | None = None
    bootstrap_heads: int | None = None
    require_pre_state: bool = True
    allow_open_tail: bool = False
    max_inflight_batches: int = 2
    default_batch_size: int = 1
    max_batch_size: int = 64
    pin_memory: bool = False
    max_resample_retries: int = 8

    def __post_init__(self) -> None:
        # Validate store & index sub-configs immediately.
        self.to_store_spec()
        if not isinstance(self.window, ReplayWindow):
            raise ValueError("expected a ReplayWindow")
        if type(self.stack_size) is not int or self.stack_size < 1:
            raise ValueError("stack_size must be a positive integer")
        if self.stack_pad_mode not in ("zero", "repeat_first"):
            raise ValueError("stack_pad_mode must be 'zero' or 'repeat_first'")
        if self.stack_boundary not in ("segment", "episode"):
            raise ValueError("stack_boundary must be 'segment' or 'episode'")
        if self.boundary_policy not in ("pad_and_mask", "exclude_incomplete"):
            raise ValueError("boundary_policy must be 'pad_and_mask' or 'exclude_incomplete'")
        if type(self.start_stride) is not int or self.start_stride < 1:
            raise ValueError("start_stride must be a positive integer")
        if type(self.max_inflight_batches) is not int or self.max_inflight_batches < 1:
            raise ValueError("max_inflight_batches must be a positive integer")
        if type(self.default_batch_size) is not int or self.default_batch_size < 1:
            raise ValueError("default_batch_size must be a positive integer")
        if type(self.max_batch_size) is not int or self.max_batch_size < self.default_batch_size:
            raise ValueError("max_batch_size must cover default_batch_size")
        if type(self.pin_memory) is not bool:
            raise ValueError("pin_memory must be boolean")
        if type(self.max_resample_retries) is not int or self.max_resample_retries < 0:
            raise ValueError("max_resample_retries must be a nonnegative integer")

    def to_store_spec(self) -> FrameStoreSpec:
        return FrameStoreSpec(
            capacity_frames=self.capacity_frames,
            capacity_unit=self.capacity_unit,
            frame_shape=self.frame_shape,
            actions=self.actions,
            cell=self.cell,
            layers=self.layers,
            hidden=self.hidden,
            state_dtype=self.state_dtype,
            state_snapshot_stride=self.state_snapshot_stride,
            state_pool_capacity=self.state_pool_capacity,
            bootstrap_heads=self.bootstrap_heads,
        )


@dataclass
class _LaneCursor:
    actor_id: int
    open_frontier_ref: FrameRef | None = None
    last_decision_ref: FrameRef | None = None
    last_step_id: int | None = None
    last_episode_id: int | None = None
    last_segment_id: int | None = None
    last_boundary_segment_end: bool = False
    last_boundary_episode_reset: bool = False
    last_post_state_policy_version: int | None = None
    segment_step: int = 0


class FrameReplayStore:
    """Frame-addressed recurrent replay wrapping FrameStore, SequenceIndex, and StagingPool."""

    VERSION: ClassVar[int] = 1

    def __init__(
        self,
        spec: FrameReplaySpec,
        *,
        before_revalidate: Callable[[], None] | None = None,
    ):
        if not isinstance(spec, FrameReplaySpec):
            raise ValueError("expected a FrameReplaySpec")
        self._spec = spec
        self._store = FrameStore(spec.to_store_spec())
        self._index = SequenceIndex(
            self._store,
            window=spec.window,
            stack_size=spec.stack_size,
            stack_boundary=spec.stack_boundary,
            boundary_policy=spec.boundary_policy,
            start_stride=spec.start_stride,
            require_pre_state=spec.require_pre_state,
            allow_open_tail=spec.allow_open_tail,
        )
        t_obs = spec.window.transitions + 1
        h, w = spec.frame_shape
        self._staging_pool = StagingPool(
            batch_shape=(spec.default_batch_size, t_obs, spec.stack_size, h, w),
            max_inflight_batches=spec.max_inflight_batches,
            max_batch_size=spec.max_batch_size,
            pin_memory=spec.pin_memory,
        )
        self._materializer = SequenceMaterializer(
            self._store,
            self._index,
            stack_pad_mode=spec.stack_pad_mode,
            staging_pool=self._staging_pool,
            before_revalidate=before_revalidate,
        )
        self._lanes: dict[int, _LaneCursor] = {}

    @property
    def spec(self) -> FrameReplaySpec:
        return self._spec

    @property
    def store(self) -> FrameStore:
        return self._store

    @property
    def index(self) -> SequenceIndex:
        return self._index

    @property
    def staging_pool(self) -> StagingPool:
        return self._staging_pool

    @property
    def materializer(self) -> SequenceMaterializer:
        return self._materializer

    @property
    def capacity_frames(self) -> int:
        return self._store.capacity_frames

    @property
    def capacity_unit(self) -> str:
        return self._store.capacity_unit

    @property
    def occupied_frames(self) -> int:
        return self._store.occupied_frames

    @property
    def valid_start_count(self) -> int:
        return self._index.valid_start_count

    def __len__(self) -> int:
        """Number of currently valid recurrent sequence starts (NOT physical capacity)."""
        return self._index.valid_start_count

    def __getitem__(self, valid_pos: int) -> SequenceStartRef:
        return self._index.get_start_ref(valid_pos)

    def _extract_raw_frame(self, obs: np.ndarray, label: str) -> np.ndarray:
        if not isinstance(obs, np.ndarray) or obs.dtype != np.uint8:
            raise ValueError(f"{label} must be a uint8 NumPy array")
        h, w = self._spec.frame_shape
        if obs.shape == (h, w):
            return obs
        if obs.shape == (self._spec.stack_size, h, w):
            return obs[-1]
        raise ValueError(
            f"{label} must have raw shape {(h, w)} or stacked shape {(self._spec.stack_size, h, w)}"
        )

    def _append_frame_indexed(
        self,
        frame: np.ndarray,
        *,
        actor_id: int,
        episode_id: int,
        segment_id: int,
        step_id: int,
        observation_reset: bool,
        is_terminal_frame: bool,
        prev_ref: FrameRef | None,
        segment_step: int | None,
        notify: bool = True,
    ) -> tuple[FrameRef, int]:
        affected_holder: list[set[int]] = []

        def on_evict(notice):
            affected_holder.append(self._index.prepare_eviction(notice))

        ref, _ = self._store.append_frame(
            frame,
            actor_id=actor_id,
            episode_id=episode_id,
            segment_id=segment_id,
            step_id=step_id,
            observation_reset=observation_reset,
            is_terminal_frame=is_terminal_frame,
            prev_ref=prev_ref,
            before_evict=on_evict,
        )
        published = 0
        if affected_holder:
            published += self._index.finalize_eviction(affected_holder[0])
        if notify:
            published += self._index.notify_slot_updated(ref.slot, segment_step=segment_step, forward_hops=0)
        elif segment_step is not None:
            self._index.record_segment_step(ref.slot, segment_step)
        return ref, published

    def _build_expected_stack_preview_unlocked(
        self,
        raw_frame: np.ndarray,
        *,
        obs_slot: int | None,
        prev_link: FrameRef | None,
        is_reset: bool,
    ) -> np.ndarray:
        """Build expected [C, H, W] stack read-only without mutating FrameStore."""
        c = self._spec.stack_size
        h, w = self._spec.frame_shape
        result = np.zeros((c, h, w), dtype=np.uint8)
        touched: dict[int, tuple[int, int]] = {}
        if obs_slot is not None:
            ch_slots, ch_pad = self._materializer._build_stack_indices_unlocked(obs_slot, touched)
            stack = self._store._frames[ch_slots].copy()
            if any(ch_pad):
                stack[np.asarray(ch_pad, dtype=bool)] = 0
            return stack

        result[-1] = raw_frame
        if c == 1:
            return result
        same_segment = self._spec.stack_boundary == "segment"
        if (prev_link is None) or (same_segment and is_reset):
            if self._spec.stack_pad_mode == "repeat_first":
                result[:-1] = raw_frame
            return result

        # Shift predecessor's (C - 1) newest frames left and append raw_frame at channel -1.
        ch_slots, ch_pad = self._materializer._build_stack_indices_unlocked(prev_link.slot, touched)
        prev_stack = self._store._frames[ch_slots].copy()
        if any(ch_pad):
            prev_stack[np.asarray(ch_pad, dtype=bool)] = 0
        if self._spec.stack_pad_mode == "repeat_first":
            # Existing repeat_first fill on prev_stack already holds oldest frame.
            result[:-1] = prev_stack[1:]
        else:
            result[:-1] = prev_stack[1:]
        return result

    def _verify_actor_stack_parity(self, obs_ref: FrameRef, expected_stack: np.ndarray) -> None:
        if expected_stack.shape != (self._spec.stack_size, *self._spec.frame_shape):
            return
        touched: dict[int, tuple[int, int]] = {}
        with self._store.lock:
            ch_slots, ch_pad = self._materializer._build_stack_indices_unlocked(obs_ref.slot, touched)
            reconstructed = self._store._frames[ch_slots].copy()
            if any(ch_pad):
                reconstructed[np.asarray(ch_pad, dtype=bool)] = 0
        if not np.array_equal(reconstructed, expected_stack):
            raise ValueError("reconstructed frame stack disagrees with actor-visible observation")

    def _normalize_noise_ref(self, behavior: Mapping) -> int | None:
        raw = behavior.get("noise_ref")
        if raw is None:
            return None
        if isinstance(raw, bool):
            raise ValueError("behavior noise_ref must be a nonnegative integer or None")
        if isinstance(raw, np.integer):
            return int(raw)
        if type(raw) is int:
            return raw
        raise ValueError("behavior noise_ref must be a nonnegative integer or None")

    def _prepare_step_unlocked(
        self,
        step: ActorStep,
        *,
        staged_lanes: dict[int, _LaneCursor],
        bootstrap_mask: np.ndarray | None,
        verify_stack_parity: bool,
    ) -> dict:
        if not isinstance(step.boundary, ActorBoundary):
            raise ValueError("ActorStep.boundary must be an ActorBoundary")
        boundary = step.boundary
        if boundary.terminated != step.terminated or boundary.truncated != step.truncated:
            raise ValueError("ActorStep boundary disagrees with terminated/truncated flags")
        if step.terminal_observation is not None and not boundary.autoreset:
            raise ValueError("terminal_observation requires autoreset boundary")
        for name in ("actor_id", "episode_id", "segment_id", "step_id"):
            val = getattr(step, name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if step.actor_id > int(np.iinfo(np.int32).max):
            raise ValueError("actor_id exceeds int32 range")
        int64_max = int(np.iinfo(np.int64).max)
        for name in ("episode_id", "segment_id", "step_id"):
            if getattr(step, name) > int64_max:
                raise ValueError(f"{name} exceeds int64 range")
        if type(step.observation_reset) is not bool:
            raise ValueError("step.observation_reset must be boolean")

        raw_obs = self._extract_raw_frame(step.observation, "step.observation")
        raw_next = self._extract_raw_frame(step.next_observation, "step.next_observation")
        raw_term = (
            self._extract_raw_frame(step.terminal_observation, "step.terminal_observation")
            if step.terminal_observation is not None else None
        )

        noise_ref = self._normalize_noise_ref(step.behavior)
        behavior_policy_version = step.behavior.get("policy_version")
        behavior_source = step.behavior.get("source")
        behavior_head = step.behavior.get("head")

        prev_cursor = staged_lanes.get(step.actor_id)
        cursor = _LaneCursor(actor_id=step.actor_id) if prev_cursor is None else _LaneCursor(
            actor_id=prev_cursor.actor_id,
            open_frontier_ref=prev_cursor.open_frontier_ref,
            last_decision_ref=prev_cursor.last_decision_ref,
            last_step_id=prev_cursor.last_step_id,
            last_episode_id=prev_cursor.last_episode_id,
            last_segment_id=prev_cursor.last_segment_id,
            last_boundary_segment_end=prev_cursor.last_boundary_segment_end,
            last_boundary_episode_reset=prev_cursor.last_boundary_episode_reset,
            last_post_state_policy_version=prev_cursor.last_post_state_policy_version,
            segment_step=prev_cursor.segment_step,
        )

        flush_prior_frontier: FrameRef | None = None
        if cursor.last_step_id is not None:
            if step.step_id != cursor.last_step_id + 1:
                raise ValueError(f"decision gap for actor {step.actor_id}")
            assert cursor.last_segment_id is not None and cursor.last_episode_id is not None
            following_seg = cursor.last_segment_id + int(cursor.last_boundary_segment_end)
            following_ep = cursor.last_episode_id + int(cursor.last_boundary_episode_reset)
            extra_resets = step.segment_id - following_seg
            if extra_resets > 0 and step.episode_id == following_ep + extra_resets and step.observation_reset:
                is_new_segment = True
                if cursor.open_frontier_ref is not None and self._store.is_alive(cursor.open_frontier_ref):
                    flush_prior_frontier = cursor.open_frontier_ref
            elif (extra_resets != 0 or step.episode_id != following_ep
                  or step.observation_reset != cursor.last_boundary_segment_end):
                raise ValueError(f"inconsistent episode, segment or reset for actor {step.actor_id}")
            else:
                is_new_segment = cursor.last_boundary_segment_end
        else:
            if not step.observation_reset:
                raise ValueError(f"first step for actor {step.actor_id} must mark observation_reset=True")
            is_new_segment = True

        # State producing policy version: previous decision's version inside a live segment,
        # else the current step's policy version at a fresh segment reset.
        state_policy_version = (
            behavior_policy_version
            if is_new_segment
            else cursor.last_post_state_policy_version
        )
        self._store.validate_transition_fields(
            action=step.action,
            reward=step.reward,
            boundary=boundary,
            terminal_obs_available=(raw_term is not None),
            behavior_source=behavior_source,  # type: ignore[arg-type]
            behavior_head=behavior_head,  # type: ignore[arg-type]
            behavior_policy_version=behavior_policy_version,  # type: ignore[arg-type]
            behavior_noise_ref=noise_ref,
            pre_state=step.pre_state if self._spec.cell is not None else None,
            state_policy_version=state_policy_version,  # type: ignore[arg-type]
            bootstrap_mask=bootstrap_mask,
        )
        self._store._check_source_unlocked(behavior_source)  # type: ignore[arg-type]

        reuse_frontier = (
            not is_new_segment
            and cursor.open_frontier_ref is not None
            and self._store.is_alive(cursor.open_frontier_ref)
        )
        if reuse_frontier:
            assert cursor.open_frontier_ref is not None
            if not self._store.frame_matches(cursor.open_frontier_ref, raw_obs):
                raise ValueError(f"observation disagrees with previous successor for actor {step.actor_id}")
            seg_step = cursor.segment_step
            prev_link: FrameRef | None = None
        else:
            prev_link = None
            if (is_new_segment and self._spec.stack_boundary == "episode"
                    and cursor.last_decision_ref is not None
                    and cursor.last_episode_id == step.episode_id
                    and not cursor.last_boundary_episode_reset):
                prev_link = cursor.last_decision_ref
            seg_step = 0 if is_new_segment else cursor.segment_step

        # Keep the missing predecessor as a broken link. Only genuine episode
        # starts may use stack padding, even when the recurrent state resets.
        evicted_prev = None
        if prev_link is not None and not self._store.is_alive(prev_link):
            evicted_prev, prev_link = prev_link, None

        if verify_stack_parity:
            if evicted_prev is not None and self._spec.stack_size > 1 and step.observation.ndim == 3:
                raise StaleReferenceError("cannot verify stack after visual predecessor eviction")
            if step.observation.shape == (self._spec.stack_size, *self._spec.frame_shape):
                expected = self._build_expected_stack_preview_unlocked(
                    raw_obs,
                    obs_slot=(cursor.open_frontier_ref.slot if reuse_frontier and cursor.open_frontier_ref else None),
                    prev_link=prev_link,
                    is_reset=step.observation_reset,
                )
                if not np.array_equal(expected, step.observation):
                    raise ValueError("reconstructed frame stack disagrees with actor-visible observation")
            if raw_term is not None and step.terminal_observation is not None:
                if step.terminal_observation.shape == (self._spec.stack_size, *self._spec.frame_shape):
                    obs_stack = self._build_expected_stack_preview_unlocked(
                        raw_obs,
                        obs_slot=(cursor.open_frontier_ref.slot if reuse_frontier and cursor.open_frontier_ref else None),
                        prev_link=prev_link,
                        is_reset=step.observation_reset,
                    )
                    expected_term = np.zeros_like(obs_stack)
                    expected_term[-1] = raw_term
                    if self._spec.stack_size > 1:
                        expected_term[:-1] = obs_stack[1:]
                    if not np.array_equal(expected_term, step.terminal_observation):
                        raise ValueError("reconstructed terminal frame stack disagrees with actor-visible observation")

        staged_lanes[step.actor_id] = cursor
        return {
            "step": step,
            "boundary": boundary,
            "raw_obs": raw_obs,
            "raw_next": raw_next,
            "raw_term": raw_term,
            "noise_ref": noise_ref,
            "behavior_source": behavior_source,
            "behavior_head": behavior_head,
            "behavior_policy_version": behavior_policy_version,
            "state_policy_version": state_policy_version,
            "bootstrap_mask": bootstrap_mask,
            "reuse_frontier": reuse_frontier,
            "prev_link": prev_link,
            "evicted_prev": evicted_prev,
            "seg_step": seg_step,
            "flush_prior_frontier": flush_prior_frontier,
            "cursor": cursor,
        }

    def _commit_prepared_step_unlocked(self, prepared: dict) -> int:
        step: ActorStep = prepared["step"]
        boundary: ActorBoundary = prepared["boundary"]
        raw_obs: np.ndarray = prepared["raw_obs"]
        raw_next: np.ndarray = prepared["raw_next"]
        raw_term: np.ndarray | None = prepared["raw_term"]
        cursor: _LaneCursor = prepared["cursor"]
        seg_step: int = prepared["seg_step"]
        published = 0

        flush_ref: FrameRef | None = prepared["flush_prior_frontier"]
        if flush_ref is not None and self._store.is_alive(flush_ref):
            published += self._index.mark_open_tail_flushed(flush_ref.slot)

        if prepared["reuse_frontier"] and cursor.open_frontier_ref is not None and self._store.is_alive(cursor.open_frontier_ref):
            obs_ref = cursor.open_frontier_ref
        else:
            obs_ref, pub = self._append_frame_indexed(
                raw_obs,
                actor_id=step.actor_id,
                episode_id=step.episode_id,
                segment_id=step.segment_id,
                step_id=step.step_id,
                observation_reset=step.observation_reset,
                is_terminal_frame=False,
                prev_ref=prepared["prev_link"],
                segment_step=seg_step,
                notify=False,
            )
            published += pub
            missing = prepared["evicted_prev"]
            if missing is not None:
                # The new observation has no transition yet and cannot be indexed.
                slot = obs_ref.slot
                self._store._prev_slot[slot] = missing.slot
                self._store._prev_gen[slot] = missing.generation
                self._store._prev_frame_id[slot] = missing.frame_id

        self._store.attach_transition(
            obs_ref,
            action=step.action,
            reward=step.reward,
            boundary=boundary,
            terminal_obs_available=(raw_term is not None),
            behavior_source=prepared["behavior_source"],
            behavior_head=prepared["behavior_head"],
            behavior_policy_version=prepared["behavior_policy_version"],
            behavior_noise_ref=prepared["noise_ref"],
            pre_state=step.pre_state if self._spec.cell is not None else None,
            state_policy_version=prepared["state_policy_version"],
            bootstrap_mask=prepared["bootstrap_mask"],
            segment_step=seg_step,
            always_snapshot=step.observation_reset,
        )

        # Append successor/terminal frame before notifying index so flushed starts do not churn.
        if boundary.segment_end:
            if raw_term is not None:
                _, pub = self._append_frame_indexed(
                    raw_term,
                    actor_id=step.actor_id,
                    episode_id=step.episode_id,
                    segment_id=step.segment_id,
                    step_id=step.step_id + 1,
                    observation_reset=False,
                    is_terminal_frame=True,
                    prev_ref=obs_ref,
                    segment_step=seg_step + 1,
                    notify=False,
                )
                published += pub
            published += self._index.notify_slot_updated(obs_ref.slot, segment_step=seg_step, forward_hops=0)
            cursor.open_frontier_ref = None
            cursor.segment_step = 0
            cursor.last_post_state_policy_version = None
        else:
            frontier_ref, pub = self._append_frame_indexed(
                raw_next,
                actor_id=step.actor_id,
                episode_id=step.episode_id,
                segment_id=step.segment_id,
                step_id=step.step_id + 1,
                observation_reset=False,
                is_terminal_frame=False,
                prev_ref=obs_ref,
                segment_step=seg_step + 1,
                notify=False,
            )
            published += pub
            published += self._index.notify_slot_updated(frontier_ref.slot, segment_step=seg_step + 1, forward_hops=0)
            cursor.open_frontier_ref = frontier_ref
            cursor.segment_step = seg_step + 1
            pol_ver = prepared["behavior_policy_version"]
            cursor.last_post_state_policy_version = pol_ver if type(pol_ver) is int else None

        cursor.last_decision_ref = obs_ref
        cursor.last_step_id = step.step_id
        cursor.last_episode_id = step.episode_id
        cursor.last_segment_id = step.segment_id
        cursor.last_boundary_segment_end = boundary.segment_end
        cursor.last_boundary_episode_reset = boundary.episode_reset
        self._lanes[step.actor_id] = cursor
        return published

    def _preflight_writes_unlocked(self, prepared_steps: list[dict]) -> None:
        """Simulate the bounded set of physical writes before publishing any lane."""
        s = self._store
        limit = int(np.iinfo(np.int64).max)
        self._index._preflight_publications_unlocked(len(prepared_steps))
        cursor = s.write_cursor
        generations: dict[int, int] = {}
        sources: set[str] = set()
        count = 0
        for prepared in prepared_steps:
            step = prepared["step"]
            source = prepared["behavior_source"]
            if source is not None and source not in s._source_to_id:
                sources.add(source)
            lane = prepared["cursor"]
            required = lane.open_frontier_ref if prepared["reuse_frontier"] else prepared["prev_link"]
            if required is not None and required.slot in generations:
                raise StaleReferenceError("earlier lane would evict a required frame within this tick")
            successor = not step.boundary.segment_end or prepared["raw_term"] is not None
            if successor and (step.step_id >= limit or prepared["seg_step"] >= limit):
                raise ValueError("successor exceeds int64 range")
            for _ in range(int(not prepared["reuse_frontier"]) + int(successor)):
                generation = generations.get(cursor, int(s._generation[cursor])) + 1
                if generation >= limit:
                    raise OverflowError("generation counter exhausted during tick")
                generations[cursor] = generation
                cursor = (cursor + 1) % s.capacity_frames
                count += 1
        if s.next_frame_id + count > limit:
            raise OverflowError("frame_id counter exhausted during tick")
        if len(s._source_vocab) + len(sources) > np.iinfo(np.int16).max:
            raise ValueError("behavior source vocabulary exceeded int16 limit")

    def validate_actor_session(self, actor_ids: Sequence[int], fresh_episodes: Mapping[int, int]) -> None:
        """Require a fresh reset above each reused actor's episode high-water mark."""
        with self._store.lock:
            for actor_id in actor_ids:
                previous = self._lanes.get(actor_id)
                if previous is None:
                    continue
                episode = fresh_episodes.get(actor_id)
                if (episode is None or previous.last_episode_id is None
                        or episode <= previous.last_episode_id):
                    raise ValueError(
                        f"actor_ids already present in replay require a reset into a newer episode ({actor_id})"
                    )

    def append_tick(
        self,
        records: Sequence[ActorStep],
        *,
        bootstrap_masks: np.ndarray | None = None,
        verify_stack_parity: bool = False,
        new_session: bool = False,
    ) -> int:
        """Validate the entire vector tick before committing under store.lock.

        Validation errors (including mid-tick lane failures, stack parity errors,
        or invalid actions/rewards/boundaries) raise before any ring slot, index
        entry, or lane cursor is mutated.
        """
        steps = tuple(records)
        if not steps:
            return 0
        if self._spec.bootstrap_heads is not None and bootstrap_masks is None:
            raise ValueError("configured bootstrap heads require explicit bootstrap_masks")
        if bootstrap_masks is not None:
            if self._spec.bootstrap_heads is None:
                raise ValueError("bootstrap_masks supplied when FrameReplaySpec.bootstrap_heads is None")
            if (not isinstance(bootstrap_masks, np.ndarray) or bootstrap_masks.dtype != np.bool_
                    or bootstrap_masks.shape != (len(steps), self._spec.bootstrap_heads)):
                raise ValueError(f"bootstrap_masks must be bool [{len(steps)}, {self._spec.bootstrap_heads}]")

        published = 0
        with self._store.lock:
            staged_lanes = dict(self._lanes)
            if new_session:
                if any(s.step_id != 0 or not s.observation_reset for s in steps):
                    raise ValueError("new sessions require a reset at decision zero")
                starts = {s.actor_id: s.episode_id for s in steps}
                self.validate_actor_session(tuple(starts), starts)
                for actor_id in starts:
                    staged_lanes.pop(actor_id, None)
            seen_actors: set[int] = set()
            prepared_steps = []
            for idx, step in enumerate(steps):
                if step.actor_id in seen_actors:
                    raise ValueError(f"duplicate actor_id {step.actor_id} within a single tick")
                seen_actors.add(step.actor_id)
                mask = bootstrap_masks[idx] if bootstrap_masks is not None else None
                prepared_steps.append(
                    self._prepare_step_unlocked(
                        step,
                        staged_lanes=staged_lanes,
                        bootstrap_mask=mask,
                        verify_stack_parity=verify_stack_parity,
                    )
                )
                if new_session and step.actor_id in self._lanes:
                    # Close any saved short tail without linking it to the fresh episode.
                    prepared_steps[-1]["flush_prior_frontier"] = self._lanes[step.actor_id].open_frontier_ref
            self._preflight_writes_unlocked(prepared_steps)
            for prepared in prepared_steps:
                published += self._commit_prepared_step_unlocked(prepared)
        return published

    def append(self, item: ActorStep) -> None:
        self.append_tick((item,))

    def drain(self) -> int:
        """Flush open lane frontiers so pending learning decisions become sampleable."""
        published = 0
        with self._store.lock:
            self._index._preflight_publications_unlocked(0)
            for cursor in self._lanes.values():
                if cursor.open_frontier_ref is not None and self._store.is_alive(cursor.open_frontier_ref):
                    published += self._index.mark_open_tail_flushed(cursor.open_frontier_ref.slot)
        return published

    def validate_history(self, counters: "Counters") -> None:
        """Check replay occupancy and monotonic publication counters against learner counters."""
        with self._store.lock:
            if self._store.total_transitions != counters.real_agent_decisions:
                raise ValueError("frame replay decisions disagree with learner counters")
            if self._store.total_transitions > self._store.total_inserted:
                raise ValueError("frame replay decisions exceed inserted frames")
            if self._index.published_starts != counters.collected_sequences:
                raise ValueError("frame replay published starts disagree with learner counters")
            if counters.collected_sequences > counters.real_agent_decisions:
                raise ValueError("published sequence starts exceed real agent decisions")
            if self._index.valid_start_count > counters.collected_sequences:
                raise ValueError("valid sequence starts exceed published starts")

    def memory_report(self):
        from .accounting import build_memory_report
        return build_memory_report(self)

    def storage_report(self) -> dict:
        from .accounting import build_storage_report
        return build_storage_report(self)

    def state_dict(self) -> dict:
        with self._store.lock:
            lanes_payload = []
            for actor_id in sorted(self._lanes):
                c = self._lanes[actor_id]
                lanes_payload.append({
                    "actor_id": c.actor_id,
                    "open_frontier_ref": asdict(c.open_frontier_ref) if c.open_frontier_ref is not None else None,
                    "last_decision_ref": asdict(c.last_decision_ref) if c.last_decision_ref is not None else None,
                    "last_step_id": c.last_step_id,
                    "last_episode_id": c.last_episode_id,
                    "last_segment_id": c.last_segment_id,
                    "last_boundary_segment_end": c.last_boundary_segment_end,
                    "last_boundary_episode_reset": c.last_boundary_episode_reset,
                    "last_post_state_policy_version": c.last_post_state_policy_version,
                    "segment_step": c.segment_step,
                })
            return {
                "version": self.VERSION,
                "spec": asdict(self._spec),
                "store": self._store.state_dict(),
                "index": self._index.state_dict(),
                "lanes": lanes_payload,
            }

    @staticmethod
    def _parse_lane_cursors(raw_lanes: object) -> dict[int, _LaneCursor]:
        if type(raw_lanes) is not list:
            raise ValueError("invalid saved lane cursors")
        expected_keys = {
            "actor_id", "open_frontier_ref", "last_decision_ref",
            "last_step_id", "last_episode_id", "last_segment_id",
            "last_boundary_segment_end", "last_boundary_episode_reset",
            "last_post_state_policy_version", "segment_step",
        }
        lanes: dict[int, _LaneCursor] = {}
        for entry in raw_lanes:
            if not isinstance(entry, Mapping) or set(entry.keys()) != expected_keys:
                raise ValueError("invalid lane cursor entry")
            actor_id = entry["actor_id"]
            seg_step = entry["segment_step"]
            if type(actor_id) is not int or actor_id < 0 or actor_id > int(np.iinfo(np.int32).max):
                raise ValueError("invalid lane actor_id")
            if actor_id in lanes:
                raise ValueError(f"duplicate lane actor_id {actor_id}")
            if type(seg_step) is not int or seg_step < 0:
                raise ValueError("invalid lane segment_step")
            for bkey in ("last_boundary_segment_end", "last_boundary_episode_reset"):
                if type(entry[bkey]) is not bool:
                    raise ValueError(f"lane {bkey} must be boolean")
            if entry["last_boundary_episode_reset"] and not entry["last_boundary_segment_end"]:
                raise ValueError("last_boundary_episode_reset requires last_boundary_segment_end")
            for ikey in ("last_step_id", "last_episode_id", "last_segment_id", "last_post_state_policy_version"):
                val = entry[ikey]
                if val is not None and (type(val) is not int or val < 0):
                    raise ValueError(f"lane {ikey} must be a nonnegative int or None")

            def _parse_ref(obj: object, label: str) -> FrameRef | None:
                if obj is None:
                    return None
                if not isinstance(obj, Mapping):
                    raise ValueError(f"lane {label} must be a mapping or None")
                try:
                    return FrameRef(**obj)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid lane {label}: {exc}") from exc

            open_ref = _parse_ref(entry["open_frontier_ref"], "open_frontier_ref")
            last_ref = _parse_ref(entry["last_decision_ref"], "last_decision_ref")
            if entry["last_boundary_segment_end"] and open_ref is not None:
                raise ValueError("segment-ending lane cannot have an open_frontier_ref")
            lanes[actor_id] = _LaneCursor(
                actor_id=actor_id,
                open_frontier_ref=open_ref,
                last_decision_ref=last_ref,
                last_step_id=entry["last_step_id"],
                last_episode_id=entry["last_episode_id"],
                last_segment_id=entry["last_segment_id"],
                last_boundary_segment_end=entry["last_boundary_segment_end"],
                last_boundary_episode_reset=entry["last_boundary_episode_reset"],
                last_post_state_policy_version=entry["last_post_state_policy_version"],
                segment_step=seg_step,
            )
        return lanes

    def load_state_dict(self, state: Mapping) -> None:
        if (not isinstance(state, Mapping)
                or set(state.keys()) != {"version", "spec", "store", "index", "lanes"}
                or type(state["version"]) is not int or state["version"] != self.VERSION):
            raise ValueError("missing or unsupported frame replay store version")
        raw_spec = state["spec"]
        if not isinstance(raw_spec, Mapping) or set(raw_spec.keys()) != set(asdict(self._spec).keys()):
            raise ValueError("invalid saved frame replay spec")
        try:
            saved_spec = FrameReplaySpec(**{
                **raw_spec,
                "frame_shape": tuple(raw_spec["frame_shape"]),
                "window": ReplayWindow(**raw_spec["window"]),
            })
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid saved frame replay spec") from error
        if saved_spec != self._spec:
            raise ValueError("incompatible frame replay spec")

        # Validate lanes strictly BEFORE snapshotting/mutating store and index.
        lanes = self._parse_lane_cursors(state["lanes"])

        with self._store.lock:
            prev_store_state = self._store.state_dict()
            prev_index_state = self._index.state_dict()
            try:
                self._store.load_state_dict(state["store"])
                self._index.load_state_dict(state["index"])
                s = self._store
                retained = np.unique(s._actor_id[s._occupied])
                if any(int(actor_id) not in lanes for actor_id in retained):
                    raise ValueError("missing lane for retained actor")
                for actor_id, cursor in lanes.items():
                    decision = cursor.last_decision_ref
                    if (decision is None or cursor.last_step_id is None
                            or decision.episode_id != cursor.last_episode_id
                            or decision.segment_id != cursor.last_segment_id):
                        raise ValueError("lane namespace disagrees with last decision")
                    for ref in (cursor.open_frontier_ref, cursor.last_decision_ref):
                        if ref is None:
                            continue
                        if not 0 <= ref.slot < self.capacity_frames:
                            raise ValueError("lane reference slot out of range")
                        if (self._store._generation[ref.slot] <= ref.generation
                                and not self._store.is_alive(ref)):
                            raise ValueError("lane reference disagrees with saved frame identity")
                    if cursor.open_frontier_ref is not None and self._store.is_alive(cursor.open_frontier_ref):
                        slot = cursor.open_frontier_ref.slot
                        if (int(self._store._actor_id[slot]) != actor_id
                                or self._store._is_terminal_frame[slot]
                                or self._store._has_transition[slot]
                                or int(s._episode_id[slot]) != cursor.last_episode_id
                                or int(s._segment_id[slot]) != cursor.last_segment_id
                                or int(s._step_id[slot]) != cursor.last_step_id + 1):
                            raise ValueError(f"inconsistent open_frontier_ref for actor {actor_id}")
                        if int(self._index._segment_step[slot]) != cursor.segment_step:
                            raise ValueError(f"lane segment_step disagrees with index for actor {actor_id}")
                    if cursor.last_decision_ref is not None and self._store.is_alive(cursor.last_decision_ref):
                        slot = cursor.last_decision_ref.slot
                        if (int(self._store._actor_id[slot]) != actor_id
                                or not self._store._has_transition[slot]
                                or self._store._is_terminal_frame[slot]
                                or int(self._store._step_id[slot]) != cursor.last_step_id):
                            raise ValueError(f"inconsistent last_decision_ref for actor {actor_id}")
            except BaseException:
                self._store.load_state_dict(prev_store_state)
                self._index.load_state_dict(prev_index_state)
                raise
            self._lanes = lanes


class FrameUniformSampler:
    """Draw distinct valid sequence starts with a private CPU generator and race retries."""

    rng_coverage = "sampler.generator"

    def __init__(self, seed: int):
        self._generator = torch.Generator(device="cpu").manual_seed(seed)

    def _draw_batch(
        self,
        replay: FrameReplayStore,
        size: int,
        *,
        own_observations: bool,
    ) -> FrameReplayBatch:
        if type(size) is not int or size < 1:
            raise ValueError("sample size must be a positive integer")
        if size > replay.spec.max_batch_size:
            raise ValueError("sample exceeds max_batch_size")
        retries = replay.spec.max_resample_retries
        last_error: Exception | None = None
        generator_state = self._generator.clone_state()

        for _ in range(retries + 1):
            attempt_gen = generator_state.clone_state()
            with replay.store.lock:
                valid_count = replay.valid_start_count
                if size > valid_count:
                    raise ValueError("sample size must be no greater than valid sequence starts")
                positions = torch.randperm(valid_count, generator=attempt_gen, device="cpu")[:size].tolist()
                refs = tuple(replay.index.get_start_ref(pos) for pos in positions)
                prob = 1.0 / float(valid_count)
            try:
                batch = replay.materializer.materialize(
                    refs,
                    sampling_probabilities=[prob] * size,
                    importance_weights=[1.0] * size,
                    own_observations=own_observations,
                )
            except (OverwriteRaceError, StaleReferenceError) as exc:
                last_error = exc
                generator_state = attempt_gen
                continue
            self._generator = attempt_gen
            return batch

        assert last_error is not None
        raise OverwriteRaceError(f"exhausted {retries} resample retries after overwrite race") from last_error

    def sample(self, replay: FrameReplayStore, size: int) -> FrameReplayBatch:
        """Return an owned FrameReplayBatch (staging buffer is immediately released)."""
        return self._draw_batch(replay, size, own_observations=True)

    @contextmanager
    def sample_staged(self, replay: FrameReplayStore, size: int):
        """Yield a batch backed directly by a bounded StagingPool lease."""
        batch = self._draw_batch(replay, size, own_observations=False)
        try:
            yield batch
        finally:
            replay.staging_pool.release(batch.observations)

    def state_dict(self) -> dict:
        return {"generator": self._generator.get_state()}

    def load_state_dict(self, state: Mapping) -> None:
        if not isinstance(state, Mapping) or set(state.keys()) != {"generator"}:
            raise ValueError("missing frame sampler generator state")
        data = state["generator"]
        if not _cpu_tensor(data) or data.dtype != torch.uint8 or data.ndim != 1:
            raise ValueError("expected frame sampler state as a CPU byte vector")
        replacement = torch.Generator(device="cpu")
        try:
            replacement.set_state(data)
        except RuntimeError as error:
            raise ValueError("invalid frame sampler generator state") from error
        self._generator = replacement
