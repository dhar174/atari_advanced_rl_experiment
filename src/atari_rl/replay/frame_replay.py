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
        published += self._index.notify_slot_updated(ref.slot, segment_step=segment_step)
        return ref, published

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

    def _ingest_step_unlocked(
        self,
        step: ActorStep,
        *,
        bootstrap_mask: np.ndarray | None,
        verify_stack_parity: bool,
    ) -> int:
        if not isinstance(step.boundary, ActorBoundary):
            raise ValueError("ActorStep.boundary must be an ActorBoundary")
        boundary = step.boundary
        if boundary.terminated != step.terminated or boundary.truncated != step.truncated:
            raise ValueError("ActorStep boundary disagrees with terminated/truncated flags")
        if step.terminal_observation is not None and not boundary.autoreset:
            raise ValueError("terminal_observation requires autoreset boundary")

        raw_obs = self._extract_raw_frame(step.observation, "step.observation")
        raw_next = self._extract_raw_frame(step.next_observation, "step.next_observation")
        raw_term = (
            self._extract_raw_frame(step.terminal_observation, "step.terminal_observation")
            if step.terminal_observation is not None else None
        )

        cursor = self._lanes.get(step.actor_id)
        if cursor is None:
            cursor = _LaneCursor(actor_id=step.actor_id)
            self._lanes[step.actor_id] = cursor

        published = 0
        obs_ref: FrameRef | None = None
        is_new_segment = False

        if cursor.last_step_id is not None:
            if step.step_id != cursor.last_step_id + 1:
                raise ValueError(f"decision gap for actor {step.actor_id}")
            following_seg = cursor.last_segment_id + int(cursor.last_boundary_segment_end)
            following_ep = cursor.last_episode_id + int(cursor.last_boundary_episode_reset)
            extra_resets = step.segment_id - following_seg
            if extra_resets > 0 and step.episode_id == following_ep + extra_resets and step.observation_reset:
                is_new_segment = True
            elif (extra_resets != 0 or step.episode_id != following_ep
                  or step.observation_reset != cursor.last_boundary_segment_end):
                raise ValueError(f"inconsistent episode, segment or reset for actor {step.actor_id}")
            else:
                is_new_segment = cursor.last_boundary_segment_end
        else:
            is_new_segment = True

        # Reuse open frontier slot when continuous inside the same segment.
        if (not is_new_segment and cursor.open_frontier_ref is not None
                and self._store.is_alive(cursor.open_frontier_ref)):
            if not self._store.frame_matches(cursor.open_frontier_ref, raw_obs):
                raise ValueError(f"observation disagrees with previous successor for actor {step.actor_id}")
            obs_ref = cursor.open_frontier_ref
            seg_step = cursor.segment_step
        else:
            prev_link: FrameRef | None = None
            if (is_new_segment and self._spec.stack_boundary == "episode"
                    and cursor.last_decision_ref is not None
                    and cursor.last_episode_id == step.episode_id
                    and not cursor.last_boundary_episode_reset
                    and self._store.is_alive(cursor.last_decision_ref)):
                prev_link = cursor.last_decision_ref
            seg_step = 0 if is_new_segment else cursor.segment_step
            obs_ref, pub = self._append_frame_indexed(
                raw_obs,
                actor_id=step.actor_id,
                episode_id=step.episode_id,
                segment_id=step.segment_id,
                step_id=step.step_id,
                observation_reset=step.observation_reset,
                is_terminal_frame=False,
                prev_ref=prev_link,
                segment_step=seg_step,
            )
            published += pub

        if verify_stack_parity:
            self._verify_actor_stack_parity(obs_ref, step.observation)

        # Attach write-once transition metadata to obs_ref.
        noise_ref_raw = step.behavior.get("noise_ref")
        noise_ref = noise_ref_raw if isinstance(noise_ref_raw, int) else None
        self._store.attach_transition(
            obs_ref,
            action=step.action,
            reward=step.reward,
            boundary=boundary,
            terminal_obs_available=(raw_term is not None),
            behavior_source=step.behavior.get("source"),  # type: ignore[arg-type]
            behavior_head=step.behavior.get("head"),  # type: ignore[arg-type]
            behavior_policy_version=step.behavior.get("policy_version"),  # type: ignore[arg-type]
            behavior_noise_ref=noise_ref,
            pre_state=step.pre_state if self._spec.cell is not None else None,
            bootstrap_mask=bootstrap_mask,
        )
        published += self._index.notify_slot_updated(obs_ref.slot, segment_step=seg_step)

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
                )
                published += pub
            cursor.open_frontier_ref = None
            cursor.segment_step = 0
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
            )
            published += pub
            cursor.open_frontier_ref = frontier_ref
            cursor.segment_step = seg_step + 1

        cursor.last_decision_ref = obs_ref
        cursor.last_step_id = step.step_id
        cursor.last_episode_id = step.episode_id
        cursor.last_segment_id = step.segment_id
        cursor.last_boundary_segment_end = boundary.segment_end
        cursor.last_boundary_episode_reset = boundary.episode_reset
        return published

    def append_tick(
        self,
        records: Sequence[ActorStep],
        *,
        bootstrap_masks: np.ndarray | None = None,
        verify_stack_parity: bool = False,
    ) -> int:
        """Ingest one vector actor tick atomically under store.lock and return newly published starts."""
        steps = tuple(records)
        if not steps:
            return 0
        if bootstrap_masks is not None:
            if (not isinstance(bootstrap_masks, np.ndarray) or bootstrap_masks.dtype != np.bool_
                    or bootstrap_masks.shape != (len(steps), self._spec.bootstrap_heads)):
                raise ValueError(f"bootstrap_masks must be bool [{len(steps)}, {self._spec.bootstrap_heads}]")

        published = 0
        with self._store.lock:
            for idx, step in enumerate(steps):
                mask = bootstrap_masks[idx] if bootstrap_masks is not None else None
                published += self._ingest_step_unlocked(
                    step, bootstrap_mask=mask, verify_stack_parity=verify_stack_parity,
                )
        return published

    def append(self, item: ActorStep) -> None:
        self.append_tick((item,))

    def drain(self) -> int:
        """Flush open lane frontiers so pending learning decisions become sampleable."""
        published = 0
        with self._store.lock:
            for cursor in self._lanes.values():
                if cursor.open_frontier_ref is not None and self._store.is_alive(cursor.open_frontier_ref):
                    published += self._index.mark_open_tail_flushed(cursor.open_frontier_ref.slot)
        return published

    def validate_history(self, counters: "Counters") -> None:
        """Check replay occupancy and monotonic publication counters against learner counters."""
        with self._store.lock:
            if self._store.total_transitions != counters.real_agent_decisions:
                raise ValueError("frame replay decisions disagree with learner counters")
            if self._index.published_starts != counters.collected_sequences:
                raise ValueError("frame replay published starts disagree with learner counters")
            if self._index.valid_start_count > counters.collected_sequences:
                raise ValueError("valid sequence starts exceed published starts")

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
                    "segment_step": c.segment_step,
                })
            return {
                "version": self.VERSION,
                "spec": asdict(self._spec),
                "store": self._store.state_dict(),
                "index": self._index.state_dict(),
                "lanes": lanes_payload,
            }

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

        raw_lanes = state["lanes"]
        if type(raw_lanes) is not list:
            raise ValueError("invalid saved lane cursors")

        with self._store.lock:
            prev_store_state = self._store.state_dict()
            prev_index_state = self._index.state_dict()
            try:
                self._store.load_state_dict(state["store"])
                self._index.load_state_dict(state["index"])
                lanes: dict[int, _LaneCursor] = {}
                for entry in raw_lanes:
                    if not isinstance(entry, Mapping):
                        raise ValueError("invalid lane cursor entry")
                    open_ref = (
                        FrameRef(**entry["open_frontier_ref"])
                        if entry["open_frontier_ref"] is not None else None
                    )
                    last_ref = (
                        FrameRef(**entry["last_decision_ref"])
                        if entry["last_decision_ref"] is not None else None
                    )
                    cursor = _LaneCursor(
                        actor_id=int(entry["actor_id"]),
                        open_frontier_ref=open_ref,
                        last_decision_ref=last_ref,
                        last_step_id=entry["last_step_id"],
                        last_episode_id=entry["last_episode_id"],
                        last_segment_id=entry["last_segment_id"],
                        last_boundary_segment_end=bool(entry["last_boundary_segment_end"]),
                        last_boundary_episode_reset=bool(entry["last_boundary_episode_reset"]),
                        segment_step=int(entry["segment_step"]),
                    )
                    lanes[cursor.actor_id] = cursor
            except Exception:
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
        retries = replay.spec.max_resample_retries
        last_error: Exception | None = None

        for _ in range(retries + 1):
            generator = self._generator.clone_state()
            with replay.store.lock:
                valid_count = replay.valid_start_count
                if size > valid_count:
                    raise ValueError("sample size must be no greater than valid sequence starts")
                positions = torch.randperm(valid_count, generator=generator, device="cpu")[:size].tolist()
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
                self._generator = generator
                continue
            self._generator = generator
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
