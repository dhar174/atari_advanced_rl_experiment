"""Assemble bounded recurrent replay windows in vector lane order."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from .actors.collector import ActorStep
from .models.state import snapshot_state, state_parts
from .recurrent_replay import ReplayWindow, RecurrentReplayRow, _validate_replay_step, build_replay_row


@dataclass(frozen=True)
class _LaneBuffer:
    steps: tuple[ActorStep, ...] = ()
    context: int = 0
    last: ActorStep | None = None


def _starts_segment(previous: ActorStep | None, current: ActorStep) -> bool:
    if previous is None:
        return False
    # A rejected tick never advances the assembler's accepted decision clock.
    if current.step_id != previous.step_id + 1:
        raise ValueError(f"decision gap for actor {current.actor_id}")
    boundary = previous.boundary
    following_segment = previous.segment_id + boundary.segment_end
    following_episode = previous.episode_id + boundary.episode_reset
    extra_resets = current.segment_id - following_segment
    if extra_resets > 0 and current.episode_id == following_episode + extra_resets and current.observation_reset:
        return True  # Explicit environment reset(s) since the preceding tick.
    if (extra_resets != 0 or current.episode_id != following_episode
            or current.observation_reset != boundary.segment_end):
        raise ValueError(f"inconsistent episode, segment or reset for actor {current.actor_id}")
    if not np.array_equal(current.observation, previous.next_observation):
        raise ValueError(f"observation disagrees with previous successor for actor {current.actor_id}")
    return boundary.segment_end


def _own_step(step: ActorStep) -> ActorStep:
    for name in ("actor_id", "episode_id", "segment_id", "step_id"):
        value = getattr(step, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if type(step.observation_reset) is not bool or not isinstance(step.observation, np.ndarray):
        raise ValueError("expected a boolean reset flag and NumPy observations")
    _, behavior = _validate_replay_step(step, step.observation.shape, step.observation.dtype)
    parts = state_parts(step.pre_state, batch_size=1, name="replay pre-state")
    if any(part.layout != torch.strided or not torch.isfinite(part).all() for part in parts):
        raise ValueError("expected finite strided replay pre-state")
    final = step.terminal_observation
    return replace(step, observation=step.observation.copy(), next_observation=step.next_observation.copy(),
                   terminal_observation=final.copy() if final is not None else None,
                   pre_state=snapshot_state(step.pre_state, cpu=True), post_state=snapshot_state(step.post_state, cpu=True),
                   behavior=asdict(behavior), info={}, autoreset_info={} if step.boundary.autoreset else None)


class ReplayWindowAssembler:
    """Keep per-lane burn-in, pending learning, and lookahead context.

    Accept precisely one record per configured lane in a tick. A complete
    window advances by the learning width. A segment end flushes every pending
    learning decision, and the next segment starts without history from the
    old segment. Only this assembler's state is committed by append_tick.
    """

    def __init__(
        self, window: ReplayWindow, actor_ids: Sequence[int], *,
        first_sequence_id: int = 0, pre_state_dtype: torch.dtype | None = None,
    ):
        ids = tuple(actor_ids)
        if (not ids or any(type(actor) is not int or actor < 0 for actor in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("expected distinct nonnegative actor IDs")
        if type(first_sequence_id) is not int or first_sequence_id < 0:
            raise ValueError("first_sequence_id must be a nonnegative integer")
        self._window = window
        self._pre_state_dtype = pre_state_dtype
        self._actor_ids = ids
        self._lanes = tuple(_LaneBuffer() for _ in ids)
        self._next_sequence_id = first_sequence_id

    def _emit(self, lane: _LaneBuffer, rows: list[RecurrentReplayRow], *, flush: bool) -> _LaneBuffer:
        steps, context = lane.steps, lane.context
        full = self._window.learning + self._window.horizon - 1
        pending = len(steps) - context
        while pending and (flush or pending >= full):
            row = build_replay_row(steps, window=self._window, context=context,
                                   sequence_id=self._next_sequence_id + len(rows),
                                   pre_state_dtype=self._pre_state_dtype)
            rows.append(row)
            consumed = context + min(pending, self._window.learning)
            context = min(consumed, self._window.burn_in)
            steps = steps[consumed - context:]
            pending = len(steps) - context
        return replace(lane, steps=steps, context=context)

    @property
    def has_pending_learning(self) -> bool:
        return any(len(lane.steps) > lane.context for lane in self._lanes)

    def append_tick(
        self, records: Sequence[ActorStep], *,
        publish: Callable[[tuple[RecurrentReplayRow, ...]], None] | None = None,
    ) -> tuple[RecurrentReplayRow, ...]:
        """Publish a complete ordered tick before committing its buffers."""
        steps = tuple(records)
        if tuple(step.actor_id for step in steps) != self._actor_ids:
            raise ValueError("expected a complete actor tick in configured lane order")
        rows: list[RecurrentReplayRow] = []
        lanes = []
        for lane, supplied in zip(self._lanes, steps, strict=True):
            step = _own_step(supplied)
            if _starts_segment(lane.last, step):
                self._emit(lane, rows, flush=True)
                lane = _LaneBuffer()
            ending = step.boundary.segment_end
            next_lane = self._emit(replace(lane, steps=(*lane.steps, step), last=step), rows, flush=ending)
            lanes.append(_LaneBuffer(last=step) if ending else next_lane)
        return self._commit(tuple(lanes), tuple(rows), publish)

    def drain(
        self, *, publish: Callable[[tuple[RecurrentReplayRow, ...]], None] | None = None,
    ) -> tuple[RecurrentReplayRow, ...]:
        """Flush pending learning without fabricating ends or losing live burn-in."""
        rows: list[RecurrentReplayRow] = []
        lanes = tuple(self._emit(lane, rows, flush=True) for lane in self._lanes)
        return self._commit(lanes, tuple(rows), publish)

    def _commit(
        self, lanes: tuple[_LaneBuffer, ...], rows: tuple[RecurrentReplayRow, ...],
        publish: Callable[[tuple[RecurrentReplayRow, ...]], None] | None,
    ) -> tuple[RecurrentReplayRow, ...]:
        if publish is not None:
            publish(rows)
        self._lanes = lanes
        self._next_sequence_id += len(rows)
        return rows
