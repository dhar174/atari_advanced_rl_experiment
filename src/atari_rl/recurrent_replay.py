"""Versioned, segment-local sequence rows for native recurrent replay."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
import math
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor

from .actors.boundaries import ActorBoundary
from .actors.collector import ActorStep
from .models.state import STATE_LAYOUT_VERSION, State, snapshot_state, state_parts
from .replay import _cpu_tensor, _validate_observations, _validate_transitions


@dataclass(frozen=True)
class ReplayWindow:
    burn_in: int
    learning: int
    horizon: int

    def __post_init__(self) -> None:
        if type(self.burn_in) is not int or self.burn_in < 0:
            raise ValueError("burn_in must be a nonnegative integer")
        if any(type(value) is not int or value < 1 for value in (self.learning, self.horizon)):
            raise ValueError("learning and horizon must be positive integers")

    @property
    def transitions(self) -> int:
        return self.burn_in + self.learning + self.horizon - 1


@dataclass(frozen=True)
class BehaviorProvenance:
    """Per real transition. None records explicitly unavailable provenance."""

    source: str | None = None
    head: int | None = None
    policy_version: int | None = None

    def __post_init__(self) -> None:
        if self.source is not None and (type(self.source) is not str or not self.source.strip()):
            raise ValueError("behavior source must be a nonempty string or None")
        if any(value is not None and (type(value) is not int or value < 0)
               for value in (self.head, self.policy_version)):
            raise ValueError("behavior head and policy version must be nonnegative integers or None")


_TRANSITION_FLAGS = ("transition_valid", "learning_mask", "terminated", "truncated", "life_lost",
                     "segment_end", "autoreset", "episode_reset")
_OBSERVATION_MASKS = ("observation_valid", "reset", "burn_in", "lookahead_valid")


@dataclass(frozen=True, kw_only=True)
class RecurrentReplayRow:
    """A padded, single-segment window with T transitions and T+1 observations.

    State and start_step_id precede the first valid observation, including burn-in.
    Behavior entries index valid transitions in order, without padding. Lookahead
    marks observed future endpoints relative to the first learning slot. Successor
    availability and environmental flags allow a later target policy to decide
    whether to bootstrap. Reset marks the first observation of a segment.
    """

    VERSION: ClassVar[int] = 2
    window: ReplayWindow
    sequence_id: int
    actor_id: int
    episode_id: int
    segment_id: int
    start_step_id: int
    pre_state: State
    behavior: tuple[BehaviorProvenance, ...]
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

    def validate(self) -> None:
        for name in ("sequence_id", "actor_id", "episode_id", "segment_id", "start_step_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        t = self.window.transitions
        _validate_observations(self.observations)
        if self.observations.ndim < 2 or self.observations.shape[0] != t + 1 or 0 in self.observations.shape:
            raise ValueError("expected observation slots [T+1, ...]")
        if (not _cpu_tensor(self.actions) or self.actions.shape != (t,)
                or self.actions.dtype != torch.long or (self.actions < 0).any()):
            raise ValueError("expected nonnegative long CPU action slots [T]")
        for names, length in ((_TRANSITION_FLAGS, t), (_OBSERVATION_MASKS, t + 1)):
            for name in names:
                mask = getattr(self, name)
                if not _cpu_tensor(mask) or mask.shape != (length,) or mask.dtype != torch.bool:
                    raise ValueError(f"{name} must be boolean CPU slots [{length}]")
        _validate_transitions(self.rewards, self.terminated, self.truncated, self.actions.shape, successor=True)
        parts = state_parts(self.pre_state, batch_size=1, device=torch.device("cpu"), name="replay pre-state")
        if any(not _cpu_tensor(part) or not torch.isfinite(part).all() for part in parts):
            raise ValueError("expected finite CPU replay pre-state")

        positions, = self.transition_valid.nonzero(as_tuple=True)
        b = self.window.burn_in
        if (not positions.numel() or positions[0] > b or positions[-1] < b
                or positions[-1] - positions[0] + 1 != positions.numel()):
            raise ValueError("real transitions must be contiguous and cover the first learning slot")
        start, end = int(positions[0]), int(positions[-1])
        obs_slots = torch.arange(t + 1, device="cpu")
        available = (obs_slots >= start) & (obs_slots <= end + int(self.observation_valid[end + 1]))
        if (not torch.equal(self.observation_valid, available)
                or (not self.observation_valid[end + 1] and not self.segment_end[end])):
            raise ValueError("observations must align with transitions and their available successor")
        if (not torch.equal(self.burn_in, available & (obs_slots < b))
                or not torch.equal(self.lookahead_valid, available & (obs_slots > b))
                or not torch.equal(self.learning_mask, self.transition_valid & (obs_slots[:-1] >= b)
                                   & (obs_slots[:-1] < b + self.window.learning))):
            raise ValueError("invalid burn-in, learning or lookahead mask")
        if (self.reset & (obs_slots != start)).any() or (self.segment_end & (obs_slots[:-1] != end)).any():
            raise ValueError("a replay row cannot cross a segment reset or end")
        if (any((getattr(self, name) & ~self.transition_valid).any() for name in _TRANSITION_FLAGS[2:])
                or not torch.equal(self.autoreset, self.segment_end)
                or ((self.terminated | self.truncated) & ~self.episode_reset).any()
                or (self.episode_reset & ~self.autoreset).any()
                or (self.segment_end & ~(self.terminated | self.truncated | self.life_lost)).any()):
            raise ValueError("invalid transition boundary flags")
        if (type(self.behavior) is not tuple or len(self.behavior) != positions.numel()
                or any(not isinstance(details, BehaviorProvenance) for details in self.behavior)):
            raise ValueError("one behavior entry is required per real transition")

    def state_dict(self) -> dict:
        """Write owned CPU tensors and primitive metadata."""
        self.validate()
        row = {field.name: getattr(self, field.name) for field in fields(self)}
        for name, value in row.items():
            if isinstance(value, Tensor):
                row[name] = value.detach().clone()
        row.update(window=asdict(self.window), behavior=tuple(asdict(item) for item in self.behavior),
                   pre_state=snapshot_state(self.pre_state))
        return {"version": self.VERSION, "state_layout": STATE_LAYOUT_VERSION, "row": row}

    @classmethod
    def from_state_dict(cls, state: dict) -> "RecurrentReplayRow":
        if (not isinstance(state, dict) or state.keys() != {"version", "state_layout", "row"}
                or type(state["version"]) is not int or state["version"] != cls.VERSION
                or type(state["state_layout"]) is not int or state["state_layout"] != STATE_LAYOUT_VERSION):
            raise ValueError("missing or unsupported recurrent replay row or state layout version")
        row = state["row"]
        if not isinstance(row, dict) or row.keys() != {field.name for field in fields(cls)}:
            raise ValueError("invalid recurrent replay row fields")
        try:
            window = ReplayWindow(**row["window"])
            behavior = tuple(BehaviorProvenance(**details) for details in row["behavior"])
            result = cls(**{**row, "window": window, "behavior": behavior})
            result.validate()
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid recurrent replay row: {error}") from error
        tensors = {name: value.detach().clone() for name, value in row.items() if isinstance(value, Tensor)}
        tensors["pre_state"] = snapshot_state(result.pre_state)
        return replace(result, **tensors)


def _validate_replay_step(
    step: ActorStep, shape: tuple[int, ...], dtype: np.dtype,
) -> tuple[ActorBoundary, BehaviorProvenance]:
    boundary = step.boundary
    if (not isinstance(boundary, ActorBoundary) or boundary.segment_end != boundary.autoreset
            or boundary.terminated != step.terminated or boundary.truncated != step.truncated
            or (step.terminal_observation is not None and not boundary.autoreset)
            or ((boundary.terminated or boundary.truncated) and not boundary.episode_reset)
            or (boundary.segment_end and not (boundary.terminated or boundary.truncated or boundary.life_lost))):
        raise ValueError("invalid boundary for a single-segment replay window")

    observations = (step.observation, step.next_observation)
    if step.terminal_observation is not None:
        observations += (step.terminal_observation,)
    for value in observations:
        if (not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype
                or value.dtype.type not in (np.uint8, np.float32) or value.ndim == 0 or value.size == 0):
            raise ValueError("inconsistent replay observation shape or dtype")
        if value.dtype.type == np.float32 and not np.isfinite(value).all():
            raise ValueError("expected finite replay observations")
    if type(step.action) is not int or step.action < 0:
        raise ValueError("replay action must be a nonnegative integer")
    if (type(step.reward) not in (float, int) or abs(step.reward) > torch.finfo(torch.float32).max
            or not math.isfinite(step.reward)):
        raise ValueError("replay reward must be finite float32")
    return boundary, BehaviorProvenance(*(step.behavior.get(key) for key in ("source", "head", "policy_version")))


def build_replay_row(
    steps: Sequence[ActorStep], *, window: ReplayWindow, context: int, sequence_id: int,
    pre_state_dtype: torch.dtype | None = None,
) -> RecurrentReplayRow:
    """Materialize one aligned window selected by the collection owner."""
    if type(context) is not int or not 0 <= context <= window.burn_in:
        raise ValueError("context must fit within the configured burn-in")
    start = window.burn_in - context
    end = start + len(steps)
    t = window.transitions
    if len(steps) <= context or end > t:
        raise ValueError("window must fit the selected transitions and include learning")
    first, last = steps[0], steps[-1]
    identity = first.actor_id, first.episode_id, first.segment_id
    flags = []
    behavior = []
    previous = None
    if not isinstance(first.observation, np.ndarray):
        raise ValueError("expected a NumPy replay observation")
    observation_shape, observation_dtype = first.observation.shape, first.observation.dtype

    for index, step in enumerate(steps):
        boundary = step.boundary
        if (type(step.observation_reset) is not bool or type(step.step_id) is not int
                or (step.actor_id, step.episode_id, step.segment_id) != identity
                or step.step_id != first.step_id + index
                or (index > 0 and step.observation_reset)):
            raise ValueError("replay window crosses a lane, segment, reset or decision gap")
        if previous is not None and not np.array_equal(previous, step.observation):
            raise ValueError("replay observation disagrees with previous successor")
        if isinstance(boundary, ActorBoundary) and boundary.segment_end and index != len(steps) - 1:
            raise ValueError("invalid boundary for a single-segment replay window")
        boundary, details = _validate_replay_step(step, observation_shape, observation_dtype)
        previous = step.next_observation
        flags.append(boundary)
        behavior.append(details)

    successor = last.terminal_observation if flags[-1].autoreset else last.next_observation
    observed = [step.observation for step in steps]
    if successor is not None:
        observed.append(successor)
    values = np.zeros((t + 1, *observation_shape), dtype=observation_dtype)
    values[start:start + len(observed)] = observed
    slots = torch.arange(t + 1, device="cpu")
    observation_valid = (slots >= start) & (slots < start + len(observed))
    transition_valid = (slots[:-1] >= start) & (slots[:-1] < end)

    def padded(items, *, dtype):
        column = torch.zeros(t, dtype=dtype, device="cpu")
        column[start:end] = torch.tensor(items, dtype=dtype, device="cpu")
        return column

    result = RecurrentReplayRow(
        window=window, sequence_id=sequence_id, actor_id=first.actor_id, episode_id=first.episode_id,
        segment_id=first.segment_id, start_step_id=first.step_id,
        pre_state=snapshot_state(first.pre_state, cpu=True, dtype=pre_state_dtype),
        behavior=tuple(behavior), observations=torch.from_numpy(values),
        actions=padded([step.action for step in steps], dtype=torch.long),
        rewards=padded([step.reward for step in steps], dtype=torch.float32),
        observation_valid=observation_valid, reset=(slots == start) & first.observation_reset,
        burn_in=observation_valid & (slots < window.burn_in),
        lookahead_valid=observation_valid & (slots > window.burn_in),
        transition_valid=transition_valid,
        learning_mask=transition_valid & (slots[:-1] >= window.burn_in)
        & (slots[:-1] < window.burn_in + window.learning),
        **{name: padded([getattr(boundary, name) for boundary in flags], dtype=torch.bool)
           for name in _TRANSITION_FLAGS[2:]},
    )
    result.validate()
    return result
