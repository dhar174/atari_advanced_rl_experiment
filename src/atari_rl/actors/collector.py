"""Collect one decision per recurrent actor lane with explicit state ownership."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..models.state import State, snapshot_state, state_parts, validate_state_like
from .boundaries import ActorBoundary

if TYPE_CHECKING:
    from ..adapters.sb3_env import VectorStep


@dataclass(frozen=True)
class ActorLane:
    actor_id: int
    episode_id: int
    step_id: int
    segment_id: int = 0
    observation_reset: bool = False


@dataclass(frozen=True)
class ActorStep:
    """One lane's decision and outcome. Replay starts from ``pre_state``.

    States retain their size-one batch axis. Observations have per-lane shape.
    ``next_observation`` is the environment's returned observation, including
    an autoreset observation when the environment returns one. The final
    observation, when supplied, is saved separately in ``terminal_observation``.
    """

    actor_id: int
    episode_id: int
    step_id: int
    observation: np.ndarray
    pre_state: State
    post_state: State
    action: int
    behavior: dict[str, object]
    reward: float
    terminated: bool
    truncated: bool
    next_observation: np.ndarray
    terminal_observation: np.ndarray | None
    info: dict
    autoreset_info: dict | None


    segment_id: int = 0
    observation_reset: bool = False
    boundary: ActorBoundary | None = None


def _validate_step(result: VectorStep, shape: tuple[int, ...], dtype: np.dtype) -> None:
    if (not isinstance(result.observations, np.ndarray) or result.observations.shape != shape
            or result.observations.dtype != dtype):
        raise ValueError(f"step observations must have shape {shape} and dtype {dtype}")
    for name, values, kinds in (
        ("rewards", result.rewards, "fiu"),
        ("dones", result.dones, "b"),
        ("terminated", result.terminated, "b"),
        ("truncated", result.truncated, "b"),
    ):
        if not isinstance(values, np.ndarray) or values.shape != shape[:1] or values.dtype.kind not in kinds:
            raise ValueError(f"step {name} must contain one value of the expected type per actor lane")
    for name, values in (
        ("infos", result.infos),
        ("terminal_observations", result.terminal_observations),
        ("autoreset_infos", result.autoreset_infos),
    ):
        if not isinstance(values, Sequence) or len(values) != shape[0]:
            raise ValueError(f"step {name} must contain one entry per actor lane")
    if any(not isinstance(info, dict) for info in result.infos):
        raise ValueError("step infos must be dicts")
    if any(info is not None and not isinstance(info, dict) for info in result.autoreset_infos):
        raise ValueError("step autoreset infos must be dicts or None")
    boundaries = getattr(result, "boundaries", None)
    if boundaries is not None:
        if len(boundaries) != shape[0]:
            raise ValueError("expected one boundary per actor lane")
        for index, boundary in enumerate(boundaries):
            if (not isinstance(boundary, ActorBoundary)
                    or boundary.terminated != result.terminated[index]
                    or boundary.truncated != result.truncated[index]
                    or boundary.autoreset != (result.autoreset_infos[index] is not None)
                    or boundary.autoreset != result.dones[index]):
                raise ValueError(f"inconsistent step boundary for actor lane {index}")
    if any(final is not None and (not isinstance(final, np.ndarray) or final.shape != shape[1:]
                                  or final.dtype != dtype) for final in result.terminal_observations):
        raise ValueError(f"terminal observations must be None or have shape {shape[1:]} and dtype {dtype}")


def collect_step(
    *,
    observations: np.ndarray,
    state: State,
    lanes: Sequence[ActorLane],
    forward: Callable[[Tensor, State], tuple[Tensor, State]],
    select_actions: Callable[[Tensor], tuple[np.ndarray, Sequence[Mapping[str, object]]]],
    step_environment: Callable[[np.ndarray], VectorStep],
    append_steps: Callable[[tuple[ActorStep, ...]], None],
    autocast_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, State]:
    """Run one forward, selection, environment step and batch append in lane order.

    The synchronous forward receives copies on the input state's device, with
    observation dtype preserved. The synchronous sink receives the whole batch
    in one call. The returned observations and post-state are independently
    owned. The caller applies boundary resets and advances lane IDs. Declare
    autocast_dtype if the forward callback owns its autocast context.

    Exceptions propagate. If the environment step raises, its output is
    invalid, or the sink raises, the environment may have advanced. The caller
    must realign the environment and actor state before collecting again. The
    sink owns any atomicity guarantees for the append.
    """
    lanes = tuple(lanes)
    lane_count = len(lanes)
    if (not lane_count or not isinstance(observations, np.ndarray) or observations.ndim == 0
            or 0 in observations.shape or observations.shape[0] != lane_count):
        raise ValueError("expected one observation per actor lane and at least one lane")
    if len({lane.actor_id for lane in lanes}) != lane_count:
        raise ValueError("actor IDs must be unique within a step")
    pre_parts = state_parts(state, batch_size=lane_count, name="pre-state")
    observation_shape, observation_dtype = observations.shape, observations.dtype
    observation_slices = tuple(np.array(observations[lane], copy=True) for lane in range(lane_count))
    lane_slices = tuple(slice(lane, lane + 1) for lane in range(lane_count))
    pre_states = tuple(snapshot_state(state, lane) for lane in lane_slices)

    with torch.no_grad():
        observation_tensor = torch.as_tensor(observations.copy(), device=pre_parts[0].device)
        scores, post_state = forward(observation_tensor, snapshot_state(state))
        validate_state_like(post_state, state, batch_size=lane_count, name="post-state",
                            autocast_dtype=autocast_dtype)
        if not isinstance(scores, Tensor) or scores.ndim == 0 or scores.shape[0] != lane_count:
            raise ValueError("forward scores must have one leading entry per actor lane")
        next_state = snapshot_state(post_state)
        actions, behavior = select_actions(scores)

    if (not isinstance(actions, np.ndarray) or actions.shape != (lane_count,)
            or actions.dtype.kind not in "iu"):
        raise ValueError("expected one integer action per actor lane")
    if (not isinstance(behavior, Sequence) or len(behavior) != lane_count
            or any(not isinstance(item, Mapping) for item in behavior)):
        raise ValueError("expected one behavior mapping per actor lane")
    selected_actions = tuple(int(action) for action in actions)
    behaviors = tuple(deepcopy(dict(item)) for item in behavior)

    result = step_environment(actions.copy())
    _validate_step(result, observation_shape, observation_dtype)
    boundaries = getattr(result, "boundaries", None)
    next_observations = result.observations.copy()
    records = tuple(
        ActorStep(
            actor_id=lane.actor_id,
            episode_id=lane.episode_id,
            step_id=lane.step_id,
            observation=observation_slices[index],
            pre_state=pre_states[index],
            post_state=snapshot_state(next_state, lane_slices[index]),
            action=selected_actions[index],
            behavior=behaviors[index],
            reward=float(result.rewards[index]),
            terminated=bool(result.terminated[index]),
            truncated=bool(result.truncated[index]),
            next_observation=np.array(next_observations[index], copy=True),
            terminal_observation=terminal.copy() if terminal is not None else None,
            info=deepcopy(result.infos[index]),
            autoreset_info=deepcopy(result.autoreset_infos[index]),
            segment_id=lane.segment_id,
            observation_reset=lane.observation_reset,
            boundary=boundaries[index] if boundaries is not None else None,
        )
        for index, (lane, terminal) in enumerate(zip(lanes, result.terminal_observations, strict=True))
    )
    append_steps(records)
    return next_observations, next_state
