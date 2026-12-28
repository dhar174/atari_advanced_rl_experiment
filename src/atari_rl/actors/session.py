"""Own live recurrent carry and lane identities for native vector collection."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from torch import Tensor

from ..models.state import State, merge_lanes, snapshot_state, state_parts, validate_state_like
from .collector import ActorLane, ActorStep, collect_step

if TYPE_CHECKING:
    from ..adapters.sb3_env import VectorReset, VectorStep


ActionSelector = Callable[[Tensor], tuple[np.ndarray, Sequence[Mapping[str, object]]]]


class ActorEnvironment(Protocol):
    def reset(self, *, seed: int | None = None) -> VectorReset: ...
    def step(self, actions: np.ndarray) -> VectorStep: ...


class RecurrentActorSession:
    """Commit lane carry only after the synchronous sink accepts the tick."""

    def __init__(
        self,
        env: ActorEnvironment,
        actor_ids: Sequence[int],
        *,
        initial_state: Callable[[int], State],
        forward: Callable[[Tensor, State], tuple[Tensor, State]],
        starting_episode: int = 0,
    ):
        ids = tuple(actor_ids)
        if (not ids or any(type(actor_id) is not int or actor_id < 0 for actor_id in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("expected distinct nonnegative integer actor IDs")
        if type(starting_episode) is not int or starting_episode < 0:
            raise ValueError("starting episode must be a nonnegative integer")
        self._lanes = tuple(ActorLane(actor_id, starting_episode - 1, 0, -1) for actor_id in ids)
        self._env = env
        self._initial_state = initial_state
        self._forward = forward
        self._active: tuple[np.ndarray, State] | None = None

    @property
    def actor_ids(self) -> tuple[int, ...]:
        return tuple(lane.actor_id for lane in self._lanes)

    @property
    def fresh_episode_ids(self) -> dict[int, int]:
        """Expose only reset lanes that have not made a decision in this session."""
        return {lane.actor_id: lane.episode_id for lane in self._lanes
                if self._active is not None and lane.step_id == 0 and lane.observation_reset}

    def reset(self, *, seed: int | None = None) -> None:
        """Realign vector observations and fresh state after an explicit reset."""
        self._active = None
        count = len(self._lanes)
        with torch.no_grad():
            state = self._initial_state(count)
        state_parts(state, batch_size=count, name="initial state")
        obs = self._env.reset(seed=seed).observations
        if not isinstance(obs, np.ndarray) or obs.ndim == 0 or 0 in obs.shape or obs.shape[0] != count:
            raise ValueError("reset must supply one observation per actor lane")
        self._lanes = tuple(replace(lane, episode_id=lane.episode_id + 1, segment_id=lane.segment_id + 1,
                                    observation_reset=True) for lane in self._lanes)
        self._active = obs.copy(), snapshot_state(state)

    def collect(
        self,
        select_actions: ActionSelector,
        append_steps: Callable[[tuple[ActorStep, ...]], None],
    ) -> None:
        if self._active is None:
            raise RuntimeError("reset the actor session before collecting")
        active = self._active
        observations, state = active
        attempted_step = False
        next_lanes = self._lanes
        reset_state = None

        def step(actions: np.ndarray) -> VectorStep:
            nonlocal attempted_step
            attempted_step = True
            return self._env.step(actions)

        def publish(records: tuple[ActorStep, ...]) -> None:
            nonlocal next_lanes, reset_state
            lanes = []
            resets = []
            for index, (lane, record) in enumerate(zip(self._lanes, records, strict=True)):
                boundary = record.boundary
                if boundary is None:
                    raise ValueError("native actor session requires explicit boundary provenance")
                if (boundary.terminated or boundary.truncated) and not boundary.episode_reset:
                    raise ValueError("expected a new episode observation after a terminal or truncated vector step")
                if boundary.actor_reset:
                    resets.append(index)
                lanes.append(replace(lane, step_id=lane.step_id + 1,
                                     episode_id=lane.episode_id + boundary.episode_reset,
                                     segment_id=lane.segment_id + boundary.segment_end,
                                     observation_reset=boundary.actor_reset))
            if resets:
                with torch.no_grad():
                    initial = self._initial_state(len(self._lanes))
                carry = records[0].post_state
                validate_state_like(initial, carry, batch_size=len(self._lanes), name="reset state")
                carry_dtype = state_parts(carry)[0].dtype
                reset_indices = set(resets)
                reset_state = merge_lanes(tuple(
                    snapshot_state(initial, slice(index, index + 1), dtype=carry_dtype)
                    if index in reset_indices else record.post_state
                    for index, record in enumerate(records)
                ))
            append_steps(records)
            next_lanes = tuple(lanes)

        self._active = None
        try:
            next_obs, next_state = collect_step(
                observations=observations, state=state, lanes=self._lanes,
                forward=self._forward, select_actions=select_actions,
                step_environment=step, append_steps=publish,
            )
        finally:
            if not attempted_step:
                self._active = active
        self._lanes = next_lanes
        self._active = next_obs, next_state if reset_state is None else reset_state
