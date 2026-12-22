"""Masked recurrent readouts shared by feature and target chronology callers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from ..models.state import State, snapshot_state, state_parts, validate_state_like
if TYPE_CHECKING:
    from ..recurrent_replay_store import RecurrentReplayBatch
    from ..replay.materializer import FrameReplayBatch


class _Stream(Protocol):
    def initial_state(self, batch_size: int) -> State: ...
    def __call__(self, observations: Tensor, state: State) -> tuple[Tensor, State]: ...


_Trace = Callable[[int, Tensor, State, State], None]


@dataclass(frozen=True)
class RecurrentReadout:
    """Dense [B,O,...] outputs, per-lane [B,...] final outputs and [L,B,H] carry."""

    outputs: Tensor
    final_outputs: Tensor
    final_state: State


def _check_mask(name: str, mask: Tensor, observations: Tensor, width: int) -> None:
    size, device = observations.size(0), observations.device
    if (not isinstance(mask, Tensor) or mask.dtype != torch.bool
            or mask.shape != (size, width) or mask.device != device):
        raise ValueError(f"{name} must be boolean [{size},{width}] on {device}")


def _validate_history(observations: Tensor, valid: Tensor, reset: Tensor, burn_in: Tensor) -> None:
    if not isinstance(observations, Tensor) or observations.ndim < 2 or 0 in observations.shape:
        raise ValueError("expected nonempty observations [B,O,...]")
    steps = observations.size(1)
    _check_mask("observation_valid", valid, observations, steps)
    _check_mask("reset", reset, observations, steps)
    _check_mask("burn_in", burn_in, observations, steps)
    if not valid.any():
        raise ValueError("expected at least one valid observation")
    after_burn = (valid & ~burn_in).cumsum(dim=1) > 0
    if (after_burn & valid & burn_in).any():
        raise ValueError("burn-in must be a prefix of each lane's valid observations")


def _needs_seed(valid: Tensor, reset: Tensor) -> bool:
    first = valid & (valid.cumsum(dim=1) == 1)
    return bool((first & ~reset).any())


def _as_state(parts: tuple[Tensor, ...]) -> State:
    return (parts[0], parts[1]) if len(parts) == 2 else parts[0]


def _start(model: _Stream, seed: State | None, observations: Tensor) -> tuple[State, State]:
    size = observations.size(0)
    initial = model.initial_state(size)
    state_parts(initial, name="initial state", batch_size=size, device=observations.device)
    if seed is not None:
        validate_state_like(seed, initial, batch_size=size, name="seed", allow_autocast=False)
    start = initial if seed is None else seed
    return initial, _as_state(tuple(x.detach() for x in state_parts(start)))


def _unroll(
    model: _Stream,
    observations: Tensor,
    valid: Tensor,
    reset: Tensor,
    burn_in: Tensor,
    initial: State,
    start: State,
    *,
    online: bool,
    quantiles: bool = False,
    trace: _Trace | None = None,
) -> tuple[Tensor, State]:
    """Visit each valid lane/time once. Only the online stream splits mixed grad groups."""
    size, steps = valid.shape
    template, carry = state_parts(initial), state_parts(start)
    groups = ((valid, False),)
    if online:
        groups = ((valid & burn_in, False), (valid & ~burn_in, torch.is_grad_enabled()))

    output_ranks = (5,) if quantiles else (3, 5)
    output_shape = "[active_lanes,1,K,A,N]" if quantiles else "[active_lanes,1,D] or [active_lanes,1,K,A,N]"
    outputs, positions = [], []
    for t in range(steps):
        for mask, track in groups:
            lanes, = mask[:, t].nonzero(as_tuple=True)
            if not lanes.numel():
                continue
            with torch.set_grad_enabled(track):
                pre = tuple(x.index_select(1, lanes) for x in carry)
                resets, = reset[lanes, t].nonzero(as_tuple=True)
                if resets.numel():
                    pre = tuple(x.index_copy(1, resets, init[:, lanes[resets]])
                                for x, init in zip(pre, template, strict=True))
                state = _as_state(pre)
                traced_pre = snapshot_state(state) if trace is not None else None
                values, post = model(observations[lanes, t:t + 1], state)
                if (not isinstance(values, Tensor) or values.ndim not in output_ranks
                        or values.shape[:2] != (lanes.numel(), 1) or 0 in values.shape):
                    raise ValueError(f"expected model outputs {output_shape}")
                validate_state_like(post, initial, batch_size=lanes.numel(), name="next state")
                next_parts = state_parts(post)
                if not track:
                    # no_grad alone does not detach an existing tensor returned directly.
                    values = values.detach()
                    next_parts = tuple(y.detach() for y in next_parts)
                outputs.append(values[:, 0])
                positions.append(lanes * steps + t)

            # Merge outside no_grad so a burn-in lane cannot detach another lane's history.
            carry = tuple(x.index_copy(1, lanes, y.to(x.dtype))
                          for x, y in zip(carry, next_parts, strict=True))
            if trace is not None and traced_pre is not None:
                trace(t, lanes, traced_pre, snapshot_state(post))

    # Each destination occurs exactly once. Padding needs no model call to infer output shape.
    dense = outputs[0].new_zeros((size * steps, *outputs[0].shape[1:]))
    dense = dense.index_copy(0, torch.cat(positions), torch.cat(outputs)).unflatten(0, (size, steps))
    return dense, _as_state(carry)


def unroll_recurrent(
    model: _Stream,
    observations: Tensor,
    *,
    observation_valid: Tensor,
    reset: Tensor,
    burn_in: Tensor,
    seed: State | None = None,
    trace: _Trace | None = None,
) -> RecurrentReadout:
    """Read all valid observations once, resetting carry before a marked observation.

    The caller chooses model modes. Burn-in advances carry with gradients disabled.
    A mid-segment start needs an explicit model-appropriate detached pre-state.
    Padding returns zeros and leaves carry alone. At least one lane must be valid.
    A fully padded lane yields zero final outputs and its initial or supplied carry.
    An optional trace receives time, lane indices and owned detached pre/post states.
    """
    _validate_history(observations, observation_valid, reset, burn_in)
    if seed is None and _needs_seed(observation_valid, reset):
        raise ValueError("mid-segment starts require an explicit seed")
    initial, start = _start(model, seed, observations)
    outputs, final_state = _unroll(
        model, observations, observation_valid, reset, burn_in, initial, start, online=True, trace=trace,
    )
    size, steps = observation_valid.shape
    times = torch.arange(steps, device=observations.device)
    # A fully padded lane reads its zero at slot 0.
    last = torch.where(observation_valid, times, 0).amax(dim=1)
    final_outputs = outputs[torch.arange(size, device=observations.device), last]
    return RecurrentReadout(outputs, final_outputs, final_state)


def readout_replay(
    model: _Stream,
    batch: RecurrentReplayBatch | FrameReplayBatch,
    *,
    seed: State | None = None,
    trace: _Trace | None = None,
) -> RecurrentReadout:
    """Read sampled observations; any use of replay actor state is a caller decision."""
    return unroll_recurrent(
        model, batch.observations, observation_valid=batch.observation_valid, reset=batch.reset,
        burn_in=batch.burn_in, seed=seed, trace=trace,
    )
