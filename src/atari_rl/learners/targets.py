"""Align recurrent readouts by observation time, independently of Bellman semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from ..models.memory import State


class _Stream(Protocol):
    def initial_state(self, batch_size: int) -> State: ...

    def __call__(self, observations: Tensor, state: State) -> tuple[Tensor, State]: ...


@dataclass(frozen=True, kw_only=True)
class ChronologyBatch:
    """Observation masks use [B,T]. Transition flags use [B,T-1].

    Reset precedes the observation. Burn-in consumes a prefix without gradients.
    Learning indices [B,U] identify actual observation times, with -1 for
    unused slots. Bootstrap eligibility applies at the candidate endpoint.
    """

    observations: Tensor
    observation_valid: Tensor
    reset: Tensor
    burn_in: Tensor
    learning_indices: Tensor
    bootstrap_eligible: Tensor
    terminated: Tensor | None = None
    truncated: Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class RecurrentAlignment:
    """Dense [B,T,K,A,N] histories and [B,U,K,A,N] selections, zero at holes."""

    online_outputs: Tensor
    target_outputs: Tensor
    online_learning: Tensor
    online_bootstrap: Tensor
    target_bootstrap: Tensor
    learning_indices: Tensor
    bootstrap_indices: Tensor
    bootstrap_valid: Tensor
    terminated: Tensor | None
    truncated: Tensor | None


def _validate_batch(batch: ChronologyBatch) -> None:
    obs = batch.observations
    if not isinstance(obs, Tensor) or obs.ndim < 2 or 0 in obs.shape:
        raise ValueError("expected nonempty observations [B,T,...]")
    lanes, steps = obs.shape[:2]

    def check_mask(name: str, mask: Tensor, width: int) -> None:
        if (not isinstance(mask, Tensor) or mask.dtype != torch.bool
                or mask.shape != (lanes, width) or mask.device != obs.device):
            raise ValueError(f"{name} must be boolean [{lanes},{width}] on {obs.device}")

    for name in ("observation_valid", "reset", "burn_in", "bootstrap_eligible"):
        check_mask(name, getattr(batch, name), steps)
    for name in ("terminated", "truncated"):
        if (flag := getattr(batch, name)) is not None:
            check_mask(name, flag, steps - 1)
    if not batch.observation_valid.any():
        raise ValueError("expected at least one valid observation")
    after_burn = (batch.observation_valid & ~batch.burn_in).cumsum(dim=1) > 0
    if (after_burn & batch.observation_valid & batch.burn_in).any():
        raise ValueError("burn-in must be a prefix of each lane's valid observations")

    indices = batch.learning_indices
    if (not isinstance(indices, Tensor) or indices.ndim != 2 or indices.shape[0] != lanes
            or indices.dtype != torch.long or indices.device != obs.device):
        raise ValueError("learning_indices must be long [B,U] on the observation device")
    if ((indices < -1) | (indices >= steps)).any():
        raise ValueError("learning_indices must be in bounds or -1")
    rows, slots = (indices >= 0).nonzero(as_tuple=True)
    times = indices[rows, slots]
    if (~batch.observation_valid[rows, times] | batch.burn_in[rows, times]).any():
        raise ValueError("learning_indices must select valid observations outside burn-in")


def _bootstrap_indices(batch: ChronologyBatch, horizon: int | Tensor) -> Tensor:
    starts = batch.learning_indices
    steps = batch.observation_valid.size(1)
    if type(horizon) is int and horizon > 0:
        offsets = torch.full_like(starts, min(horizon, steps))
    elif (isinstance(horizon, Tensor) and horizon.dtype == torch.long
          and horizon.shape == starts.shape and horizon.device == starts.device
          and (horizon[starts >= 0] > 0).all()):
        offsets = horizon
    else:
        raise ValueError("horizon must be a positive int or positive long [B,U] at learning slots")

    # Compare before adding, so even enormous horizons cannot wrap into range.
    rows, slots = ((starts >= 0) & (offsets < steps - starts)).nonzero(as_tuple=True)
    t = starts[rows, slots]
    end = t + offsets[rows, slots]
    # Equal prefix counts mean no padding or reset in (t, end]. A reset at t is fine.
    breaks = (~batch.observation_valid | batch.reset).cumsum(dim=1)
    valid = batch.bootstrap_eligible[rows, end] & (breaks[rows, end] == breaks[rows, t])
    indices = torch.full_like(starts, -1)
    indices[rows[valid], slots[valid]] = end[valid]
    return indices


def _select(outputs: Tensor, indices: Tensor) -> Tensor:
    """Read only valid slots. In particular, -1 must never select the final output."""
    rows, slots = (indices >= 0).nonzero(as_tuple=True)
    selected = outputs.new_zeros((*indices.shape, *outputs.shape[2:]))
    selected[rows, slots] = outputs[rows, indices[rows, slots]]
    return selected


def _parts(state: State) -> tuple[Tensor, ...]:
    if isinstance(state, Tensor):
        return (state,)
    if isinstance(state, tuple) and len(state) == 2 and all(isinstance(x, Tensor) for x in state):
        return state
    raise ValueError("expected GRU state tensor or LSTM (h, c) pair")


def _start(model: _Stream, seed: State | None, batch: ChronologyBatch):
    size = batch.observations.size(0)
    template = _parts(model.initial_state(size))
    if any(x.ndim != 3 or x.size(1) != size or 0 in x.shape or x.device != batch.observations.device
           for x in template):
        raise ValueError("expected initial state [layers,B,hidden] on the observation device")
    start = template if seed is None else _parts(seed)
    if len(start) != len(template) or any(
        x.shape != ref.shape or x.device != ref.device or x.dtype != ref.dtype
        for x, ref in zip(start, template)
    ):
        raise ValueError("seed must match its model's state cell, shape, device and dtype")
    return template, tuple(x.detach() for x in start)


def _unroll(
    model: _Stream,
    batch: ChronologyBatch,
    template: tuple[Tensor, ...],
    carry: tuple[Tensor, ...],
    *,
    online: bool,
) -> Tensor:
    """Visit each valid lane/time once. Only the online stream splits mixed grad groups."""
    valid = batch.observation_valid
    size, steps = valid.shape
    groups = ((valid, False),)
    if online:
        groups = ((valid & batch.burn_in, False), (valid & ~batch.burn_in, torch.is_grad_enabled()))

    outputs, positions = [], []
    for t in range(steps):
        for mask, track in groups:
            lanes, = mask[:, t].nonzero(as_tuple=True)
            if not lanes.numel():
                continue
            with torch.set_grad_enabled(track):
                pre = tuple(x.index_select(1, lanes) for x in carry)
                reset, = batch.reset[lanes, t].nonzero(as_tuple=True)
                if reset.numel():
                    pre = tuple(x.index_copy(1, reset, init[:, lanes[reset]])
                                for x, init in zip(pre, template, strict=True))
                state = pre[0] if len(pre) == 1 else (pre[0], pre[1])
                values, post = model(batch.observations[lanes, t:t + 1], state)
                if values.ndim != 5 or values.shape[:2] != (lanes.numel(), 1) or 0 in values.shape:
                    raise ValueError("expected all-head model outputs [active_lanes,1,K,A,N]")
                next_parts = _parts(post)
                if not track:
                    # no_grad alone does not detach an existing tensor returned directly.
                    values = values.detach()
                    next_parts = tuple(y.detach() for y in next_parts)
                outputs.append(values[:, 0])
                positions.append(lanes * steps + t)

            # Merge *outside* no_grad so a burn-in lane cannot detach another
            # lane's ongoing unroll. Unvisited lanes keep their previous state.
            carry = tuple(x.index_copy(1, lanes, y.to(x.dtype))
                          for x, y in zip(carry, next_parts, strict=True))

    # Each destination occurs exactly once. Holes need no model call to infer K,A,N.
    dense = outputs[0].new_zeros((size * steps, *outputs[0].shape[1:]))
    return dense.index_copy(0, torch.cat(positions), torch.cat(outputs)).unflatten(0, (size, steps))


def build_recurrent_alignment(
    online: _Stream,
    target: _Stream,
    batch: ChronologyBatch,
    *,
    horizon: int | Tensor,
    online_seed: State | None = None,
    target_seed: State | None = None,
) -> RecurrentAlignment:
    """Align online learning outputs with detached online and target bootstrap candidates.

    A mid-segment start requires independent pre-states from each model's own
    prefix. The caller must establish provenance and choose model modes/noise.
    Padding leaves state unchanged, but bootstrap spans cannot cross a gap.
    No rewards, action selection or termination rules are applied here.
    """
    _validate_batch(batch)
    bootstrap = _bootstrap_indices(batch, horizon)
    valid = batch.observation_valid
    first = valid & (valid.cumsum(dim=1) == 1)
    if (online_seed is None) != (target_seed is None) or (online_seed is None and (first & ~batch.reset).any()):
        raise ValueError("mid-segment starts require both online_seed and target_seed")
    online_template, online_start = _start(online, online_seed, batch)
    with torch.no_grad():
        target_template, target_start = _start(target, target_seed, batch)
    if online_seed is not None:
        storage = {x.untyped_storage().data_ptr() for x in online_start}
        if any(x.untyped_storage().data_ptr() in storage for x in target_start):
            raise ValueError("online and target seeds must have independent storage")

    online_outputs = _unroll(online, batch, online_template, online_start, online=True)
    with torch.no_grad():
        target_outputs = _unroll(target, batch, target_template, target_start, online=False)
    if online_outputs.shape != target_outputs.shape:
        raise ValueError("online and target outputs must agree on [B,T,K,A,N]")
    return RecurrentAlignment(
        online_outputs=online_outputs,
        target_outputs=target_outputs,
        online_learning=_select(online_outputs, batch.learning_indices),
        online_bootstrap=_select(online_outputs.detach(), bootstrap),
        target_bootstrap=_select(target_outputs, bootstrap),
        learning_indices=batch.learning_indices,
        bootstrap_indices=bootstrap,
        bootstrap_valid=bootstrap >= 0,
        terminated=batch.terminated,
        truncated=batch.truncated,
    )
