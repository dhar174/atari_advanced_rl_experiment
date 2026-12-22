"""Align recurrent readouts by observation time, independently of Bellman semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..models.state import State, state_parts
from .readout import _Stream, _check_mask, _needs_seed, _start, _unroll, _validate_history

if TYPE_CHECKING:
    from ..recurrent_replay_store import RecurrentReplayBatch
    from ..replay.materializer import FrameReplayBatch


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

    @classmethod
    def from_replay(cls, batch: RecurrentReplayBatch | FrameReplayBatch) -> ChronologyBatch:
        """Project replay's fixed learning slots and observed endpoint eligibility.

        A later target policy applies terminal/truncation rules to these flags.
        State provenance remains with the caller of the paired alignment.
        """
        batch.validate()
        first = batch.window.burn_in
        end = first + batch.window.learning
        slots = torch.arange(first, end, device=batch.observations.device)
        return cls(
            observations=batch.observations, observation_valid=batch.observation_valid, reset=batch.reset,
            burn_in=batch.burn_in, learning_indices=torch.where(batch.learning_mask[:, first:end], slots, -1),
            bootstrap_eligible=batch.lookahead_valid, terminated=batch.terminated, truncated=batch.truncated,
        )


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
    _validate_history(obs, batch.observation_valid, batch.reset, batch.burn_in)
    lanes, steps = obs.shape[:2]
    _check_mask("bootstrap_eligible", batch.bootstrap_eligible, obs, steps)
    for name in ("terminated", "truncated"):
        if (flag := getattr(batch, name)) is not None:
            _check_mask(name, flag, obs, steps - 1)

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
    obs, valid, reset, burn = batch.observations, batch.observation_valid, batch.reset, batch.burn_in
    if ((online_seed is None) != (target_seed is None)
            or (online_seed is None and _needs_seed(valid, reset))):
        raise ValueError("mid-segment starts require both online_seed and target_seed")
    online_template, online_start = _start(online, online_seed, obs)
    with torch.no_grad():
        target_template, target_start = _start(target, target_seed, obs)
    if online_seed is not None:
        storage = {x.untyped_storage().data_ptr() for x in state_parts(online_start)}
        if any(x.untyped_storage().data_ptr() in storage for x in state_parts(target_start)):
            raise ValueError("online and target seeds must have independent storage")

    online_outputs, _ = _unroll(
        online, obs, valid, reset, burn, online_template, online_start, online=True, quantiles=True,
    )
    with torch.no_grad():
        target_outputs, _ = _unroll(
            target, obs, valid, reset, burn, target_template, target_start, online=False, quantiles=True,
        )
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
