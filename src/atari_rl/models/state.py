"""Canonical LSTM and GRU state in [layers, batch, hidden] order."""

from collections.abc import Sequence

import torch
from torch import Tensor

State = Tensor | tuple[Tensor, Tensor]
STATE_LAYOUT_VERSION = 1


def state_parts(
    state: State,
    *,
    name: str = "state",
    batch_size: int | None = None,
    shape: tuple[int, int, int] | None = None,
    lstm: bool | None = None,
    device: torch.device | None = None,
    dtypes: tuple[torch.dtype, ...] | None = None,
) -> tuple[Tensor, ...]:
    paired = isinstance(state, tuple)
    if (paired and len(state) != 2) or (lstm is not None and paired != lstm):
        required = "LSTM (h, c)" if lstm else "GRU tensor" if lstm is False else "GRU tensor or LSTM (h, c)"
        raise ValueError(f"{name} must be a {required}")
    parts = state if paired else (state,)
    expected = f"shape {shape}" if shape else f"shape [layers, {batch_size or 'batch'}, hidden]"
    for part in parts:
        if (not isinstance(part, Tensor) or part.ndim != 3 or 0 in part.shape
                or (batch_size is not None and part.shape[1] != batch_size)
                or (shape is not None and part.shape != shape)):
            raise ValueError(f"{name} must have {expected} in each tensor")
        if not part.is_floating_point() or (dtypes is not None and part.dtype not in dtypes):
            raise ValueError(f"{name} has incompatible dtype {part.dtype}; expected {dtypes or 'floating point'}")
        if device is not None and part.device != device:
            raise ValueError(f"{name} must be on {device}")
    first = parts[0]
    if any((part.shape, part.device, part.dtype) != (first.shape, first.device, first.dtype) for part in parts[1:]):
        raise ValueError(f"{name} LSTM tensors must share shape, dtype and device")
    return parts


def validate_state_like(
    state: State, template: State, *, batch_size: int, name: str = "state",
    allow_autocast: bool = True, autocast_dtype: torch.dtype | None = None,
) -> None:
    """Allow FP32 and the declared or active autocast dtype to exchange carry."""
    parts = state_parts(template, name="reference state")
    reference = parts[0]
    layers, _, hidden = reference.shape
    device_type = reference.device.type
    dtypes = (reference.dtype,)
    if allow_autocast:
        if autocast_dtype is not None and autocast_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("expected float16 or bfloat16 autocast dtype")
        if (autocast_dtype is None and torch.amp.autocast_mode.is_autocast_available(device_type)
                and torch.is_autocast_enabled(device_type)):
            autocast_dtype = torch.get_autocast_dtype(device_type)
        autocast_dtypes = (torch.float32, autocast_dtype) if autocast_dtype is not None else dtypes
        if reference.dtype in autocast_dtypes:
            dtypes = autocast_dtypes
    state_parts(state, name=name, shape=(layers, batch_size, hidden),
                lstm=len(parts) == 2, device=reference.device, dtypes=dtypes)


def snapshot_state(
    state: State, lane: slice = slice(None), *, cpu: bool = False, dtype: torch.dtype | None = None,
) -> State:
    """Copy the selected lane axis without retaining gradients or backing storage."""
    parts = tuple(part[:, lane, :].detach().to(device="cpu" if cpu else part.device,
                                               dtype=dtype or part.dtype, copy=True)
                  for part in state_parts(state))
    return (parts[0], parts[1]) if len(parts) == 2 else parts[0]


def merge_lanes(states: Sequence[State]) -> State:
    """Concatenate size-one lane states in caller-supplied order."""
    if not states:
        raise ValueError("expected at least one lane state")
    for state in states:
        validate_state_like(state, states[0], batch_size=1, name="lane state", allow_autocast=False)
    merged = tuple(torch.cat(parts, dim=1) for parts in zip(*(state_parts(s) for s in states), strict=True))
    return (merged[0], merged[1]) if len(merged) == 2 else merged[0]
