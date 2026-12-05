"""Resolve squeeze-and-excitation widths and counts without importing Torch."""
from collections.abc import Sequence
from typing import TypedDict


SE_STAGE_CHANNELS = (48, 64, 64)
DEFAULT_SE_MODE = "expanded"
DEFAULT_SE_REDUCTION_RATIO = 16
HISTORICAL_SE_MULTIPLIER = 16
SE_MODEL_KEYS = {"se_mode", "se_reduction_ratio", "se_hidden_channels", "reduction_factor"}


class SEBlockCapacity(TypedDict):
    name: str
    channels: int
    hidden_channels: int
    parameter_count: int


class SECapacity(TypedDict):
    mode: str
    reduction_ratio: int | None
    blocks: list[SEBlockCapacity]
    total_parameter_count: int


def positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def resolve_se_capacity(
    *,
    se_mode: str = DEFAULT_SE_MODE,
    se_reduction_ratio: int | None = None,
    se_hidden_channels: Sequence[int] | None = None,
) -> SECapacity:
    if not isinstance(se_mode, str) or se_mode not in ("expanded", "compact"):
        raise ValueError("se_mode must be 'expanded' or 'compact'")
    if se_reduction_ratio is not None:
        positive_int(se_reduction_ratio, "se_reduction_ratio")
        if se_mode == "expanded":
            raise ValueError("se_reduction_ratio is only valid for compact SE")

    ratio = None
    mode = se_mode
    if se_hidden_channels is not None:
        if not isinstance(se_hidden_channels, (list, tuple)) or len(se_hidden_channels) != 3:
            raise ValueError("se_hidden_channels must contain three positive integer widths")
        widths = tuple(positive_int(value, "se_hidden_channels") for value in se_hidden_channels)
        mode = "explicit"
    elif se_mode == "compact":
        ratio = se_reduction_ratio or DEFAULT_SE_REDUCTION_RATIO
        widths = tuple(max(1, channels // ratio) for channels in SE_STAGE_CHANNELS)
    else:
        widths = tuple(channels * HISTORICAL_SE_MULTIPLIER for channels in SE_STAGE_CHANNELS)

    blocks: list[SEBlockCapacity] = [
        {
            "name": f"block{i}",
            "channels": channels,
            "hidden_channels": hidden,
            "parameter_count": 2 * channels * hidden + channels + hidden,
        }
        for i, (channels, hidden) in enumerate(zip(SE_STAGE_CHANNELS, widths, strict=True), 1)
    ]
    return {
        "mode": mode,
        "reduction_ratio": ratio,
        "blocks": blocks,
        "total_parameter_count": sum(block["parameter_count"] for block in blocks),
    }


def resolve_model_se_capacity(model: dict) -> SECapacity:
    """Use the same semantics for config, saved kwargs, and v1 defaults."""
    if "reduction_factor" in model:
        raise ValueError("reduction_factor is ambiguous. Use se_mode or se_hidden_channels.")
    for name in ("se_reduction_ratio", "se_hidden_channels"):
        if name in model and model[name] is None:
            raise ValueError(f"{name} cannot be null. Omit the setting when it is not used.")
    return resolve_se_capacity(
        se_mode=model.get("se_mode", DEFAULT_SE_MODE),
        se_reduction_ratio=model.get("se_reduction_ratio"),
        se_hidden_channels=model.get("se_hidden_channels"),
    )
