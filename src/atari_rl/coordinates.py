"""Describe the CoordConv settings without importing Torch."""
from typing import TypedDict


DEFAULT_COORD_MODE = "sinusoidal"
DEFAULT_COORD_NUM_FREQ = 4
DEFAULT_COORD_NORMALIZE = True


class CoordinateEncoding(TypedDict):
    mode: str
    num_freq: int
    normalize: bool
    position_channels: int


def describe_coordinate_encoding(
    mode: str = DEFAULT_COORD_MODE,
    num_freq: int = DEFAULT_COORD_NUM_FREQ,
    normalize: bool = DEFAULT_COORD_NORMALIZE,
) -> CoordinateEncoding:
    if not isinstance(mode, str) or mode not in ("sinusoidal", "learnable", "radial", "linear"):
        raise ValueError(f"unknown coordinate mode: {mode!r}")
    if type(num_freq) is not int or num_freq < 1:
        raise ValueError("coordinate num_freq must be a positive integer")
    if type(normalize) is not bool:
        raise ValueError("coordinate normalize must be a boolean")
    width = 4 * num_freq if mode == "sinusoidal" else 16 if mode == "learnable" else 2
    return {"mode": mode, "num_freq": num_freq, "normalize": normalize, "position_channels": width}


def resolve_model_coordinates(model: dict) -> CoordinateEncoding:
    """Resolve explicit model options, including v1 records that omit them."""
    return describe_coordinate_encoding(
        model.get("coord_mode", DEFAULT_COORD_MODE),
        model.get("coord_num_freq", DEFAULT_COORD_NUM_FREQ),
        model.get("coord_normalize", DEFAULT_COORD_NORMALIZE),
    )
