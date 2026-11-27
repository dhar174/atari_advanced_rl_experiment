"""The pixel contract shared by Atari actors, replay, and the visual encoder."""
from typing import Literal

import numpy as np
import torch

ATARI_CHW = (4, 84, 84)
PixelEncoding = Literal["raw_uint8", "unit_float32"]


def prepare_atari_pixels(
    pixels: np.ndarray | torch.Tensor,
    *,
    encoding: PixelEncoding,
    chw_shape: tuple[int, int, int] = ATARI_CHW,
) -> torch.Tensor:
    """Return unit-range float32 pixels without changing layout or tensor device.

    CHW, BCHW and BTCHW are all accepted. Callers declare the input encoding
    rather than asking this function to guess whether a tensor was scaled.
    Flipped NumPy views are copied when Torch cannot represent their strides.
    """
    if encoding not in ("raw_uint8", "unit_float32"):
        raise ValueError(f"unknown Atari pixel encoding: {encoding!r}")
    if not isinstance(pixels, (np.ndarray, torch.Tensor)):
        raise ValueError("Atari pixels must be a NumPy array or Torch tensor")
    if pixels.ndim not in (3, 4, 5) or pixels.shape[-3:] != chw_shape or 0 in pixels.shape:
        raise ValueError(f"expected nonempty CHW, BCHW, or BTCHW Atari pixels with CHW={chw_shape}")

    if isinstance(pixels, torch.Tensor):
        tensor = pixels
    else:
        # NumPy conversion stays on CPU, independent of Torch's default device.
        if any(stride < 0 for stride in pixels.strides):
            pixels = pixels.copy()
        tensor = torch.from_numpy(pixels)
    if encoding == "raw_uint8":
        if tensor.dtype != torch.uint8:
            raise ValueError("raw_uint8 encoding requires uint8 pixels")
        return tensor.float() / 255.0

    if tensor.dtype != torch.float32:
        raise ValueError("unit_float32 encoding requires float32 pixels")
    with torch.no_grad():
        lo, hi = torch.aminmax(tensor)
        if not ((lo >= 0) & (hi <= 1)).item():
            raise ValueError("unit_float32 pixels must be finite and in [0, 1]")
    return tensor
