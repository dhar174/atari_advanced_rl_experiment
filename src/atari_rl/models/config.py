"""Versioned construction settings for the native recurrent quantile model."""
from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib

import torch

from ..coordinates import resolve_model_coordinates
from ..dropout import resolve_model_dropout
from ..init_profiles import validate_init_profile
from ..model_widths import validate_model_widths
from ..preprocessing import ATARI_CHW, PixelEncoding
from ..se_capacity import positive_int, resolve_se_capacity


@dataclass(frozen=True)
class VisionConfig:
    features_dim: int
    d_model: int
    num_heads: int
    ff_dim: int
    coord_mode: str
    coord_num_freq: int
    coord_normalize: bool
    se_mode: str
    init_profile: str
    spatial_dropout: float
    residual_dropout: float
    attention_dropout: float
    attention_mlp_dropout: float
    se_reduction_ratio: int | None = None
    se_hidden_channels: tuple[int, ...] | None = None
    coord_mlp_dropout: tuple[float, ...] | None = None

    def __post_init__(self):
        validate_model_widths(self.d_model, self.features_dim, self.num_heads, self.ff_dim, None, False)
        resolve_model_coordinates(asdict(self))
        validate_init_profile(self.init_profile)
        resolve_se_capacity(se_mode=self.se_mode, se_reduction_ratio=self.se_reduction_ratio,
                            se_hidden_channels=self.se_hidden_channels)
        if self.se_hidden_channels is not None:
            object.__setattr__(self, "se_hidden_channels", tuple(self.se_hidden_channels))
        dropout = resolve_model_dropout(asdict(self))
        if dropout["coord_mlp_dropout"] is not None:
            object.__setattr__(self, "coord_mlp_dropout", tuple(dropout["coord_mlp_dropout"]))


@dataclass(frozen=True)
class MemoryConfig:
    cell: str
    hidden_size: int
    layers: int
    learnable_init: bool

    def __post_init__(self):
        if self.cell not in ("LSTM", "GRU"):
            raise ValueError("cell must be LSTM or GRU")
        positive_int(self.hidden_size, "hidden_size")
        positive_int(self.layers, "layers")
        if type(self.learnable_init) is not bool:
            raise ValueError("learnable_init must be boolean")


@dataclass(frozen=True)
class ValueConfig:
    actions: int
    quantiles: int
    ensemble_size: int
    hidden_dims: tuple[int, ...]
    dueling: bool
    noise: str
    sigma_init: float

    def __post_init__(self):
        positive_int(self.actions, "actions")
        positive_int(self.quantiles, "quantiles")
        positive_int(self.ensemble_size, "ensemble_size")
        if not isinstance(self.hidden_dims, (list, tuple)):
            raise ValueError("hidden_dims must be a list or tuple of positive widths")
        for width in self.hidden_dims:
            positive_int(width, "hidden_dims")
        object.__setattr__(self, "hidden_dims", tuple(self.hidden_dims))
        if type(self.dueling) is not bool:
            raise ValueError("dueling must be boolean")
        if self.noise != "factorized":
            raise ValueError("expected factorized noise")
        if (type(self.sigma_init) not in (float, int)
                or not 0 <= self.sigma_init <= torch.finfo(torch.float32).max):
            raise ValueError("sigma_init must be nonnegative and within the finite FP32 range")


@dataclass(frozen=True)
class AdvancedModelConfig:
    version: int
    encoder: str
    encoding: PixelEncoding
    chw: tuple[int, int, int]
    vision: VisionConfig
    memory: MemoryConfig
    value: ValueConfig

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or self.encoder != "atari_cnn_final":
            raise ValueError("expected atari_cnn_final encoder and model version 1")
        if self.encoding not in ("raw_uint8", "unit_float32"):
            raise ValueError("expected raw_uint8 or unit_float32 encoding")
        if (not isinstance(self.chw, (list, tuple)) or tuple(self.chw) != ATARI_CHW
                or any(type(n) is not int for n in self.chw)):
            raise ValueError(f"expected chw = {ATARI_CHW}")
        object.__setattr__(self, "chw", tuple(self.chw))
        for name, cls in (("vision", VisionConfig), ("memory", MemoryConfig), ("value", ValueConfig)):
            if not isinstance(getattr(self, name), cls):
                raise ValueError(f"expected {name} settings of type {cls.__name__}")

    @property
    def model_spec(self) -> dict:
        return {"adapter": "advanced_recurrent_quantiles", "version": self.version}

    @classmethod
    def from_dict(cls, settings: dict) -> "AdvancedModelConfig":
        data = dict(settings)
        try:
            data["vision"] = VisionConfig(**data["vision"])
            data["memory"] = MemoryConfig(**data["memory"])
            data["value"] = ValueConfig(**data["value"])
            return cls(**data)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid advanced model settings: {exc}") from exc

    @classmethod
    def read(cls, path: str | Path) -> "AdvancedModelConfig":
        with Path(path).open("rb") as stream:
            return cls.from_dict(tomllib.load(stream))
