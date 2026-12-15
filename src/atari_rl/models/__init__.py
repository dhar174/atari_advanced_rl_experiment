"""Explicit native model construction, independent of SB3 policy factories."""
from copy import deepcopy
from dataclasses import asdict

from torch import Tensor, nn

from ..preprocessing import prepare_atari_pixels
from ..vision import AtariVisualEncoder
from .config import AdvancedModelConfig
from .memory import MemoryCore, State
from .value import QuantileEnsemble
from .vision import StatefulAtariExtractor

__all__ = [
    "AdvancedModelConfig", "AdvancedRecurrentModel", "StatefulAtariExtractor",
    "build_advanced_model", "build_model_pair",
]


class AdvancedRecurrentModel(nn.Module):
    def __init__(self, config: AdvancedModelConfig):
        super().__init__()
        self.config = config
        width = config.vision.features_dim
        # Keep C10's projection after the feedforward C9 stack.
        self.vision_encoder = nn.Sequential(
            AtariVisualEncoder(n_input_channels=config.chw[0], **asdict(config.vision)),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.memory_core = MemoryCore(width, config.memory)
        self.value_head = QuantileEnsemble(config.memory.hidden_size, config.value)

    def initial_state(self, batch_size: int) -> State:
        return self.memory_core.initial_state(batch_size)

    def reset_noise(self) -> None:
        self.value_head.reset_noise()

    def forward(self, observations: Tensor, state: State | None = None, *,
                head_idx: int | None = None, noisy: bool | None = None) -> tuple[Tensor, State]:
        """Accept BCHW or BTCHW. Select quantiles[:, -1] for a final-step readout."""
        pixels = prepare_atari_pixels(observations, encoding=self.config.encoding, chw_shape=self.config.chw)
        if pixels.ndim == 3:
            raise ValueError("expected batched BCHW or BTCHW pixels")
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        features = self.vision_encoder(pixels)
        outputs, next_state = self.memory_core(features, state)
        return self.value_head(outputs, head_idx=head_idx, noisy=noisy), next_state


def build_advanced_model(config: AdvancedModelConfig) -> AdvancedRecurrentModel:
    return AdvancedRecurrentModel(config)


def build_model_pair(config: AdvancedModelConfig) -> tuple[AdvancedRecurrentModel, AdvancedRecurrentModel]:
    """Copy all initialized weights and sampled noise without consuming a second RNG stream."""
    online = build_advanced_model(config)
    return online, deepcopy(online)
