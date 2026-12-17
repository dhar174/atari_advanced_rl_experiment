"""Native stateful extraction for the notebook's recurrent feature path."""
from dataclasses import asdict

from torch import Tensor, nn

from ..preprocessing import ATARI_CHW, PixelEncoding, prepare_atari_pixels
from ..vision import _AtariVisualBackbone, initialize_vision
from .config import MemoryConfig, VisionConfig
from .memory import MemoryCore, State


class StatefulAtariExtractor(nn.Module):
    """Encode BCHW or BTCHW pixels to [B,T,D] features and caller-owned state.

    BCHW is one step. State is (h, c) for LSTM and h for GRU. Each state tensor
    is [layers,B,hidden_size]. Callers choose when to detach or reset state.
    """

    def __init__(
        self, vision: VisionConfig, memory: MemoryConfig, *, encoding: PixelEncoding = "raw_uint8",
    ):
        super().__init__()
        if encoding not in ("raw_uint8", "unit_float32"):
            raise ValueError(f"unknown Atari pixel encoding: {encoding!r}")
        self.encoding = encoding
        visual_options = asdict(vision)
        features_dim = int(visual_options.pop("features_dim"))
        visual_options["d_model"] = int(vision.d_model)
        visual_options["num_heads"] = int(vision.num_heads)
        visual_options["ff_dim"] = int(vision.ff_dim)
        self.vision_backbone = _AtariVisualBackbone(n_input_channels=ATARI_CHW[0], **visual_options)
        self.vision_backbone._initialize_weights()
        self.memory_core = MemoryCore(visual_options["d_model"], memory)
        # C9 projects after recurrence and C10 applies a second projection with SiLU.
        self.final_fc = nn.Linear(memory.hidden_size, features_dim)
        initialize_vision(self.final_fc)
        self.linear = nn.Sequential(nn.Linear(features_dim, features_dim), nn.SiLU())

    def initial_state(self, batch_size: int) -> State:
        return self.memory_core.initial_state(batch_size)

    def forward(self, observations: Tensor, state: State | None = None) -> tuple[Tensor, State]:
        pixels = prepare_atari_pixels(observations, encoding=self.encoding)
        if pixels.ndim == 3:
            raise ValueError("expected batched BCHW or BTCHW pixels")
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        fused = self.vision_backbone(pixels)
        outputs, next_state = self.memory_core(fused, state)
        return self.linear(self.final_fc(outputs)), next_state

    def final_features(self, observations: Tensor, state: State | None = None) -> tuple[Tensor, State]:
        """Return [B,D] final-step features and state from one sequence pass."""
        features, next_state = self(observations, state)
        return features[:, -1], next_state
