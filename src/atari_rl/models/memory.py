"""Batch-first recurrent memory with caller-owned state."""
import torch
from torch import Tensor, nn

from ..se_capacity import positive_int
from ..vision import initialize_vision
from .config import MemoryConfig

State = Tensor | tuple[Tensor, Tensor]


class MemoryCore(nn.Module):
    def __init__(self, input_size: int, config: MemoryConfig):
        super().__init__()
        cell = nn.LSTM if config.cell == "LSTM" else nn.GRU
        self.rnn = cell(positive_int(input_size, "input_size"), config.hidden_size,
                        num_layers=config.layers, batch_first=True)
        initialize_vision(self.rnn)
        for name in (("h0", "c0") if cell is nn.LSTM else ("h0",)):
            template = torch.zeros(config.layers, 1, config.hidden_size)
            if config.learnable_init:
                self.register_parameter(name, nn.Parameter(template))
            else:
                self.register_buffer(name, template)

    def initial_state(self, batch_size: int) -> State:
        positive_int(batch_size, "batch_size")

        def expand(template):
            # Even a single actor must not alias a stored template.
            return template.expand(-1, batch_size, -1).clone(memory_format=torch.contiguous_format)

        h = expand(self.h0)
        return (h, expand(self.c0)) if isinstance(self.rnn, nn.LSTM) else h

    def forward(self, features: Tensor, state: State | None = None) -> tuple[Tensor, State]:
        """Return all [B,T,H] outputs and final state. Callers choose detach boundaries."""
        if features.ndim != 3 or 0 in features.shape or features.size(-1) != self.rnn.input_size:
            raise ValueError(f"expected nonempty features [B,T,{self.rnn.input_size}]")
        device_type = features.device.type
        autocast = (
            features.dtype in (torch.float16, torch.bfloat16)
            and torch.is_autocast_enabled(device_type)
            and features.dtype == torch.get_autocast_dtype(device_type)
        )
        if state is None:
            state = self.initial_state(features.size(0))
            if autocast:
                if isinstance(state, tuple):
                    state = tuple(t.to(features.dtype) for t in state)
                else:
                    state = state.to(features.dtype)
        lstm = isinstance(self.rnn, nn.LSTM)
        if lstm and (not isinstance(state, tuple) or len(state) != 2):
            raise ValueError("LSTM state must be (h, c)")
        shape = (self.rnn.num_layers, features.size(0), self.rnn.hidden_size)
        for tensor in (state if lstm else (state,)):
            if not isinstance(tensor, Tensor) or tensor.shape != shape:
                raise ValueError(f"expected state tensor with shape {shape}")
            dtype_ok = tensor.dtype == features.dtype or (
                autocast and tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
            )
            if tensor.device != features.device or not dtype_ok:
                raise ValueError(f"expected state on {features.device} with dtype {features.dtype}")
        return self.rnn(features, state)
