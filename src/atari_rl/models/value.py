"""C7 factorized noisy layers and per-step ensemble quantile readout."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..se_capacity import positive_int
from .config import ValueConfig


class NoisyLinear(nn.Module):
    def __init__(self, inputs: int, outputs: int, sigma_init: float):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight_mu = nn.Parameter(torch.empty(outputs, inputs).uniform_(-bound, bound))
        self.bias_mu = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))
        self.weight_sigma = nn.Parameter(torch.full_like(self.weight_mu, sigma_init * bound))
        self.bias_sigma = nn.Parameter(torch.full_like(self.bias_mu, sigma_init / math.sqrt(outputs)))
        self.register_buffer("weight_eps", torch.empty_like(self.weight_mu))
        self.register_buffer("bias_eps", torch.empty_like(self.bias_mu))
        self.reset_noise()

    @torch.no_grad()
    def reset_noise(self) -> None:
        def sample(size):
            x = self.bias_eps.new_empty(size).normal_()
            return x.sign() * x.abs().sqrt()

        inputs = sample(self.weight_mu.size(1))
        outputs = sample(self.weight_mu.size(0))
        self.weight_eps.copy_(torch.outer(outputs, inputs))
        self.bias_eps.copy_(outputs)

    def forward(self, x: Tensor, *, noisy: bool) -> Tensor:
        weight, bias = self.weight_mu, self.bias_mu
        if noisy:
            weight = weight + self.weight_sigma * self.weight_eps
            bias = bias + self.bias_sigma * self.bias_eps
        return F.linear(x, weight, bias)


class QuantileEnsemble(nn.Module):
    def __init__(self, input_size: int, config: ValueConfig):
        super().__init__()
        self.config = config
        width = positive_int(input_size, "input_size")
        self.trunk = nn.ModuleList()
        for hidden in config.hidden_dims:
            self.trunk.append(NoisyLinear(width, hidden, config.sigma_init))
            width = hidden

        self.heads = nn.ModuleList()
        for _ in range(config.ensemble_size):
            actions = NoisyLinear(width, config.actions * config.quantiles, config.sigma_init)
            if config.dueling:
                value = NoisyLinear(width, config.quantiles, config.sigma_init)
                self.heads.append(nn.ModuleDict({"value": value, "advantage": actions}))
            else:
                self.heads.append(nn.ModuleDict({"direct": actions}))

    def reset_noise(self) -> None:
        for layer in self.modules():
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()

    def forward(self, features: Tensor, *, head_idx: int | None = None,
                noisy: bool | None = None) -> Tensor:
        """Return [B,T,K,A,N] or [B,T,A,N] for a single ensemble member."""
        if features.ndim != 3:
            raise ValueError("expected [B,T,H] features")
        if noisy is None:
            noisy = self.training
        if type(noisy) is not bool:
            raise ValueError("noisy must be boolean or None")
        if head_idx is not None and (type(head_idx) is not int or not 0 <= head_idx < len(self.heads)):
            raise ValueError(f"head_idx must be an integer in [0, {len(self.heads)})")
        x = features
        for layer in self.trunk:
            x = F.relu(layer(x, noisy=noisy))

        def predict(head):
            shape = (self.config.actions, self.config.quantiles)
            if not self.config.dueling:
                return head["direct"](x, noisy=noisy).unflatten(-1, shape)
            v = head["value"](x, noisy=noisy).unsqueeze(-2)
            a = head["advantage"](x, noisy=noisy).unflatten(-1, shape)
            return v + (a - a.mean(dim=-2, keepdim=True))

        if head_idx is not None:
            return predict(self.heads[head_idx])
        return torch.stack([predict(head) for head in self.heads], dim=2)
