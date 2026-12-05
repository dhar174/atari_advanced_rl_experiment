"""Plan project-owned initialization writes before applying any of them."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


Rule = Literal[
    "kaiming", "xavier_normal", "xavier_uniform", "orthogonal", "constant", "padded_embedding",
    "preserve",
]


@dataclass(frozen=True)
class _Assignment:
    owner: str
    rule: Rule
    value: float
    padding_idx: int | None


class InitializationPlan:
    """Specialized claims win over generic defaults, with one write per tensor."""

    def __init__(self, root: nn.Module):
        self._parameters = tuple(root.parameters())
        self._assignments: dict[int, _Assignment] = {}

    def claim(self, parameter: nn.Parameter, owner: str, rule: Rule, value: float = 1.0,
              *, fallback: bool = False, padding_idx: int | None = None) -> None:
        if parameter is None:
            raise AttributeError(f"missing parameter in initialization owner {owner}")
        key = id(parameter)
        if key in self._assignments and fallback:
            return
        assignment = _Assignment(owner, rule, value, padding_idx)
        prior = self._assignments.get(key)
        if prior is not None and prior != assignment:
            raise ValueError(f"conflicting initialization owners: {prior.owner} and {owner}")
        self._assignments[key] = assignment

    @torch.no_grad()
    def apply(self) -> None:
        # parameters() de-duplicates shared Parameter objects in registration order.
        # An unclaimed parameter retains its constructor or library policy.
        for parameter in self._parameters:
            assignment = self._assignments.get(id(parameter))
            if assignment is None:
                continue
            match assignment.rule:
                case "kaiming":
                    nn.init.kaiming_normal_(parameter, nonlinearity="relu")
                case "xavier_normal":
                    nn.init.xavier_normal_(parameter, gain=assignment.value)
                case "xavier_uniform":
                    nn.init.xavier_uniform_(parameter)
                case "orthogonal":
                    nn.init.orthogonal_(parameter)
                case "constant":
                    nn.init.constant_(parameter, assignment.value)
                case "padded_embedding":
                    # Apply the full-weight Xavier policy without writing the saved
                    # parameter twice or changing the fan-in/fan-out of other rows.
                    weight = nn.init.xavier_normal_(torch.empty_like(parameter))
                    weight[assignment.padding_idx].zero_()
                    parameter.copy_(weight)
                case "preserve":
                    continue


def claim_embedding(plan: InitializationPlan, path: str, module: nn.Embedding) -> None:
    owner = f"{path or 'Embedding'}.weight"
    if not module.weight.requires_grad:
        plan.claim(module.weight, owner, "preserve")
    elif module.padding_idx is None:
        plan.claim(module.weight, owner, "xavier_normal")
    else:
        if not 0 <= module.padding_idx < module.weight.shape[0]:
            raise ValueError(f"{path or 'Embedding'}: padding index is out of range")
        plan.claim(module.weight, owner, "padded_embedding", padding_idx=module.padding_idx)


def claim_attention(plan: InitializationPlan, path: str, module: nn.MultiheadAttention) -> None:
    owner = path or "MultiheadAttention"
    width = module.embed_dim
    packed = module.in_proj_weight
    split = (
        ("q_proj_weight", module.q_proj_weight, (width, width)),
        ("k_proj_weight", module.k_proj_weight, (width, module.kdim)),
        ("v_proj_weight", module.v_proj_weight, (width, module.vdim)),
    )

    def weight(name: str, param: nn.Parameter | None, shape: tuple[int, ...]) -> None:
        if param is None or tuple(param.shape) != shape:
            raise ValueError(f"{owner}: invalid {name} projection, expected shape {shape}")
        plan.claim(param, f"{owner}.{name}", "xavier_normal")

    if packed is not None:
        if any(param is not None for _, param, _ in split) or module.kdim != width or module.vdim != width:
            raise ValueError(f"{owner}: contradictory packed and split projection layout")
        weight("in_proj_weight", packed, (3 * width, width))
    else:
        if module.kdim == module.vdim == width:
            raise ValueError(f"{owner}: packed projection is required for equal input dimensions")
        for name, param, shape in split:
            weight(name, param, shape)
    weight("out_proj.weight", module.out_proj.weight, (width, width))
    for name, bias, size in (("in_proj_bias", module.in_proj_bias, 3 * width),
                             ("out_proj.bias", module.out_proj.bias, width)):
        if bias is not None:
            if tuple(bias.shape) != (size,):
                raise ValueError(f"{owner}: invalid {name} bias, expected shape {(size,)}")
            plan.claim(bias, f"{owner}.{name}", "constant", 0)

    if (module.bias_k is None) != (module.bias_v is None):
        raise ValueError(f"{owner}: bias_k and bias_v must both be present or both absent")
    if module.bias_k is not None:
        weight("bias_k", module.bias_k, (1, 1, width))
        weight("bias_v", module.bias_v, (1, 1, width))


def tensor_statistics(tensor: torch.Tensor) -> dict[str, float | int]:
    value = tensor.detach()
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    if not value.isfinite().all():
        raise FloatingPointError("nonfinite initialization diagnostic")
    return {
        "count": value.numel(),
        "mean": value.mean().item(),
        "std": value.std(unbiased=False).item(),
        "min": value.min().item(),
        "max": value.max().item(),
    }
