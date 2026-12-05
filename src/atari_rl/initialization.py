"""Plan project-owned initialization writes before applying any of them."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


Rule = Literal["kaiming", "xavier_normal", "xavier_uniform", "orthogonal", "constant"]


@dataclass(frozen=True)
class _Assignment:
    owner: str
    rule: Rule
    value: float


class InitializationPlan:
    """Specialized claims win over generic defaults, with one write per tensor."""

    def __init__(self, root: nn.Module):
        self._parameters = tuple(root.parameters())
        self._assignments: dict[int, _Assignment] = {}

    def claim(self, parameter: nn.Parameter, owner: str, rule: Rule, value: float = 1.0,
              *, fallback: bool = False) -> None:
        if parameter is None:
            # Legacy optional paths can still refer to an absent weight (issue #11).
            raise AttributeError(f"missing parameter in initialization owner {owner}")
        key = id(parameter)
        if key in self._assignments and fallback:
            return
        assignment = _Assignment(owner, rule, value)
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
