"""Choose actions from already-computed recurrent scores."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

BehaviorMode = Literal["warmup_random", "epsilon_greedy", "greedy", "noisy"]


@dataclass(frozen=True)
class BehaviorChoice:
    mode: BehaviorMode
    head: int | None = None
    policy_version: int | None = None
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("warmup_random", "epsilon_greedy", "greedy", "noisy"):
            raise ValueError("unknown behavior mode")
        if isinstance(self.epsilon, bool) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if self.mode != "epsilon_greedy" and self.epsilon != 0:
            raise ValueError("epsilon applies to epsilon_greedy behavior")
        for name, value in (("head", self.head), ("policy_version", self.policy_version)):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")


def select_behavior(
    scores: Tensor, choices: tuple[BehaviorChoice, ...], *, rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[dict[str, object], ...]]:
    """Select from [B,A] values or [B,K,A,N] quantiles with an explicit RNG.

    For quantiles, a missing head means an ensemble mean. Noise comes from the
    supplied scores. The caller chooses the model mode and noise lifetime.
    """
    if (scores.ndim not in (2, 4) or 0 in scores.shape or scores.shape[0] != len(choices)
            or not scores.is_floating_point() or not torch.isfinite(scores).all()):
        raise ValueError("expected finite scores [B,A] or quantiles [B,K,A,N] for every lane")
    action_count = scores.shape[1 if scores.ndim == 2 else 2]
    for choice in choices:
        if choice.head is not None and (scores.ndim != 4 or choice.head >= scores.shape[1]):
            raise ValueError("behavior head is outside the score ensemble")
    actions = np.empty(len(choices), dtype=np.int64)
    behavior = []
    for lane, choice in enumerate(choices):
        source = choice.mode
        if source == "epsilon_greedy":
            source = "epsilon_random" if rng.random() < choice.epsilon else "greedy"
        randomized = source in ("warmup_random", "epsilon_random")
        if randomized:
            actions[lane] = rng.integers(action_count)
        else:
            values = scores[lane]
            if scores.ndim == 4:
                values = values.mean(dim=0) if choice.head is None else values[choice.head]
                values = values.mean(dim=-1)
            actions[lane] = values.argmax().item()
        behavior.append({"source": source, "head": None if randomized else choice.head,
                         "policy_version": choice.policy_version})
    return actions, tuple(behavior)
