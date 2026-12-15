"""Bounded CPU fixture. The objective is synthetic regression, never an Atari target."""
from dataclasses import asdict, dataclass
from functools import partial
import math
from pathlib import Path
import tomllib

import torch
from torch import Tensor, nn

from ..replay import Sequence, SequenceBatch, SequenceSpec, SequenceStore, UniformSampler
from .recurrent_learner import RecurrentLearner, Schedule


@dataclass(frozen=True)
class SmokeConfig:
    seed: int
    cell: str
    input_size: int
    hidden_size: int
    actions: int
    sequence_length: int
    capacity: int
    batch_size: int
    learning_starts: int
    update_interval: int
    learning_rate: float

    def __post_init__(self):
        if self.cell not in ("lstm", "gru"):
            raise ValueError("cell must be lstm or gru")
        for name, value in asdict(self).items():
            if name not in ("cell", "learning_rate") and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.batch_size > min(self.capacity, self.learning_starts):
            raise ValueError("batch_size exceeds capacity or learning_starts")
        if type(self.learning_rate) is not float or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite float")

    @classmethod
    def read(cls, path: str | Path) -> "SmokeConfig":
        with open(path, "rb") as stream:
            return cls(**tomllib.load(stream))


class TinyModel(nn.Module):
    def __init__(self, config: SmokeConfig):
        super().__init__()
        self.projection = nn.Linear(config.input_size, config.hidden_size)
        cell = nn.LSTM if config.cell == "lstm" else nn.GRU
        self.memory = cell(config.hidden_size, config.hidden_size, batch_first=True)
        self.value = nn.Linear(config.hidden_size, config.actions)

    def forward(self, observations: Tensor) -> Tensor:
        features, _ = self.memory(self.projection(observations).tanh())
        return self.value(features)


def _collect(model: nn.Module, index: int, *, config: SmokeConfig) -> tuple[Sequence, int]:
    # Each sequence is an independent synthetic episode with zero initial memory.
    values = torch.arange(config.sequence_length * config.input_size, dtype=torch.float32)
    observations = ((values + index) * 0.1).sin().reshape(config.sequence_length, config.input_size)
    actions = model(observations.unsqueeze(0))[0].argmax(-1)
    return Sequence(observations, actions), len(actions)


def _evaluate(model: nn.Module, sequences: int, *, config: SmokeConfig) -> float:
    # Independent inputs. Report the fraction of actions equal to zero.
    return sum((_collect(model, -i - 1, config=config)[0].actions == 0).float().mean().item()
               for i in range(sequences)) / sequences


def _targets(target: nn.Module, batch: SequenceBatch) -> Tensor:
    return target(batch.observations) + 1.0


def _loss(online: nn.Module, batch: SequenceBatch, targets: Tensor) -> Tensor:
    if (batch.actions < 0).any() or (batch.actions >= targets.shape[-1]).any():
        raise ValueError("invalid action index")
    error = online(batch.observations) - targets
    chosen = error.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
    return chosen[batch.learning_mask].square().mean()


def build_diagnostic(config: SmokeConfig) -> RecurrentLearner[Sequence, SequenceBatch]:
    """Construct from explicit settings without advancing the caller's CPU RNG."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(config.seed)
        online = TinyModel(config).float()
        target = TinyModel(config).float()
        target.load_state_dict(online.state_dict())
    spec = SequenceSpec(capacity=config.capacity, sequence_length=config.sequence_length,
                        observation_shape=(config.input_size,), observation_dtype="float32",
                        actions=config.actions)
    return RecurrentLearner(
        model_spec={"adapter": "synthetic_recurrent", "version": 1, "cell": config.cell},
        config=asdict(config), online=online, target=target,
        optimizer=torch.optim.Adam(online.parameters(), lr=config.learning_rate),
        replay=SequenceStore(spec, allow_legacy=True), sampler=UniformSampler(config.seed),
        batch_size=config.batch_size, schedule=Schedule(config.learning_starts, config.update_interval),
        collector=partial(_collect, config=config), evaluator=partial(_evaluate, config=config),
        targets=_targets, loss=_loss, gradient_policy="dense",
    )
