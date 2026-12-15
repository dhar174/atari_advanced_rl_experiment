"""Own the lifecycle. Inject collection, replay, and all target/loss semantics."""
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Generic, Literal, Protocol, TypeVar

import torch
from torch import Tensor, nn

from ..counters import sequence_positions


class Stateful(Protocol):
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


Item = TypeVar("Item")


class Batch(Protocol):
    """Positions use [batch, time]. The sampler owns the remaining fields."""
    learning_mask: Tensor
    burn_in_mask: Tensor

    def validate(self) -> None: ...


Sample = TypeVar("Sample", bound=Batch)


class Replay(Stateful, Protocol[Item]):
    def validate_history(self, counters: "Counters") -> None: ...
    def append(self, item: Item) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Item: ...


class Sampler(Stateful, Protocol[Item, Sample]):
    rng_coverage: str | None

    def sample(self, replay: Replay[Item], size: int) -> Sample: ...


@dataclass
class Counters:
    collected_sequences: int = 0
    real_agent_decisions: int = 0
    sampled_transitions: int = 0
    sampled_valid_learning_positions: int = 0
    burn_in_positions: int = 0
    optimizer_updates: int = 0


@dataclass
class Schedule:
    """One update per eligible collection boundary, measured in sequences."""
    learning_starts: int
    update_interval: int
    last_update_at: int = 0

    def boundary(self, collected: int) -> int:
        if collected < self.learning_starts:
            return 0
        return collected - (collected - self.learning_starts) % self.update_interval

    def due(self, collected: int) -> bool:
        return self.boundary(collected) > self.last_update_at


@contextmanager
def _mode(module: nn.Module, training: bool):
    previous = [(child, child.training) for child in module.modules()]
    try:
        module.train(training)
        yield
    finally:
        for child, flag in previous:
            child.training = flag


def _check_ownership(online: nn.Module, target: nn.Module, optimizer: torch.optim.Optimizer):
    def storage(model):
        return {t.untyped_storage().data_ptr() for t in (*model.parameters(), *model.buffers())
                if t.numel()}

    if {id(m) for m in online.modules()} & {id(m) for m in target.modules()}:
        raise ValueError("online and target cannot share module objects")
    if storage(online) & storage(target):
        raise ValueError("online and target storage must be independent")
    expected = {id(p) for p in online.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if not expected or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("optimizer must own each trainable online parameter exactly once")


def validate_adam_settings(group: dict, parameters: list[Tensor]) -> None:
    """Check scalars in the arithmetic range used by each parameter group."""
    lr, eps, decay = group["lr"], group["eps"], group["weight_decay"]
    if any(type(v) not in (int, float) or v < 0 or not math.isfinite(v)
           for v in (lr, eps, decay)):
        raise ValueError("invalid Adam learning rate, epsilon or weight decay")
    for dtype in {p.dtype for p in parameters}:
        limits = torch.finfo(dtype)
        # Adam divides lr by the first-moment bias correction before addcdiv.
        if lr > limits.max * (1 - group["betas"][0]) or decay > limits.max:
            raise ValueError(f"Adam rate or weight decay exceeds {dtype} range")
        if not limits.tiny <= eps <= limits.max:
            raise ValueError(f"Adam epsilon must be positive and normal in {dtype}")


@torch.no_grad()
def _check_adam_step(optimizer: torch.optim.Adam) -> None:
    for group in optimizer.param_groups:
        validate_adam_settings(group, group["params"])
        for p in group["params"]:
            if p.grad is None:
                continue
            # Coupled decay is added after maximize flips the gradient sign.
            effective = -p.grad if group["maximize"] else p.grad
            if group["weight_decay"]:
                effective = effective.add(p, alpha=group["weight_decay"])
            if not torch.isfinite(effective.square()).all():
                raise ValueError("unsafe Adam effective gradient magnitude")


class RecurrentLearner(Generic[Item, Sample]):
    """Collector receives a zero-based sequence number and returns (item, decisions).

    Evaluation receives only the inference model and a fixed work budget.
    Target and loss functions receive their respective model and the same batch.
    """

    def __init__(
        self, *, model_spec: Mapping, config: Mapping, online: nn.Module, target: nn.Module,
        optimizer: torch.optim.Optimizer, replay: Replay[Item], sampler: Sampler[Item, Sample],
        batch_size: int, schedule: Schedule, collector: Callable[[nn.Module, int], tuple[Item, int]],
        evaluator: Callable[[nn.Module, int], float], targets: Callable[[nn.Module, Sample], Tensor],
        loss: Callable[[nn.Module, Sample, Tensor], Tensor],
        metrics: Callable[[str, dict[str, float]], None] | None = None,
        gradient_policy: Literal["dense", "active"] = "active",
    ):
        _check_ownership(online, target, optimizer)
        for name, value in (("batch_size", batch_size), ("learning_starts", schedule.learning_starts),
                            ("update_interval", schedule.update_interval)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if gradient_policy not in ("dense", "active"):
            raise ValueError("expected dense or active gradient policy")
        self.gradient_policy = gradient_policy
        self.model_spec, self.config = dict(model_spec), dict(config)
        self.online, self.target = online, target.requires_grad_(False).eval()
        self.optimizer, self.replay, self.sampler = optimizer, replay, sampler
        self.batch_size, self.schedule, self.counters = batch_size, schedule, Counters()
        self.collector, self.evaluator = collector, evaluator
        self.targets, self.loss, self.metrics = targets, loss, metrics

    def collect(self, sequences: int = 1) -> int:
        """Insert whole sequences and return the number of decisions collected."""
        if type(sequences) is not int or sequences < 1:
            raise ValueError("sequences must be a positive integer")
        decisions = 0
        with _mode(self.online, False), torch.no_grad():
            for _ in range(sequences):
                item, count = self.collector(self.online, self.counters.collected_sequences)
                if type(count) is not int or count < 1:
                    raise ValueError("collector returned an invalid decision count")
                self.replay.append(item)
                self.counters.collected_sequences += 1
                self.counters.real_agent_decisions += count
                decisions += count
        return decisions

    def can_update(self) -> bool:
        return (len(self.replay) >= self.batch_size
                and self.schedule.due(self.counters.collected_sequences))

    def _validate(self, batch: Sample) -> tuple[int, int]:
        batch.validate()
        if batch.learning_mask.ndim != 2 or batch.learning_mask.shape[0] != self.batch_size:
            raise ValueError("expected [batch_size, time] masks")
        valid, burn = sequence_positions(batch.learning_mask, batch.burn_in_mask)
        if not valid:
            raise ValueError("no valid learning positions")
        return valid, burn

    def sample_batch(self) -> Sample:
        """Account for successful sampling separately from completed updates."""
        if not self.can_update():
            raise RuntimeError("replay or update schedule is not ready")
        batch = self.sampler.sample(self.replay, self.batch_size)
        valid, burn = self._validate(batch)
        self.counters.sampled_transitions += batch.learning_mask.numel()
        self.counters.sampled_valid_learning_positions += valid
        self.counters.burn_in_positions += burn
        return batch

    def update(self, batch: Sample) -> float:
        """Perform one scheduled step. Return the detached scalar loss."""
        if not self.can_update():
            raise RuntimeError("replay or update schedule is not ready")
        self._validate(batch)
        with _mode(self.online, True), _mode(self.target, False):
            with torch.no_grad():
                targets = self.targets(self.target, batch).detach()
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(self.online, batch, targets)
            if loss.ndim or not torch.isfinite(loss):
                raise ValueError("expected a finite scalar loss")
            loss.backward()
            active = False
            for name, parameter in self.online.named_parameters():
                if not parameter.requires_grad:
                    continue
                if parameter.grad is None and self.gradient_policy == "dense":
                    raise ValueError(f"missing online gradient for {name}")
                if parameter.grad is None:
                    continue
                active = True
                if not torch.isfinite(parameter.grad).all():
                    raise ValueError(f"nonfinite online gradient for {name}")
            if not active:
                raise ValueError("loss produced no online gradient")
            if isinstance(self.optimizer, torch.optim.Adam):
                _check_adam_step(self.optimizer)
            self.optimizer.step()
            self.counters.optimizer_updates += 1
            self.schedule.last_update_at = self.schedule.boundary(self.counters.collected_sequences)
        value = loss.detach().item()
        if self.metrics is not None:
            self.metrics("update", {"loss": value})
        return value

    def evaluate(self, sequences: int = 1) -> float:
        """Run an isolated evaluator with no access to training replay or sampler."""
        if type(sequences) is not int or sequences < 1:
            raise ValueError("evaluation sequences must be a positive integer")
        with _mode(self.online, False), torch.no_grad():
            score = float(self.evaluator(self.online, sequences))
        if self.metrics is not None:
            self.metrics("evaluation", {"score": score})
        return score

    def state_dict(self) -> dict:
        """Snapshot owned state for a checkpoint adapter at a lifecycle boundary."""
        from .state import snapshot
        return snapshot(self)

    @classmethod
    def load_state_dict(cls, state: dict, *, build: Callable[[], "RecurrentLearner"]) -> "RecurrentLearner":
        """Return a newly built learner. The supplied factory must create fresh components."""
        from .state import restore
        return restore(build(), state)
