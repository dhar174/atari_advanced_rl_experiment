"""Own the lifecycle. Inject collection, replay, and all target/loss semantics."""
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from typing import Generic, Literal, TypeVar

import torch
from torch import Tensor, nn

from ..actors.session import ActionSelector, RecurrentActorSession
from ..counters import sequence_positions
from ..recurrent_replay import RecurrentReplayRow
from ..recurrent_replay_store import RecurrentReplayBatch, RecurrentReplayStore, RecurrentUniformSampler
from ..replay import Batch, Replay, Sampler
from ..replay_windows import ReplayWindowAssembler
from .replay_history import PreparedRecurrentBatch, ReplayReadiness
from .targets import RecurrentAlignment, build_recurrent_alignment


Item = TypeVar("Item")
Sample = TypeVar("Sample", bound=Batch)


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


@dataclass(frozen=True)
class _ActorCollection:
    actor: RecurrentActorSession
    select_actions: ActionSelector
    windows: ReplayWindowAssembler


class RecurrentLearner(Generic[Item, Sample]):
    """Collect fixed rows or opt into lane-based collection with a native FIFO.

    The fixed-row collector receives a zero-based sequence number and returns
    (item, decisions). Native collection counts accepted ticks independently
    of the number of padded replay rows they publish.

    Evaluation receives only the inference model and a fixed work budget.
    Target and loss functions receive their respective model and the same batch.
    """

    _actor_collection: _ActorCollection | None = None

    def __init__(
        self, *, model_spec: Mapping, config: Mapping, online: nn.Module, target: nn.Module,
        optimizer: torch.optim.Optimizer, replay: Replay[Item], sampler: Sampler[Item, Sample],
        batch_size: int, schedule: Schedule,
        collector: Callable[[nn.Module, int], tuple[Item, int]] | None = None,
        evaluator: Callable[[nn.Module, int], float], targets: Callable[[nn.Module, Sample], Tensor] | None = None,
        loss: Callable[[nn.Module, Sample, Tensor], Tensor] | None = None,
        chronology_objective: Callable[[PreparedRecurrentBatch, RecurrentAlignment], Tensor] | None = None,
        metrics: Callable[[str, dict[str, float]], None] | None = None,
        gradient_policy: Literal["dense", "active"] = "active",
    ):
        _check_ownership(online, target, optimizer)
        if isinstance(replay, RecurrentReplayStore) != (collector is None):
            raise ValueError("use actor collection with native recurrent replay, or supply a fixed-row collector")
        legacy = callable(targets) and callable(loss) and chronology_objective is None
        chronology = callable(chronology_objective) and targets is None and loss is None
        if not (legacy or chronology):
            raise ValueError("choose either targets and loss or one chronology objective")
        if chronology and (not isinstance(replay, RecurrentReplayStore)
                           or not isinstance(sampler, RecurrentUniformSampler)):
            raise ValueError("chronology updates require native recurrent FIFO and uniform sampler")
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
        self.chronology_objective = chronology_objective

    def attach_actor_collection(self, actor: RecurrentActorSession, select_actions: ActionSelector) -> None:
        """Attach a fresh actor session using identities for this environment session.

        After restore, use a fresh environment and actor identities or episode
        namespace. Replay and sampler restore separately from live actor carry.
        """
        if not isinstance(self.replay, RecurrentReplayStore):
            raise ValueError("actor collection requires a native recurrent FIFO")
        if self._actor_collection is not None:
            raise RuntimeError("an actor collection is already attached")
        self._actor_collection = _ActorCollection(
            actor, select_actions,
            ReplayWindowAssembler(self.replay.spec.window, actor.actor_ids,
                                  first_sequence_id=self.counters.collected_sequences),
        )

    def _publish_actor_rows(self, rows: tuple[RecurrentReplayRow, ...], decisions: int) -> None:
        if rows:
            replay = self.replay
            if not isinstance(replay, RecurrentReplayStore):
                raise RuntimeError("actor collection requires a native recurrent FIFO")
            replay.append_many(rows)
        self.counters.collected_sequences += len(rows)
        self.counters.real_agent_decisions += decisions

    def drain_collection(self) -> int:
        """Publish pending native rows without counting additional decisions."""
        collection = self._actor_collection
        if collection is None:
            raise RuntimeError("attach native actor collection before draining")
        return len(collection.windows.drain(publish=lambda rows: self._publish_actor_rows(rows, 0)))

    def _collect_actor_tick(self) -> int:
        collection = self._actor_collection
        if collection is None:
            raise RuntimeError("attach native actor collection before collecting")

        def publish(records):
            collection.windows.append_tick(records, publish=lambda rows: self._publish_actor_rows(rows, len(records)))

        collection.actor.collect(collection.select_actions, publish)
        return len(collection.actor.actor_ids)

    def collect(self, sequences: int = 1) -> int:
        """Run collection and return accepted decisions.

        The count requests rows for the fixed collector or vector ticks for
        an attached native actor. A tick can publish zero or multiple rows.
        """
        if type(sequences) is not int or sequences < 1:
            raise ValueError("sequences must be a positive integer")
        decisions = 0
        with _mode(self.online, False), torch.no_grad():
            for _ in range(sequences):
                if self.collector is None:
                    decisions += self._collect_actor_tick()
                    continue
                item, count = self.collector(self.online, self.counters.collected_sequences)
                if type(count) is not int or count < 1:
                    raise ValueError("collector returned an invalid decision count")
                self.replay.append(item)
                self.counters.collected_sequences += 1
                self.counters.real_agent_decisions += count
                decisions += count
        return decisions

    def can_update(self) -> bool:
        if not self.schedule.due(self.counters.collected_sequences):
            return False
        if self.chronology_objective is not None:
            return self.chronology_readiness().ready
        return len(self.replay) >= self.batch_size

    def chronology_readiness(self) -> ReplayReadiness:
        """Inspect the current FIFO's eligible rows without changing sampler state."""
        if self.chronology_objective is None:
            raise RuntimeError("chronology readiness requires the chronology update contract")
        return self.sampler.chronology_readiness(self.replay, self.batch_size)

    def _validate(self, batch: Sample, *, already_validated: bool = False) -> tuple[int, int]:
        if not already_validated:
            batch.validate()
        if batch.learning_mask.ndim != 2 or batch.learning_mask.shape[0] != self.batch_size:
            raise ValueError("expected [batch_size, time] masks")
        valid, burn = sequence_positions(batch.learning_mask, batch.burn_in_mask)
        if not valid:
            raise ValueError("no valid learning positions")
        return valid, burn

    def sample_batch(self) -> Sample:
        """Account for successful sampling separately from completed updates."""
        if self.chronology_objective is not None:
            if not self.schedule.due(self.counters.collected_sequences):
                raise RuntimeError("replay or update schedule is not ready")
            # This draw rechecks eligibility on the same snapshot it materializes.
            batch = self.sampler.sample_chronology(self.replay, self.batch_size)
            valid, burn = self._validate(batch, already_validated=True)
            transitions = int(batch.raw.transition_valid.sum())
        elif not self.can_update():
            raise RuntimeError("replay or update schedule is not ready")
        else:
            batch = self.sampler.sample(self.replay, self.batch_size)
            valid, burn = self._validate(batch)
            transitions = (int(batch.transition_valid.sum()) if isinstance(batch, RecurrentReplayBatch)
                           else batch.learning_mask.numel())
        self.counters.sampled_transitions += transitions
        self.counters.sampled_valid_learning_positions += valid
        self.counters.burn_in_positions += burn
        return batch

    def update(self, batch: Sample) -> float:
        """Perform one scheduled step. Return the detached scalar loss."""
        chronology = self.chronology_objective is not None
        if (chronology and not isinstance(batch, PreparedRecurrentBatch)
                or not chronology and isinstance(batch, PreparedRecurrentBatch)):
            raise ValueError("batch type disagrees with the learner update contract")
        ready = (self.schedule.due(self.counters.collected_sequences) if chronology else self.can_update())
        if not ready:
            raise RuntimeError("replay or update schedule is not ready")
        self._validate(batch)
        with _mode(self.online, True), _mode(self.target, False):
            if chronology:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    device_type = batch.chronology.observations.device.type
                    # A no-grad burn-in cast must not be reused for gradient-enabled learning.
                    autocast = (torch.autocast(device_type=device_type, dtype=torch.get_autocast_dtype(device_type),
                                               cache_enabled=False)
                                if torch.is_autocast_enabled(device_type) else nullcontext())
                    with autocast:
                        alignment = build_recurrent_alignment(
                            self.online, self.target, batch.chronology, horizon=batch.raw.window.horizon,
                        )
                    loss = self.chronology_objective(batch, alignment)
            else:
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
        if self._actor_collection is not None and self._actor_collection.windows.has_pending_learning:
            raise RuntimeError("drain native actor collection before checkpointing")
        if isinstance(self.replay, RecurrentReplayStore):
            self.replay.validate_history(self.counters)
        return snapshot(self)

    @classmethod
    def load_state_dict(cls, state: dict, *, build: Callable[[], "RecurrentLearner"]) -> "RecurrentLearner":
        """Return a newly built learner. The supplied factory must create fresh components."""
        from .state import restore
        learner = build()
        if learner._actor_collection is not None:
            raise ValueError("attach a fresh native actor collection after checkpoint restore")
        return restore(learner, state)
