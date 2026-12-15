"""Opt-in lifecycle observation for caller-driven recurrent runs."""
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Generic, Literal, Self, TypeVar

from ..artifacts import preserve_primary_error
from .recurrent_learner import Item, RecurrentLearner, Sample

EventKind = Literal["run_start", "collection", "update", "evaluation", "checkpoint",
                    "profile", "gradients", "run_end"]
Scalar = int | float
Result = TypeVar("Result")


@dataclass(frozen=True, slots=True)
class RunEvent:
    kind: EventKind
    counters: Mapping[str, int]
    replay_sequences: int
    scalars: Mapping[str, Scalar]
    outcome: Literal["completed", "failed"] | None = None

    def __post_init__(self):
        counters = dict(self.counters)
        scalars = dict(self.scalars)
        for name, value in scalars.items():
            if (not isinstance(name, str) or not name or type(value) not in (int, float)
                    or (type(value) is float and not math.isfinite(value))):
                raise ValueError("event metrics must be named finite scalars")
        if any(type(value) is not int or value < 0 for value in counters.values()):
            raise ValueError("event counters must be nonnegative integers")
        if type(self.replay_sequences) is not int or self.replay_sequences < 0:
            raise ValueError("replay occupancy must be a nonnegative integer")
        object.__setattr__(self, "counters", MappingProxyType(counters))
        object.__setattr__(self, "scalars", MappingProxyType(scalars))


class ObserverError(RuntimeError):
    """An event sink failed. A completed learner operation remains committed."""


class ObservedRun(Generic[Item, Sample]):
    """Wrap learner calls while the caller retains scheduling and resource ownership."""

    def __init__(self, learner: RecurrentLearner[Item, Sample],
                 observers: Iterable[Callable[[RunEvent], None]]):
        self._learner = learner
        self._observers = tuple(observers)
        self._active = False

    def _require_active(self):
        if not self._active:
            raise RuntimeError("observed operations require an active run")

    def _publish(self, kind: EventKind, scalars: Mapping[str, Scalar] | None = None, *,
                 outcome: Literal["completed", "failed"] | None = None) -> None:
        event = RunEvent(kind, vars(self._learner.counters), len(self._learner.replay), scalars or {}, outcome)
        first_failure = None
        for index, observer in enumerate(self._observers):
            try:
                observer(event)
            except Exception as error:
                failure = ObserverError(f"observer {index} failed during {kind}")
                if kind != "run_end":
                    raise failure from error
                if first_failure is None:
                    first_failure = (failure, error)
                else:
                    first_failure[0].add_note(f"{failure}: {type(error).__name__}: {error}")
        if first_failure is not None:
            failure, cause = first_failure
            raise failure from cause

    def __enter__(self) -> Self:
        if self._active:
            raise RuntimeError("observed run is already active")
        self._active = True
        try:
            self._publish("run_start")
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, exc_type, error, traceback) -> None:
        try:
            with preserve_primary_error("publish run_end", error):
                try:
                    self._publish("run_end", outcome="failed" if error is not None else "completed")
                except ObserverError as failure:
                    if error is not None:
                        cause = failure.__cause__
                        if cause is not None:
                            error.add_note(f"{failure}: {type(cause).__name__}: {cause}")
                        for note in getattr(failure, "__notes__", ()):
                            error.add_note(note)
                    raise
        finally:
            self._active = False

    def collect(self, sequences: int = 1) -> int:
        self._require_active()
        decisions = self._learner.collect(sequences)
        self._publish("collection", {"decisions": decisions})
        return decisions

    def can_update(self) -> bool:
        self._require_active()
        return self._learner.can_update()

    def sample_batch(self) -> Sample:
        self._require_active()
        return self._learner.sample_batch()

    def update(self, batch: Sample) -> float:
        self._require_active()
        loss = self._learner.update(batch)
        self._publish("update", {"loss": loss})
        return loss

    def evaluate(self, sequences: int = 1) -> float:
        self._require_active()
        score = self._learner.evaluate(sequences)
        self._publish("evaluation", {"score": score})
        return score

    def checkpoint(self, write: Callable[[], Result]) -> Result:
        self._require_active()
        result = write()
        self._publish("checkpoint")
        return result

    def report(self, kind: Literal["profile", "gradients"], scalars: Mapping[str, Scalar]) -> None:
        """Publish measured scalars after the caller's measurement ends."""
        self._require_active()
        if kind not in ("profile", "gradients"):
            raise ValueError("report accepts profile or gradients")
        self._publish(kind, scalars)
