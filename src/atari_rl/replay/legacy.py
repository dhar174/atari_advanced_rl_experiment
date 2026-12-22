"""Native sequence replay contracts and a bounded CPU reference implementation."""
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Protocol, TYPE_CHECKING, TypeVar

import torch
from torch import Tensor

from ..counters import sequence_positions

if TYPE_CHECKING:
    from ..learners.recurrent_learner import Counters


class Stateful(Protocol):
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


class Batch(Protocol):
    """The learner only needs masks and validation from the sampled batch."""
    learning_mask: Tensor
    burn_in_mask: Tensor

    def validate(self) -> None: ...


Item = TypeVar("Item")
Sample_co = TypeVar("Sample_co", bound=Batch, covariant=True)


class Replay(Stateful, Protocol[Item]):
    def append(self, item: Item) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Item: ...
    def validate_history(self, counters: "Counters") -> None: ...


class Sampler(Stateful, Protocol[Item, Sample_co]):
    rng_coverage: str | None

    def sample(self, replay: Replay[Item], size: int) -> Sample_co: ...


_OBSERVATION_DTYPES = {"float32": torch.float32, "uint8": torch.uint8}
_REPLAY_VERSION = 1


@dataclass(frozen=True, kw_only=True)
class SequenceSpec:
    """Capacity counts complete rows. Each row carries a fixed number of actions."""
    capacity: int
    sequence_length: int
    observation_shape: tuple[int, ...]
    observation_dtype: str
    actions: int
    successor_observation: bool = False
    transition_metadata: bool = False

    def __post_init__(self):
        for name in ("capacity", "sequence_length", "actions"):
            n = getattr(self, name)
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (not isinstance(self.observation_shape, tuple) or not self.observation_shape
                or any(type(n) is not int or n < 1 for n in self.observation_shape)):
            raise ValueError("observation_shape must be a nonempty tuple of positive integers")
        if not isinstance(self.observation_dtype, str) or self.observation_dtype not in _OBSERVATION_DTYPES:
            raise ValueError("observation_dtype must be float32 or uint8")
        if type(self.successor_observation) is not bool or type(self.transition_metadata) is not bool:
            raise ValueError("successor_observation and transition_metadata must be boolean")
        if self.transition_metadata and not self.successor_observation:
            raise ValueError("transition metadata requires a successor observation")


@dataclass
class Sequence:
    """A single complete row. Omitted masks mean all learning and no burn-in."""
    observations: Tensor
    actions: Tensor
    learning_mask: Tensor | None = None
    burn_in_mask: Tensor | None = None
    rewards: Tensor | None = None
    terminated: Tensor | None = None
    truncated: Tensor | None = None


def _cpu_tensor(value: object) -> bool:
    return isinstance(value, Tensor) and value.device.type == "cpu" and value.layout == torch.strided


def _validate_observations(observations: Tensor) -> None:
    if not _cpu_tensor(observations) or observations.dtype not in _OBSERVATION_DTYPES.values():
        raise ValueError("expected CPU float32 or uint8 observations")
    if observations.dtype == torch.float32 and not torch.isfinite(observations).all():
        raise ValueError("expected finite observations")


def _validate_masks(learning: Tensor | None, burn_in: Tensor | None, shape: torch.Size) -> None:
    if any(not _cpu_tensor(mask) or mask.shape != shape for mask in (learning, burn_in)):
        raise ValueError("sequence position masks must be CPU tensors matching the actions")
    sequence_positions(learning, burn_in)


def _validate_transitions(
    rewards: Tensor | None,
    terminated: Tensor | None,
    truncated: Tensor | None,
    shape: torch.Size,
    *,
    successor: bool,
) -> None:
    values = (rewards, terminated, truncated)
    if all(value is None for value in values):
        return
    if not successor:
        raise ValueError("transition metadata requires a successor observation")
    if any(not _cpu_tensor(value) or value.shape != shape for value in values):
        raise ValueError("rewards, terminated and truncated must be supplied together and match the actions")
    if rewards.dtype != torch.float32 or not torch.isfinite(rewards).all():
        raise ValueError("expected finite float32 rewards")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
        raise ValueError("termination and truncation flags must be boolean")


@dataclass
class SequenceBatch:
    """Observations [B,O,...]; actions, masks and optional transitions [B,T]."""
    observations: Tensor
    actions: Tensor
    learning_mask: Tensor
    burn_in_mask: Tensor
    rewards: Tensor | None = None
    terminated: Tensor | None = None
    truncated: Tensor | None = None

    def validate(self) -> None:
        _validate_observations(self.observations)
        if not _cpu_tensor(self.actions) or self.actions.dtype != torch.long or self.actions.ndim != 2:
            raise ValueError("expected int64 CPU action positions [B,T]")
        b, t = self.actions.shape
        obs = self.observations
        if obs.ndim < 3 or 0 in obs.shape or b != obs.shape[0] or not t or obs.shape[1] not in (t, t + 1):
            raise ValueError("observations must align with action positions and an optional successor")
        if (self.actions < 0).any():
            raise ValueError("action indices must be nonnegative")
        _validate_masks(self.learning_mask, self.burn_in_mask, self.actions.shape)
        if not self.learning_mask.any(dim=1).all():
            raise ValueError("each replay sequence needs valid learning positions")
        _validate_transitions(self.rewards, self.terminated, self.truncated, self.actions.shape,
                              successor=obs.shape[1] == t + 1)


def _row_payload(row: Sequence) -> dict:
    return {field.name: value.detach().clone(memory_format=torch.contiguous_format)
            for field in fields(Sequence) if (value := getattr(row, field.name)) is not None}


class SequenceStore:
    """FIFO of owned rows. Indexed reads and snapshots also own their tensors."""
    def __init__(self, spec: SequenceSpec, *, allow_legacy: bool = False):
        self.spec = spec
        self._allow_legacy = allow_legacy
        self._items: deque[Sequence] = deque(maxlen=spec.capacity)

    def _checked_copy(self, item: Sequence) -> Sequence:
        spec = self.spec
        obs, actions = item.observations, item.actions
        _validate_observations(obs)
        expected_shape = (spec.sequence_length + spec.successor_observation, *spec.observation_shape)
        if obs.shape != expected_shape or obs.dtype != _OBSERVATION_DTYPES[spec.observation_dtype]:
            raise ValueError("replay observations disagree with the sequence spec")
        if (not _cpu_tensor(actions) or actions.shape != (spec.sequence_length,)
                or actions.dtype != torch.long or (actions < 0).any() or (actions >= spec.actions).any()):
            raise ValueError("invalid replay action indices")
        if item.learning_mask is not None or item.burn_in_mask is not None:
            _validate_masks(item.learning_mask, item.burn_in_mask, actions.shape)
            if not item.learning_mask.any():
                raise ValueError("each replay sequence needs valid learning positions")
        have_metadata = any(value is not None for value in (item.rewards, item.terminated, item.truncated))
        if have_metadata != spec.transition_metadata:
            raise ValueError("replay transition metadata disagrees with the sequence spec")
        _validate_transitions(item.rewards, item.terminated, item.truncated, actions.shape,
                              successor=spec.successor_observation)
        return Sequence(**_row_payload(item))

    def append(self, item: Sequence) -> None:
        self._items.append(self._checked_copy(item))

    def __getitem__(self, index: int) -> Sequence:
        return Sequence(**_row_payload(self._items[index]))

    def __len__(self) -> int:
        return len(self._items)

    def validate_history(self, counters: "Counters") -> None:
        if counters.real_agent_decisions != counters.collected_sequences * self.spec.sequence_length:
            raise ValueError("decision counters disagree with fixed-length sequences")
        if len(self) != min(counters.collected_sequences, self.spec.capacity):
            raise ValueError("replay size disagrees with FIFO history")

    def state_dict(self) -> dict:
        return {"version": _REPLAY_VERSION, "spec": asdict(self.spec),
                "items": [_row_payload(row) for row in self._items]}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("invalid sequence replay state")
        legacy = state.keys() == {"items"}
        if legacy:
            if not self._allow_legacy:
                raise ValueError("unversioned replay is supported only for legacy diagnostics")
        else:
            if (state.keys() != {"version", "spec", "items"}
                    or type(state["version"]) is not int or state["version"] != _REPLAY_VERSION):
                raise ValueError("unsupported sequence replay state version")
            settings = state["spec"]
            if not isinstance(settings, dict) or settings.keys() != asdict(self.spec).keys():
                raise ValueError("invalid saved sequence replay spec")
            try:
                saved_spec = SequenceSpec(**settings)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid saved sequence replay spec") from exc
            if saved_spec != self.spec:
                raise ValueError("incompatible sequence replay spec")
        items = state["items"]
        if not isinstance(items, list) or len(items) > self.spec.capacity:
            raise ValueError("invalid replay rows or replay exceeds capacity")
        replacement: deque[Sequence] = deque(maxlen=self.spec.capacity)
        for row in items:
            if (not isinstance(row, dict) or
                    (legacy and row.keys() != {"observations", "actions"})):
                raise ValueError("invalid saved sequence replay row")
            try:
                replacement.append(self._checked_copy(Sequence(**row)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid saved sequence replay row: {exc}") from exc
        self._items = replacement


class UniformSampler:
    """Draw distinct FIFO positions with a private CPU random stream."""
    rng_coverage = "sampler.generator"

    def __init__(self, seed: int):
        self._generator = torch.Generator(device="cpu").manual_seed(seed)

    def sample(self, replay: Replay[Sequence], size: int) -> SequenceBatch:
        occupancy = len(replay)
        if type(size) is not int or not 1 <= size <= occupancy:
            raise ValueError("sample size must be positive and no greater than replay occupancy")
        generator = self._generator.clone_state()
        positions = torch.randperm(occupancy, generator=generator, device="cpu")[:size].tolist()
        rows = [replay[index] for index in positions]
        if any((row.learning_mask is None) != (row.burn_in_mask is None) for row in rows):
            raise ValueError("replay rows must supply both position masks or omit both")
        actions = _stack_column("actions", [row.actions for row in rows])
        learning = _stack_column("learning_mask", [torch.ones_like(row.actions, dtype=torch.bool)
                                 if row.learning_mask is None else row.learning_mask for row in rows])
        burn_in = _stack_column("burn_in_mask", [torch.zeros_like(row.actions, dtype=torch.bool)
                                if row.burn_in_mask is None else row.burn_in_mask for row in rows])

        def optional(name: str) -> Tensor | None:
            values = [getattr(row, name) for row in rows]
            return None if all(value is None for value in values) else _stack_column(name, values)

        observations = _stack_column("observations", [row.observations for row in rows])
        batch = SequenceBatch(observations, actions, learning, burn_in, rewards=optional("rewards"),
                              terminated=optional("terminated"), truncated=optional("truncated"))
        batch.validate()
        self._generator = generator
        return batch

    def state_dict(self) -> dict:
        return {"generator": self._generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.keys() != {"generator"}:
            raise ValueError("missing or invalid sampler generator state")
        generator_state = state["generator"]
        if not _cpu_tensor(generator_state) or generator_state.dtype != torch.uint8 or generator_state.ndim != 1:
            raise ValueError("expected sampler generator state as a CPU byte vector")
        replacement = torch.Generator(device="cpu")
        try:
            replacement.set_state(generator_state)
        except RuntimeError as exc:
            raise ValueError("invalid sampler generator state") from exc
        self._generator = replacement


def _stack_column(name: str, values: list[Tensor | None]) -> Tensor:
    first = values[0]
    if not _cpu_tensor(first) or any(
        not _cpu_tensor(value) or value.shape != first.shape or value.dtype != first.dtype
        for value in values
    ):
        raise ValueError(f"replay {name} must have matching CPU tensor shape and dtype across rows")
    return torch.stack(values)
