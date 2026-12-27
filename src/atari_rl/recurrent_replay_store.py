"""Bounded CPU FIFO and uniform sampling for versioned recurrent rows."""

from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from torch import Tensor

from .models.state import State, merge_lanes, snapshot_state, state_parts
from .recurrent_replay import (
    BehaviorProvenance, RecurrentReplayRow, ReplayWindow, _OBSERVATION_MASKS, _TRANSITION_FLAGS,
)
from .replay import _OBSERVATION_DTYPES, _cpu_tensor, _stack_column


if TYPE_CHECKING:
    from .learners.recurrent_learner import Counters
    from .learners.replay_history import PreparedRecurrentBatch, ReplayReadiness


_STATE_DTYPES = {"float32": torch.float32, "float64": torch.float64,
                 "float16": torch.float16, "bfloat16": torch.bfloat16}
_ROW_COLUMNS = ("observations", "actions", "rewards", *_OBSERVATION_MASKS, *_TRANSITION_FLAGS)
_STORE_VERSION = 2


@dataclass(frozen=True, kw_only=True)
class RecurrentReplaySpec:
    capacity: int
    window: ReplayWindow
    observation_shape: tuple[int, ...]
    observation_dtype: str
    actions: int
    cell: Literal["GRU", "LSTM"]
    layers: int
    hidden: int
    state_dtype: str = "float32"

    def __post_init__(self) -> None:
        for name in ("capacity", "actions", "layers", "hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.window, ReplayWindow):
            raise ValueError("expected a replay window specification")
        if (type(self.observation_shape) is not tuple or not self.observation_shape
                or any(type(size) is not int or size < 1 for size in self.observation_shape)):
            raise ValueError("expected a nonempty observation shape of positive integers")
        if type(self.observation_dtype) is not str or self.observation_dtype not in _OBSERVATION_DTYPES:
            raise ValueError("unsupported replay observation dtype")
        if (type(self.cell) is not str or self.cell not in ("GRU", "LSTM") or type(self.state_dtype) is not str
                or self.state_dtype not in _STATE_DTYPES):
            raise ValueError("unsupported recurrent state cell or dtype")

    def check_row(self, row: RecurrentReplayRow) -> None:
        if row.window != self.window:
            raise ValueError("row window disagrees with the recurrent replay spec")
        row.validate()
        if (tuple(row.observations.shape[1:]) != self.observation_shape
                or row.observations.dtype != _OBSERVATION_DTYPES[self.observation_dtype]):
            raise ValueError("row observation contract disagrees with the recurrent replay spec")
        if (row.actions[row.transition_valid] >= self.actions).any():
            raise ValueError("a real action is outside the recurrent replay spec")
        state_parts(row.pre_state, name="replay pre-state", shape=(self.layers, 1, self.hidden),
                    lstm=self.cell == "LSTM", dtypes=(_STATE_DTYPES[self.state_dtype],))


def _owned_row(row: RecurrentReplayRow) -> RecurrentReplayRow:
    columns = {name: getattr(row, name).detach().clone() for name in _ROW_COLUMNS}
    return replace(row, pre_state=snapshot_state(row.pre_state), **columns)


class RecurrentReplayStore:
    """Own a fixed number of rows. Reads, persistence and samples own their data."""

    def __init__(self, spec: RecurrentReplaySpec):
        self._spec = spec
        self._rows: deque[RecurrentReplayRow] = deque(maxlen=spec.capacity)

    @property
    def spec(self) -> RecurrentReplaySpec:
        return self._spec

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> RecurrentReplayRow:
        return _owned_row(self._rows[index])

    def _retained_view(self) -> tuple[RecurrentReplayRow, ...]:
        """Capture one publication for internal, read-only history inspection."""
        return tuple(self._rows)

    def _validate_next(self, row: RecurrentReplayRow, rows: deque[RecurrentReplayRow]) -> None:
        if not isinstance(row, RecurrentReplayRow):
            raise ValueError("expected a versioned recurrent replay row")
        self.spec.check_row(row)
        if rows and row.sequence_id <= rows[-1].sequence_id:
            raise ValueError("recurrent FIFO sequence IDs must increase")

    def append(self, row: RecurrentReplayRow) -> None:
        self.append_many((row,))

    def append_many(self, rows: Iterable[RecurrentReplayRow]) -> None:
        """Validate an entire publication before the visible FIFO can change."""
        replacement = self._rows.copy()
        for row in rows:
            self._validate_next(row, replacement)
            replacement.append(_owned_row(row))
        self._rows = replacement

    def validate_history(self, counters: "Counters") -> None:
        published = counters.collected_sequences
        if len(self) != min(published, self.spec.capacity):
            raise ValueError("recurrent FIFO occupancy disagrees with collection counters")
        evicted = published - len(self)
        if any(row.sequence_id != expected for expected, row in enumerate(self._rows, start=evicted)):
            raise ValueError("recurrent FIFO sequence IDs disagree with collection counters")
        resident_learning = sum(int(row.learning_mask.sum()) for row in self._rows)
        evicted_decisions = counters.real_agent_decisions - resident_learning
        if not evicted <= evicted_decisions <= evicted * self.spec.window.learning:
            raise ValueError("recurrent FIFO learning positions disagree with decision counters")

    def state_dict(self) -> dict:
        return {"version": _STORE_VERSION, "spec": asdict(self.spec),
                "items": [row.state_dict() for row in self._rows]}

    def load_state_dict(self, state: dict) -> None:
        if (not isinstance(state, dict) or state.keys() != {"version", "spec", "items"}
                or type(state["version"]) is not int or state["version"] != _STORE_VERSION):
            raise ValueError("missing or unsupported recurrent replay store version")
        settings = state["spec"]
        if not isinstance(settings, dict) or settings.keys() != asdict(self.spec).keys():
            raise ValueError("invalid saved recurrent replay spec")
        try:
            saved_spec = RecurrentReplaySpec(**{**settings, "window": ReplayWindow(**settings["window"])})
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid saved recurrent replay spec") from error
        if saved_spec != self.spec:
            raise ValueError("incompatible recurrent replay spec")
        items = state["items"]
        if type(items) is not list or len(items) > self.spec.capacity:
            raise ValueError("invalid recurrent replay occupancy")
        replacement = deque(maxlen=self.spec.capacity)
        for payload in items:
            row = RecurrentReplayRow.from_state_dict(payload)
            self._validate_next(row, replacement)
            replacement.append(row)
        self._rows = replacement


@dataclass(frozen=True)
class SampledSequence:
    sequence_id: int
    actor_id: int
    episode_id: int
    segment_id: int
    start_step_id: int
    behavior: tuple[BehaviorProvenance, ...]


@dataclass(frozen=True, kw_only=True)
class RecurrentReplayBatch:
    """Own [B,T] transition columns, [B,T+1,...] observations and [L,B,H] carry."""

    VERSION: ClassVar[int] = RecurrentReplayRow.VERSION
    window: ReplayWindow
    sequences: tuple[SampledSequence, ...]
    fifo_positions: tuple[int, ...]
    pre_state: State
    observations: Tensor
    actions: Tensor
    rewards: Tensor
    observation_valid: Tensor
    reset: Tensor
    burn_in: Tensor
    lookahead_valid: Tensor
    transition_valid: Tensor
    learning_mask: Tensor
    terminated: Tensor
    truncated: Tensor
    life_lost: Tensor
    segment_end: Tensor
    autoreset: Tensor
    episode_reset: Tensor


    @property
    def burn_in_mask(self) -> Tensor:
        """Burn-in at transition positions uses the corresponding observations."""
        return self.burn_in[:, :-1]

    def validate(self) -> None:
        batch_size = len(self.sequences)
        if (not batch_size or len(self.fifo_positions) != batch_size
                or any(type(index) is not int or index < 0 for index in self.fifo_positions)
                or len(set(self.fifo_positions)) != batch_size):
            raise ValueError("expected distinct FIFO positions for a nonempty batch")
        columns = {name: getattr(self, name) for name in _ROW_COLUMNS}
        if any(not _cpu_tensor(value) or value.ndim < 2 or value.shape[0] != batch_size
               for value in columns.values()):
            raise ValueError("expected one set of CPU replay columns per sampled sequence")
        states = state_parts(self.pre_state, batch_size=batch_size, device=torch.device("cpu"))
        for index, meta in enumerate(self.sequences):
            if not isinstance(meta, SampledSequence):
                raise ValueError("invalid sampled sequence metadata")
            parts = tuple(state[:, index:index + 1, :] for state in states)
            RecurrentReplayRow(
                window=self.window, sequence_id=meta.sequence_id, actor_id=meta.actor_id,
                episode_id=meta.episode_id, segment_id=meta.segment_id, start_step_id=meta.start_step_id,
                behavior=meta.behavior, pre_state=(parts[0], parts[1]) if len(parts) == 2 else parts[0],
                **{name: value[index] for name, value in columns.items()},
            ).validate()


class RecurrentUniformSampler:
    """Draw distinct FIFO positions with a private CPU generator."""

    rng_coverage = "sampler.generator"

    def __init__(self, seed: int):
        self._generator = torch.Generator(device="cpu").manual_seed(seed)

    @staticmethod
    def _batch(replay: RecurrentReplayStore, positions: tuple[int, ...],
               rows: list[RecurrentReplayRow], *, validate: bool = True) -> RecurrentReplayBatch:
        sequences = tuple(SampledSequence(row.sequence_id, row.actor_id, row.episode_id, row.segment_id,
                                          row.start_step_id, row.behavior) for row in rows)
        batch = RecurrentReplayBatch(
            window=replay.spec.window, sequences=sequences, fifo_positions=positions,
            pre_state=merge_lanes([row.pre_state for row in rows]),
            **{name: _stack_column(name, [getattr(row, name) for row in rows]) for name in _ROW_COLUMNS},
        )
        if validate:
            batch.validate()
        return batch

    def sample(self, replay: RecurrentReplayStore, size: int) -> RecurrentReplayBatch:
        occupancy = len(replay)
        if type(size) is not int or not 1 <= size <= occupancy:
            raise ValueError("sample size must be positive and no greater than replay occupancy")
        generator = self._generator.clone_state()
        positions = tuple(torch.randperm(occupancy, generator=generator, device="cpu")[:size].tolist())
        rows = [replay[index] for index in positions]
        batch = self._batch(replay, positions, rows)
        self._generator = generator
        return batch

    def chronology_readiness(self, replay: RecurrentReplayStore, size: int) -> "ReplayReadiness":
        """Inspect eligible rows without drawing or advancing the generator."""
        from .learners.replay_history import RetainedHistory

        return RetainedHistory(replay._retained_view()).readiness(size)

    def sample_chronology(self, replay: RecurrentReplayStore, size: int) -> "PreparedRecurrentBatch":
        """Draw uniformly from one snapshot and own its reconstructed history."""
        from .learners.replay_history import RetainedHistory

        history = RetainedHistory(replay._retained_view())
        readiness = history.readiness(size)
        if not readiness.ready:
            raise RuntimeError(
                f"waiting for eligible replay: eligible={readiness.eligible_count}, "
                f"required={readiness.required_count}, exclusions={readiness.exclusions}"
            )
        eligible = tuple(history.anchors)
        generator = self._generator.clone_state()
        order = torch.randperm(len(eligible), generator=generator, device="cpu")[:size].tolist()
        positions = tuple(eligible[index] for index in order)
        raw = self._batch(replay, positions, [history.rows[index] for index in positions], validate=False)
        prepared = history.prepare(raw)
        self._generator = generator
        return prepared

    def state_dict(self) -> dict:
        return {"generator": self._generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.keys() != {"generator"}:
            raise ValueError("missing recurrent sampler generator state")
        data = state["generator"]
        if not _cpu_tensor(data) or data.dtype != torch.uint8 or data.ndim != 1:
            raise ValueError("expected recurrent sampler state as a CPU byte vector")
        replacement = torch.Generator(device="cpu")
        try:
            replacement.set_state(data)
        except RuntimeError as error:
            raise ValueError("invalid recurrent sampler generator state") from error
        self._generator = replacement
