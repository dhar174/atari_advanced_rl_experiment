"""Prepare reset-anchored learner histories from one retained replay view."""

from collections import Counter
from dataclasses import dataclass

import torch
from torch import Tensor

from ..recurrent_replay import RecurrentReplayRow
from ..recurrent_replay_store import RecurrentReplayBatch
from .targets import ChronologyBatch, _validate_batch


Identity = tuple[int, int, int]
Key = tuple[int, int, int, int]
_BOUNDARY_FLAGS = ("terminated", "truncated", "life_lost", "segment_end", "autoreset", "episode_reset")


def _learning_indices(raw: RecurrentReplayBatch) -> Tensor:
    first = raw.window.burn_in
    end = first + raw.window.learning
    slots = torch.arange(first, end, device=raw.observations.device)
    return torch.where(raw.learning_mask[:, first:end], slots, -1)


@dataclass(frozen=True)
class ReplayReadiness:
    """Eligibility for one retained FIFO snapshot; inspecting it consumes no RNG."""

    eligible_count: int
    required_count: int
    exclusions: dict[str, int]

    @property
    def ready(self) -> bool:
        return self.eligible_count >= self.required_count


@dataclass(frozen=True)
class _Observation:
    row: RecurrentReplayRow
    slot: int
    reset: bool


@dataclass(frozen=True)
class _Transition:
    flags: tuple[bool, ...]
    successor: bool


@dataclass(frozen=True)
class PreparedRecurrentBatch:
    """Owned replay sample and the corresponding reset-anchored observation timeline."""

    raw: RecurrentReplayBatch
    chronology: ChronologyBatch
    extension: int
    prefix_lengths: tuple[int, ...]
    bootstrap_candidates: Tensor

    @property
    def learning_mask(self) -> Tensor:
        return self.raw.learning_mask

    @property
    def burn_in_mask(self) -> Tensor:
        return self.raw.burn_in_mask

    def validate(self) -> None:
        self._validate(raw_validated=False)

    def _validate(self, *, raw_validated: bool) -> None:
        if not raw_validated:
            self.raw.validate()
        batch = self.chronology
        _validate_batch(batch)
        lanes, width = self.raw.observation_valid.shape
        if (type(self.extension) is not int or self.extension < 0
                or type(self.prefix_lengths) is not tuple or len(self.prefix_lengths) != lanes
                or any(type(length) is not int or length < 0 for length in self.prefix_lengths)):
            raise ValueError("invalid reconstructed prefix lengths or extension")
        extension = self.extension
        if (batch.observations.shape != (lanes, width + extension, *self.raw.observations.shape[2:])
                or batch.observations.dtype != self.raw.observations.dtype
                or batch.observations.device != self.raw.observations.device):
            raise ValueError("prepared observations disagree with the raw batch")
        first = [int(mask.nonzero(as_tuple=True)[0][0]) for mask in self.raw.observation_valid]
        if extension != max(0, max(length - slot for length, slot in zip(self.prefix_lengths, first, strict=True))):
            raise ValueError("prepared extension disagrees with the reconstructed prefixes")

        def shifted(value: Tensor, *, transitions: bool = False) -> Tensor:
            shape = (lanes, width + extension - int(transitions))
            result = value.new_zeros(shape)
            result[:, extension:] = value
            return result

        valid = shifted(self.raw.observation_valid)
        reset = shifted(self.raw.reset)
        burn = shifted(self.raw.burn_in)
        for lane, (slot, length) in enumerate(zip(first, self.prefix_lengths, strict=True)):
            begin, end = extension + slot - length, extension + slot
            if begin < 0:
                raise ValueError("reconstructed prefix extends before the timeline")
            if length:
                if self.raw.reset[lane, slot]:
                    raise ValueError("a reconstructed prefix cannot precede a raw reset")
                if (batch.observations.is_floating_point()
                        and not torch.isfinite(batch.observations[lane, begin:end]).all()):
                    raise ValueError("reconstructed prefix observations must be finite")
                valid[lane, begin:end] = True
                burn[lane, begin:end] = True
                reset[lane, begin] = True
            elif not self.raw.reset[lane, slot]:
                raise ValueError("a prepared lane must begin at a replayed reset")
            source = self.raw.observation_valid[lane]
            if not torch.equal(batch.observations[lane, extension:][source], self.raw.observations[lane][source]):
                raise ValueError("prepared observations disagree with the raw valid history")
        for name, expected in (("observation_valid", valid), ("reset", reset), ("burn_in", burn),
                               ("bootstrap_eligible", shifted(self.raw.lookahead_valid)),
                               ("terminated", shifted(self.raw.terminated, transitions=True)),
                               ("truncated", shifted(self.raw.truncated, transitions=True))):
            if not torch.equal(getattr(batch, name), expected):
                raise ValueError(f"prepared {name} disagrees with the replay history")
        raw_learning = _learning_indices(self.raw)
        learning = torch.where(raw_learning >= 0, raw_learning + extension, -1)
        candidates = torch.where(learning >= 0, learning + self.raw.window.horizon, -1)
        if not torch.equal(batch.learning_indices, learning) or not torch.equal(self.bootstrap_candidates, candidates):
            raise ValueError("prepared learning or candidate indices disagree with the raw batch")


class RetainedHistory:
    """Index one immutable-in-practice FIFO snapshot and classify every row."""

    def __init__(self, rows: tuple[RecurrentReplayRow, ...]):
        self.rows = rows
        self.observations: dict[Key, _Observation] = {}
        self.transitions: dict[Key, _Transition] = {}
        self._minimum: dict[Identity, int] = {}
        anchors: dict[Identity, int] = {}
        ends: dict[Identity, tuple[int, bool]] = {}

        for row in rows:
            identity = row.actor_id, row.episode_id, row.segment_id
            slots = row.observation_valid.nonzero(as_tuple=True)[0].tolist()
            first = slots[0]
            for slot in slots:
                decision = row.start_step_id + slot - first
                key = (*identity, decision)
                observed = _Observation(row, slot, bool(row.reset[slot]))
                previous = self.observations.get(key)
                if previous is not None and (previous.reset != observed.reset or not torch.equal(
                        previous.row.observations[previous.slot], row.observations[slot])):
                    raise ValueError(f"conflicting observation or reset for {key}")
                self.observations.setdefault(key, observed)
                self._minimum[identity] = min(self._minimum.get(identity, decision), decision)
                if observed.reset:
                    if identity in anchors and anchors[identity] != decision:
                        raise ValueError(f"conflicting reset anchors for {key}")
                    anchors[identity] = decision

            for slot in row.transition_valid.nonzero(as_tuple=True)[0].tolist():
                decision = row.start_step_id + slot - first
                key = (*identity, decision)
                transition = _Transition(tuple(bool(getattr(row, name)[slot]) for name in _BOUNDARY_FLAGS),
                                         bool(row.observation_valid[slot + 1]))
                previous = self.transitions.get(key)
                if previous is not None and previous != transition:
                    raise ValueError(f"conflicting transition boundary or successor for {key}")
                self.transitions.setdefault(key, transition)
                if transition.flags[3]:
                    end = decision, transition.successor
                    if identity in ends and ends[identity] != end:
                        raise ValueError(f"conflicting segment ends for {key}")
                    ends[identity] = end

        for key in self.observations:
            identity, decision = key[:3], key[3]
            if identity in anchors and decision < anchors[identity]:
                raise ValueError(f"observation precedes reset anchor for {key}")
            if identity in ends:
                end, successor = ends[identity]
                if decision > end + int(successor):
                    raise ValueError(f"observation continues beyond segment end for {key}")
        for key in self.transitions:
            identity, decision = key[:3], key[3]
            if identity in ends and decision > ends[identity][0]:
                raise ValueError(f"transition continues beyond segment end for {key}")

        # Cache continuity once per observation; rows keep only anchor descriptors.
        resolved: dict[Key, tuple[int | None, str | None]] = {}
        self.anchors: dict[int, int] = {}
        excluded: Counter[str] = Counter()
        for position, row in enumerate(rows):
            identity = row.actor_id, row.episode_id, row.segment_id
            key = (*identity, row.start_step_id)
            path: list[Key] = []
            while True:
                if key in resolved:
                    result = resolved[key]
                    break
                observation = self.observations[key]
                if observation.reset:
                    result = key[3], None
                    resolved[key] = result
                    break
                path.append(key)
                predecessor = (*identity, key[3] - 1)
                if predecessor not in self.observations:
                    reason = "decision_gap" if self._minimum[identity] < key[3] else "missing_reset_anchor"
                    result = None, reason
                    break
                edge = self.transitions.get(predecessor)
                if edge is None or not edge.successor:
                    result = None, "decision_gap"
                    break
                key = predecessor
            for visited in path:
                resolved[visited] = result
            anchor, reason = result
            if anchor is None:
                assert reason is not None
                excluded[reason] += 1
            else:
                self.anchors[position] = anchor
        self.exclusions = dict(excluded)

    def readiness(self, size: int) -> ReplayReadiness:
        if type(size) is not int or size < 1:
            raise ValueError("sample size must be a positive integer")
        return ReplayReadiness(len(self.anchors), size, dict(self.exclusions))

    def prepare(self, raw: RecurrentReplayBatch) -> PreparedRecurrentBatch:
        prefixes = []
        first_slots = []
        for lane, position in enumerate(raw.fifo_positions):
            row = self.rows[position]
            if row.sequence_id != raw.sequences[lane].sequence_id or position not in self.anchors:
                raise ValueError("sampled row disagrees with the eligible retained view")
            first = int(raw.observation_valid[lane].nonzero(as_tuple=True)[0][0])
            first_slots.append(first)
            prefixes.append(row.start_step_id - self.anchors[position])
        extension = max(0, max(length - slot for length, slot in zip(prefixes, first_slots, strict=True)))
        base = ChronologyBatch.from_replay(raw)
        lanes, width = raw.observation_valid.shape

        def shifted(value: Tensor) -> Tensor:
            result = value.new_zeros((lanes, value.shape[1] + extension, *value.shape[2:]))
            result[:, extension:] = value
            return result

        observations = shifted(raw.observations)
        valid, reset, burn = (shifted(value) for value in (raw.observation_valid, raw.reset, raw.burn_in))
        eligible = shifted(raw.lookahead_valid)
        terminated, truncated = shifted(raw.terminated), shifted(raw.truncated)
        for lane, (position, length, slot) in enumerate(zip(raw.fifo_positions, prefixes, first_slots, strict=True)):
            row = self.rows[position]
            identity = row.actor_id, row.episode_id, row.segment_id
            begin = extension + slot - length
            for offset, decision in enumerate(range(self.anchors[position], row.start_step_id)):
                key = (*identity, decision)
                observed, edge = self.observations[key], self.transitions[key]
                observations[lane, begin + offset] = observed.row.observations[observed.slot]
                valid[lane, begin + offset] = burn[lane, begin + offset] = True
                reset[lane, begin + offset] = observed.reset
                terminated[lane, begin + offset] = edge.flags[0]
                truncated[lane, begin + offset] = edge.flags[1]
        learning = torch.where(base.learning_indices >= 0, base.learning_indices + extension, -1)
        chronology = ChronologyBatch(
            observations=observations, observation_valid=valid, reset=reset, burn_in=burn,
            learning_indices=learning, bootstrap_eligible=eligible, terminated=terminated, truncated=truncated,
        )
        prepared = PreparedRecurrentBatch(
            raw=raw, chronology=chronology, extension=extension, prefix_lengths=tuple(prefixes),
            bootstrap_candidates=torch.where(learning >= 0, learning + raw.window.horizon, -1),
        )
        prepared._validate(raw_validated=True)
        return prepared
