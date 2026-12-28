"""Generation-safe frame and sequence-start references for ring replay."""

from __future__ import annotations

from dataclasses import dataclass


class StaleReferenceError(RuntimeError):
    """Raised when a ring reference no longer matches its slot's live generation."""


class OverwriteRaceError(RuntimeError):
    """Raised when ring overwrite invalidates a batch during materialization."""


def _require_nonneg_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True, slots=True)
class FrameRef:
    """Identity of one frame slot occupant across ring wraparound."""

    slot: int
    generation: int
    frame_id: int
    episode_id: int
    segment_id: int
    write_id: bytes

    def __post_init__(self) -> None:
        if type(self.write_id) is not bytes or len(self.write_id) != 16:
            raise ValueError("expected a 16-byte frame write identity")
        for name in ("slot", "generation", "frame_id", "episode_id", "segment_id"):
            _require_nonneg_int(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class SequenceStartRef:
    """Stable identity for one indexed recurrent window anchored at its first learning slot."""

    start_ref: FrameRef
    first_obs_ref: FrameRef
    sequence_id: int
    context: int
    transition_count: int
    observation_count: int
    window_id: bytes

    def __post_init__(self) -> None:
        if type(self.window_id) is not bytes or len(self.window_id) != 16:
            raise ValueError("expected a 16-byte window identity")
        if not isinstance(self.start_ref, FrameRef) or not isinstance(self.first_obs_ref, FrameRef):
            raise ValueError("start_ref and first_obs_ref must be FrameRef instances")
        for name in ("sequence_id", "context", "transition_count", "observation_count"):
            _require_nonneg_int(name, getattr(self, name))
        if self.transition_count < 1 or self.observation_count < 1:
            raise ValueError("transition_count and observation_count must be positive")
        if self.start_ref.episode_id != self.first_obs_ref.episode_id:
            raise ValueError("sequence window cannot span distinct episodes")
        if self.start_ref.segment_id != self.first_obs_ref.segment_id:
            raise ValueError("sequence window cannot span distinct segments")
