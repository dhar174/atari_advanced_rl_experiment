"""Boundary facts shared by native collection and environment adapters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActorBoundary:
    terminated: bool
    truncated: bool
    life_lost: bool
    segment_end: bool
    autoreset: bool
    episode_reset: bool

    def __post_init__(self) -> None:
        if any(type(value) is not bool for value in (
            self.terminated, self.truncated, self.life_lost, self.segment_end, self.autoreset, self.episode_reset,
        )):
            raise ValueError("actor boundary flags must be booleans")
        if ((self.terminated or self.truncated or self.autoreset) and not self.segment_end
                or self.episode_reset and not self.autoreset):
            raise ValueError("inconsistent actor boundary flags")

    @property
    def actor_reset(self) -> bool:
        return self.segment_end
