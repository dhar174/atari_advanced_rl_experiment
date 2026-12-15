"""Adapt native run events to the public SB3 Logger interface."""
from stable_baselines3.common.logger import Logger

from ..learners.events import RunEvent


class SB3LogSink:
    """Borrow a dedicated logger. Its caller owns the output and close()."""

    def __init__(self, logger: Logger):
        self._logger = logger

    def __call__(self, event: RunEvent) -> None:
        self._logger.record("run/event", event.kind)
        if event.outcome is not None:
            self._logger.record("run/outcome", event.outcome)
        for name, value in event.counters.items():
            self._logger.record(f"counters/{name}", value)
        self._logger.record("replay/sequences", event.replay_sequences)
        for name, value in event.scalars.items():
            self._logger.record(f"{event.kind}/{name}", value)
        self._logger.dump(step=event.counters["real_agent_decisions"])
