"""Adapt native run events to the public SB3 Logger interface."""
from stable_baselines3.common.logger import Logger

from ..learners.events import RunEvent


class SB3LogSink:
    """Borrow a dedicated logger. Its caller owns the output and close()."""

    def __init__(self, logger: Logger):
        self._logger = logger

    def __call__(self, event: RunEvent) -> None:
        logger = self._logger
        try:
            logger.record("run/event", event.kind)
            if event.outcome is not None:
                logger.record("run/outcome", event.outcome)
            for name, value in event.counters.items():
                logger.record(f"counters/{name}", value)
            logger.record("replay/sequences", event.replay_sequences)
            for name, value in event.scalars.items():
                logger.record(f"{event.kind}/{name}", value)
            logger.dump(step=event.counters["real_agent_decisions"])
        finally:
            # SB3 2.7.1 clears these buffers after a successful enabled dump.
            # A failed or disabled dump must not leak values to the next event.
            logger.name_to_value.clear()
            logger.name_to_count.clear()
            logger.name_to_excluded.clear()
