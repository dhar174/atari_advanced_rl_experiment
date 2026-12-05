"""Canonical counters and rate windows shared by training, profiling, and evaluation."""

from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral

import torch


COUNTER_SCHEMA_VERSION = 1
COUNTER_NAMES = (
    "real_agent_decisions", "vector_steps", "emulator_frames", "optimizer_updates",
    "sampled_transitions", "sampled_valid_learning_positions", "burn_in_positions", "evaluation_decisions",
)
REUSE_NAMES = ("optimizer_updates", "sampled_transitions", "sampled_valid_learning_positions")


class FrameCounter:
    """Lifetime ALE deltas from an explicit baseline, including wrapper reset work."""

    def __init__(self, readers):
        self.readers = tuple(readers)
        self.start = self.previous = self._sample()

    def _sample(self):
        if not self.readers:
            return None
        try:
            frames = tuple(read() for read in self.readers)
        except (RuntimeError, AttributeError, OSError, TypeError):
            return None
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in frames):
            return None
        return tuple(int(value) for value in frames)

    def read(self):
        if self.previous is None:
            return None
        current = self._sample()
        if current is None or any(new < old for new, old in zip(current, self.previous, strict=True)):
            self.previous = None
            return None
        self.previous = current
        return sum(new - old for new, old in zip(current, self.start, strict=True))


def ale_counter(ale):
    return FrameCounter([getattr(ale, "getFrameNumber", None)])


@dataclass
class Updates:
    completed: int = 0


@contextmanager
def observe_optimizer(optimizer):
    updates = Updates()

    def count(*_args, **_kwargs):
        updates.completed += 1

    handle = optimizer.register_step_post_hook(count)
    try:
        yield updates
    finally:
        handle.remove()


def dense_snapshot(*, decisions, lanes, frames, updates, transitions, vector_steps=None):
    if lanes < 1 or decisions < 0 or decisions % lanes:
        raise ValueError("fixed-lane SB3 decisions must be a nonnegative multiple of lane count")
    if vector_steps is not None and decisions != lanes * vector_steps:
        raise ValueError("observed vector steps disagree with completed decisions and lane count")
    return dict(real_agent_decisions=decisions, vector_steps=decisions // lanes, emulator_frames=frames,
                optimizer_updates=updates, sampled_transitions=transitions,
                sampled_valid_learning_positions=transitions, burn_in_positions=0, evaluation_decisions=None)


def evaluation_snapshot(decisions, frames):
    return dict.fromkeys(COUNTER_NAMES) | dict(evaluation_decisions=decisions, emulator_frames=frames)


def sequence_positions(learning_mask, burn_in_mask):
    """Count masked native positions when an eventual sequence learner supplies them."""
    if learning_mask.dtype != torch.bool or burn_in_mask.dtype != torch.bool:
        raise ValueError("sequence position masks must be boolean")
    if learning_mask.shape != burn_in_mask.shape:
        raise ValueError("sequence position masks must have identical shapes")
    if bool((learning_mask & burn_in_mask).any()):
        raise ValueError("learning and burn-in positions must not overlap")
    return int(learning_mask.sum()), int(burn_in_mask.sum())


def counter_window(start, end, wall_ns, *, status="completed"):
    counts = {}
    for name in COUNTER_NAMES:
        begin, finish = start[name], end[name]
        counts[name] = None if begin is None or finish is None or finish < begin else finish - begin

    rates, reasons = {}, {}

    def rate(name, numerator, denominator, zero_reason, scale=1):
        if numerator is None:
            reasons[name] = "counter_unavailable_or_not_applicable"
        elif denominator is None:
            reasons[name] = "denominator_unavailable"
        elif denominator <= 0:
            reasons[name] = zero_reason
        rates[name] = None if name in reasons else numerator * scale / denominator

    for name in COUNTER_NAMES:
        rate(f"{name}_per_second", counts[name], wall_ns, "zero_elapsed_time", 1e9)
    for name in REUSE_NAMES:
        rate(f"{name}_per_real_decision", counts[name], counts["real_agent_decisions"], "zero_real_decisions")
    return dict(status=status, wall_ns=wall_ns, start_counts=start, end_counts=end, counts=counts,
                rates=rates, rate_unavailability=reasons)


def counter_contract(windows, protocol, *, lanes, batch_size=None, train_freq=None, gradient_steps=None,
                     sample_source=None, optimizer_source=None):
    cadence = None if gradient_steps is None else 'fixed' if gradient_steps >= 0 else 'match_collected_transitions'
    effective_steps = gradient_steps if cadence == 'fixed' else train_freq * lanes if cadence is not None else None
    return dict(counter_schema_version=COUNTER_SCHEMA_VERSION, windows=windows, environment_count=lanes,
                emulator_frames=dict(source="ale_lifetime_frame_number", includes_reset_work=True,
                                     protocol={key: protocol.get(key) for key in (
                                         "env_id", "frameskip", "repeat", "max_ale_frames", "noop_max", "fire_reset",
                                     )}),
                learner=dict(batch_size=batch_size, train_freq_vector_steps=train_freq,
                             gradient_steps_per_rollout=effective_steps, configured_gradient_steps=gradient_steps,
                             gradient_steps_mode=cadence, sample_source=sample_source,
                             optimizer_source=optimizer_source, sequence_unroll=None, burn_in_length=None,
                             valid_position_unit="one_per_dense_row_or_unmasked_position_not_per_head"))
