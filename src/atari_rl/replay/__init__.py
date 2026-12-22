"""Native sequence replay contracts, legacy FIFO reference, and R12 frame-addressed replay."""

from typing import TYPE_CHECKING

from .legacy import (
    Batch,
    Replay,
    Sampler,
    Sequence,
    SequenceBatch,
    SequenceSpec,
    SequenceStore,
    Stateful,
    UniformSampler,
    _OBSERVATION_DTYPES,
    _REPLAY_VERSION,
    _cpu_tensor,
    _row_payload,
    _stack_column,
    _validate_masks,
    _validate_observations,
    _validate_transitions,
)
from .refs import FrameRef, OverwriteRaceError, SequenceStartRef, StaleReferenceError
from .frame_store import CAPACITY_UNIT, EvictionNotice, FrameStore, FrameStoreSpec, SlotView

if TYPE_CHECKING:
    from .frame_replay import FrameReplaySpec, FrameReplayStore, FrameUniformSampler
    from .materializer import FrameReplayBatch, SequenceMaterializer, StackPadMode, StagingPool
    from .sequence_index import (
        BoundaryPolicy,
        InvalidReason,
        SequenceIndex,
        SequenceIndexListener,
        SequenceWindowPlan,
        StackBoundary,
    )

_LAZY_EXPORTS = {
    "FrameReplaySpec": ".frame_replay",
    "FrameReplayStore": ".frame_replay",
    "FrameUniformSampler": ".frame_replay",
    "FrameReplayBatch": ".materializer",
    "SequenceMaterializer": ".materializer",
    "StackPadMode": ".materializer",
    "StagingPool": ".materializer",
    "BoundaryPolicy": ".sequence_index",
    "InvalidReason": ".sequence_index",
    "SequenceIndex": ".sequence_index",
    "SequenceIndexListener": ".sequence_index",
    "SequenceWindowPlan": ".sequence_index",
    "StackBoundary": ".sequence_index",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        module = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Batch",
    "BoundaryPolicy",
    "CAPACITY_UNIT",
    "EvictionNotice",
    "FrameRef",
    "FrameReplayBatch",
    "FrameReplaySpec",
    "FrameReplayStore",
    "FrameStore",
    "FrameStoreSpec",
    "FrameUniformSampler",
    "InvalidReason",
    "OverwriteRaceError",
    "Replay",
    "Sampler",
    "Sequence",
    "SequenceBatch",
    "SequenceIndex",
    "SequenceIndexListener",
    "SequenceMaterializer",
    "SequenceSpec",
    "SequenceStartRef",
    "SequenceStore",
    "SequenceWindowPlan",
    "SlotView",
    "StackBoundary",
    "StackPadMode",
    "StagingPool",
    "StaleReferenceError",
    "Stateful",
    "UniformSampler",
]
