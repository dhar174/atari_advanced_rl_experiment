"""Checkpoint storage for the pinned, uniform SB3 replay buffer."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer

from .artifacts import cleanup_on_exit, digest
from .preprocessing import ATARI_CHW


REPLAY_CHECKPOINT_NAME = "replay-state.npz"
REPLAY_VERSION = 1
SAMPLER_SPEC = {"status": "present", "algorithm": "uniform_with_replacement", "rng": "numpy_global"}
_LAYOUT = "sb3_uniform_one_step"
_ARRAYS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def check_replay_layout(replay):
    if (type(replay) is not ReplayBuffer or replay.device.type != "cpu" or replay.n_envs != 1
            or replay.optimize_memory_usage or not replay.handle_timeout_termination):
        raise ValueError("replay checkpoints require single-environment CPU SB3 ReplayBuffer "
                         "with separate next observations and timeout handling")


def _occupied(capacity, pos, full):
    if type(pos) is not int or not 0 <= pos < capacity or type(full) is not bool:
        raise ValueError("invalid replay ring position or full status")
    return capacity if full else pos


def save_replay_checkpoint(replay, target: Path, *, checkpoint_id: str, run_id: str) -> dict:
    check_replay_layout(replay)
    rows = _occupied(replay.buffer_size, replay.pos, replay.full)
    metadata = {
        "replay_version": REPLAY_VERSION, "layout": _LAYOUT, "checkpoint_id": checkpoint_id,
        "run_id": run_id, "capacity_transitions": replay.buffer_size, "occupied_slots": rows,
        "pos": replay.pos, "full": replay.full,
    }
    arrays = {name: getattr(replay, name)[:rows] for name in _ARRAYS}
    encoded = np.frombuffer(json.dumps(metadata).encode("utf-8"), dtype=np.uint8)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    with cleanup_on_exit("remove temporary replay checkpoint", lambda: Path(name).unlink(missing_ok=True)):
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, allow_pickle=False, metadata=encoded, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        checksum = digest(Path(name))
        os.link(name, target)
    return {"replay_version": REPLAY_VERSION, "path": target.name, "sha256": checksum}


def _restore_arrays(archive, replay, checkpoint_id, run_id):
    rows, pos, full = _read_metadata(archive, checkpoint_id, run_id, capacity=replay.buffer_size)

    for name in _ARRAYS:
        destination = getattr(replay, name)[:rows]
        values = archive[name]
        if values.shape != destination.shape or values.dtype != destination.dtype:
            raise ValueError(f"replay checkpoint {name} has incompatible shape or dtype")
        destination[...] = values
        del values
    replay.pos, replay.full = pos, full


def _read_metadata(archive, checkpoint_id, run_id, *, capacity=None):
    if sorted(archive.files) != sorted(("metadata", *_ARRAYS)):
        raise ValueError("invalid replay checkpoint archive members")
    encoded = archive["metadata"]
    if encoded.dtype != np.uint8 or encoded.ndim != 1 or encoded.size > 4096:
        raise ValueError("invalid replay checkpoint metadata encoding")
    metadata = json.loads(encoded.tobytes())
    if not isinstance(metadata, dict):
        raise ValueError("invalid replay checkpoint metadata")
    if capacity is None:
        capacity = metadata.get("capacity_transitions")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid replay checkpoint capacity")
    expected = {
        "replay_version": REPLAY_VERSION, "layout": _LAYOUT, "checkpoint_id": checkpoint_id,
        "run_id": run_id, "capacity_transitions": capacity,
    }
    for key, value in expected.items():
        actual = metadata.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"replay checkpoint {key} does not match the reconstructed learner")
    pos, full = metadata.get("pos"), metadata.get("full")
    rows = _occupied(capacity, pos, full)
    if type(metadata.get("occupied_slots")) is not int or metadata["occupied_slots"] != rows:
        raise ValueError("replay occupancy disagrees with ring metadata")

    return rows, pos, full


def restore_replay_checkpoint(replay, run_dir: Path, reference: dict, *, checkpoint_id: str, run_id: str):
    check_replay_layout(replay)
    _read_replay(run_dir, reference, lambda archive: _restore_arrays(archive, replay, checkpoint_id, run_id))


def verify_replay_checkpoint(run_dir, reference, *, checkpoint_id, run_id, capacity):
    """Validate the pinned single-environment Atari replay without loading its arrays."""
    def verify(archive):
        rows, _, _ = _read_metadata(archive, checkpoint_id, run_id, capacity=capacity)
        for name in _ARRAYS:
            if name in ("observations", "next_observations"):
                shape, dtype = (rows, 1, *ATARI_CHW), np.dtype(np.uint8)
            elif name == "actions":
                shape, dtype = (rows, 1, 1), np.dtype(np.int64)
            else:
                shape, dtype = (rows, 1), np.dtype(np.float32)
            _verify_array_member(archive.zip, name, shape, dtype)

    _read_replay(run_dir, reference, verify)


def _verify_array_member(archive, name, expected_shape, expected_dtype):
    try:
        with archive.open(f"{name}.npy") as member:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(member)
            else:
                raise ValueError(f"replay checkpoint {name} has unsupported NumPy format {version}")
            if shape != expected_shape or dtype != expected_dtype:
                raise ValueError(f"replay checkpoint {name} has incompatible shape or dtype")
            # NumPy opens NPZ members lazily. Drain the payload to force the ZIP
            # CRC check while keeping memory independent of replay capacity.
            remaining = prod(shape) * dtype.itemsize
            while chunk := member.read(1024 * 1024):
                remaining -= len(chunk)
                if remaining < 0:
                    break
            if remaining != 0:
                raise ValueError(f"replay checkpoint {name} has incompatible payload size")
    except KeyError as error:
        raise ValueError(f"replay checkpoint is missing required array {name}") from error


def _read_replay(run_dir, reference, read):
    path = run_dir / REPLAY_CHECKPOINT_NAME
    if path.resolve().parent != run_dir.resolve():
        raise ValueError("replay checkpoint path must stay inside the run directory")
    try:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != reference["sha256"]:
                raise ValueError("replay checkpoint digest mismatch")
            stream.seek(0)
            if stream.read(4) != b"PK\x03\x04":
                raise ValueError("replay checkpoint must be a NumPy .npz archive")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                read(archive)
    except (OSError, BadZipFile, EOFError, ValueError) as error:
        raise ValueError(f"cannot restore replay checkpoint {path.name}: {error}") from error
