"""RNG and schedule state for the pinned CPU DQN checkpoint adapter."""

import math
import random

import numpy as np
import torch


RNG_COVERAGE = {"cuda": "not_applicable", "environment": "not_captured"}


def process_rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def set_process_rng_state(state):
    python, numpy, torch_cpu = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(torch_cpu)


def capture_rng_state(model):
    python, (kind, keys, pos, has_gauss, cached_gaussian), torch_cpu = process_rng_state()
    action = model.action_space.np_random.bit_generator.state
    if kind != "MT19937" or action["bit_generator"] != "PCG64":
        raise ValueError("continuation checkpoints require NumPy MT19937 and a PCG64 action space")
    return {
        "python": python,
        "numpy_global": (kind, keys.tolist(), pos, has_gauss, cached_gaussian),
        "torch_cpu": torch_cpu,
        "action_space": action,
    }


def _uint(value, bits):
    return type(value) is int and 0 <= value < 2**bits


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def decode_rng_state(state):
    """Validate with private generators before returning states for installation."""
    if not isinstance(state, dict) or state.keys() != {"python", "numpy_global", "torch_cpu", "action_space"}:
        raise ValueError("continuation checkpoint requires Python, NumPy, Torch CPU, and action-space RNG state")
    python = state["python"]
    try:
        py_version, py_keys, gauss = python
        if (type(python) is not tuple or type(py_version) is not int or py_version != random.Random.VERSION
                or type(py_keys) is not tuple or len(py_keys) != 625 or not 0 <= py_keys[-1] <= 624
                or any(not _uint(value, 32) for value in py_keys) or (gauss is not None and not _finite(gauss))):
            raise ValueError("invalid Python RNG values")
        random.Random(0).setstate(python)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid Python RNG state") from error

    try:
        kind, keys, pos, has_gauss, cached = state["numpy_global"]
        if (kind != "MT19937" or type(keys) is not list or len(keys) != 624
                or any(not _uint(value, 32) for value in keys) or not _uint(pos, 10) or pos > 624
                or type(has_gauss) is not int or has_gauss not in (0, 1) or not _finite(cached)):
            raise ValueError("invalid NumPy MT19937 values")
        numpy = (kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached)
        np.random.RandomState(0).set_state(numpy)
    except (TypeError, ValueError, OverflowError, RuntimeError) as error:
        raise ValueError("invalid NumPy global RNG state") from error

    torch_cpu = state["torch_cpu"]
    if (not isinstance(torch_cpu, torch.Tensor) or torch_cpu.device.type != "cpu"
            or torch_cpu.dtype != torch.uint8 or torch_cpu.ndim != 1):
        raise ValueError("invalid Torch CPU RNG state")
    try:
        torch.Generator(device="cpu").set_state(torch_cpu)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("invalid Torch CPU RNG state") from error

    action = state["action_space"]
    inner = action.get("state") if isinstance(action, dict) else None
    if (not isinstance(inner, dict) or inner.keys() != {"state", "inc"}
            or action.keys() != {"bit_generator", "state", "has_uint32", "uinteger"}
            or action["bit_generator"] != "PCG64" or any(not _uint(value, 128) for value in inner.values())
            or not _uint(action["has_uint32"], 1) or not _uint(action["uinteger"], 32)):
        raise ValueError("invalid action-space PCG64 RNG state")
    try:
        generator = np.random.PCG64(0)
        generator.state = action
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid action-space PCG64 RNG state") from error
    return (python, numpy, torch_cpu), action


def _target_updates(model, vector_steps):
    interval = max(model.target_update_interval // model.n_envs, 1)
    return vector_steps // interval


def capture_schedule_state(model, training_counts):
    return {
        "total_timesteps": model._total_timesteps,
        "progress_remaining": model._current_progress_remaining,
        "exploration_rate": model.exploration_rate,
        "target_updates": _target_updates(model, model._n_calls),
        "emulator_frames": training_counts.get("emulator_frames"),
        "sampled_transitions": training_counts.get("sampled_transitions"),
    }


def restore_schedule_state(model, state, training):
    total = state.get("total_timesteps")
    progress = state.get("progress_remaining")
    rate = state.get("exploration_rate")
    if (type(total) is not int or not model.num_timesteps <= total or total <= 0
            or not _finite(progress) or progress != 1.0 - model.num_timesteps / total
            or not _finite(rate) or not 0 <= rate <= 1
            or (model.num_timesteps and rate != model.exploration_schedule(progress))):
        raise ValueError("checkpoint schedule horizon, progress, or exploration rate is inconsistent")
    updates = state.get("target_updates")
    if type(updates) is not int or updates != _target_updates(model, model._n_calls):
        raise ValueError("checkpoint target update count is inconsistent with vector steps")
    for name, field in (("emulator_frames", "ale_frames"), ("sampled_transitions", "replay_samples_drawn")):
        value = state.get(name)
        if (name not in state or (value is not None and (type(value) is not int or value < 0))
                or value != training.get(field)):
            raise ValueError(f"checkpoint {name} does not match the run manifest")
    model._total_timesteps = total
    model._current_progress_remaining = progress
    model.exploration_rate = rate
    return {name: state[name] for name in ("target_updates", "emulator_frames", "sampled_transitions")}
