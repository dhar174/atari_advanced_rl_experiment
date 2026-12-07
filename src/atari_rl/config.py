"""Resolve the committed reference experiment and its random streams."""
import hashlib
from collections.abc import Set
from pathlib import Path
import re
from sys import float_info
import tomllib

import ale_py
import gymnasium as gym

from .coordinates import resolve_model_coordinates
from .dropout import DROPOUT_MODEL_KEYS, resolve_model_dropout
from .init_profiles import model_init_profile
from .model_widths import MODEL_WIDTH_KEYS, sb3_width_settings, validate_model_widths
from .se_capacity import DEFAULT_SE_MODE, SE_MODEL_KEYS, resolve_model_se_capacity

SEED_LABELS = (
    "train_python", "train_numpy", "train_torch", "train_env", "train_action", "train_observation",
    "eval_python", "eval_numpy", "eval_torch", "eval_env", "eval_action", "eval_observation",
    "eval_policy_action",
)

_ROOT_KEYS = {"schema_version", "environment", "protocol", "budget", "model", "dqn", "image_preprocessing"}
_MODEL_KEYS = SE_MODEL_KEYS | MODEL_WIDTH_KEYS | DROPOUT_MODEL_KEYS | {
    "init_profile", "coord_mode", "coord_num_freq", "coord_normalize", "use_rnn", "rnn_type",
}
_FIXED_PROTOCOL_INTS = {"frameskip": 1, "repeat": 4, "screen_size": 84, "frame_stack": 4}
_PROTOCOL_KEYS = _FIXED_PROTOCOL_INTS.keys() | {
    "env_id", "rom_sha256", "sticky_probability", "noop_max", "max_ale_frames", "full_action_space",
}
_BUDGET_KEYS = {"decisions", "learning_starts", "buffer_size"}
_DQN_REQUIRED_INTS = ("train_freq", "batch_size")
_DQN_OPTIONAL_INTS = ("n_steps", "target_update_interval")
_DQN_PROBABILITY_KEYS = ("tau", "gamma", "exploration_fraction", "exploration_initial_eps", "exploration_final_eps")
_DQN_NONNEGATIVE_KEYS = ("learning_rate", "max_grad_norm")
_DQN_KEYS = set(_DQN_REQUIRED_INTS + _DQN_OPTIONAL_INTS + _DQN_PROBABILITY_KEYS + _DQN_NONNEGATIVE_KEYS) | {
    "gradient_steps", "optimize_memory_usage", "replay_buffer_kwargs", "stats_window_size", "tensorboard_log",
}


def seeds_for(root: int) -> dict[str, int]:
    if not 0 <= root < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return {
        label: int.from_bytes(hashlib.sha256(f"{root}:{label}".encode()).digest()[:4], "big")
        for label in SEED_LABELS
    }


def _count(value, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        bound = "positive" if minimum else "nonnegative"
        raise ValueError(f"{name} must be a {bound} integer")
    return value


def _boolean(value, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _probability(value, name: str) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")


def validate_protocol(protocol: dict) -> None:
    for name, fixed in _FIXED_PROTOCOL_INTS.items():
        value = protocol.get(name)
        if type(value) is not int or value != fixed:
            raise ValueError(f"{name} must be the integer {fixed} for the Assault reference")
    if _boolean(protocol.get("full_action_space"), "full_action_space"):
        raise ValueError("full_action_space must be false for the minimal Assault action set")
    _count(protocol.get("noop_max"), "noop_max", minimum=0)
    _count(protocol.get("max_ale_frames"), "max_ale_frames")
    _probability(protocol.get("sticky_probability"), "sticky_probability")
    env_id = protocol.get("env_id")
    if not isinstance(env_id, str) or not env_id or any(char.isspace() for char in env_id):
        raise ValueError("env_id must be a nonempty environment ID without whitespace")
    gym.register_envs(ale_py)
    try:
        gym.spec(env_id)
    except gym.error.Error as error:
        raise ValueError(f"env_id {env_id!r} must name a registered Gymnasium environment") from error
    digest = protocol.get("rom_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("rom_sha256 must be a 64-character lowercase hexadecimal digest")


def resolve_dqn_image_preprocessing(settings: dict | None) -> dict[str, str]:
    """Resolve the fixed DQN contract, including older v1 configs and receipts."""
    expected = {
        "owner": "sb3",
        "source_encoding": "raw_uint8",
        "encoder_input_encoding": "unit_float32",
    }
    if settings is not None:
        if not isinstance(settings, dict) or settings.get("owner") != expected["owner"]:
            raise ValueError("DQN image preprocessing owner must be sb3")
        _table(settings, "image_preprocessing", expected.keys())
        if any(expected[key] != value for key, value in settings.items()):
            raise ValueError("DQN image preprocessing must use raw_uint8 to unit_float32")
    return expected


def normalize_rnn_type(value: str) -> str:
    name = value.upper() if isinstance(value, str) else None
    if name not in ("LSTM", "GRU"):
        raise ValueError("rnn_type must be 'LSTM' or 'GRU'")
    return name


def _table(value, name: str, keys: Set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a table")
    if keys is not None and (unknown := value.keys() - keys):
        key = min(unknown)
        path = f"{name}.{key}" if name else key
        if key in _MODEL_KEYS:
            raise ValueError(f"{path} belongs in [model]")
        raise ValueError(f"unknown config key: {path}")
    return value


def _named_tables(value, name: str, keys: Set[str]) -> dict:
    return {entry: _table(table, f"{name}.{entry}", keys) for entry, table in _table(value, name).items()}


def _validate_dqn(dqn: dict) -> None:
    for name in _DQN_REQUIRED_INTS:
        _count(dqn.get(name), f"dqn.{name}")
    for name in _DQN_OPTIONAL_INTS:
        if name in dqn:
            _count(dqn[name], f"dqn.{name}")
    for name in _DQN_PROBABILITY_KEYS:
        if name in dqn:
            _probability(dqn[name], f"dqn.{name}")
    for name in _DQN_NONNEGATIVE_KEYS:
        if name in dqn:
            value = dqn[name]
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"dqn.{name} must be a finite nonnegative number")
    gradient_steps = dqn.get("gradient_steps", 1)
    if type(gradient_steps) is not int or (gradient_steps < 1 and gradient_steps != -1):
        raise ValueError("dqn.gradient_steps must be a positive integer or -1 for rollout-sized updates")
    if "stats_window_size" in dqn:
        _count(dqn["stats_window_size"], "dqn.stats_window_size", minimum=0)
    if "tensorboard_log" in dqn and not isinstance(dqn["tensorboard_log"], str):
        raise ValueError("dqn.tensorboard_log must be a path string")

    shared = _boolean(dqn.get("optimize_memory_usage", False), "dqn.optimize_memory_usage")
    replay = _table(dqn.get("replay_buffer_kwargs", {}), "dqn.replay_buffer_kwargs", {"handle_timeout_termination"})
    timeout = _boolean(replay.get("handle_timeout_termination", True), "dqn.replay_buffer_kwargs.handle_timeout_termination")
    if not timeout:
        raise ValueError("dqn.replay_buffer_kwargs.handle_timeout_termination must be true to preserve timeout bootstrapping")
    if shared:
        raise ValueError("dqn.optimize_memory_usage is incompatible with required timeout bootstrapping in pinned SB3")


def _validate_budget(values: dict, dqn: dict) -> None:
    frequency = dqn["train_freq"]
    decisions = _count(values.get("decisions"), "budget.decisions")
    if decisions % frequency:
        raise ValueError("budget.decisions must be a positive integer multiple of dqn.train_freq")
    learning_starts = _count(values.get("learning_starts"), "budget.learning_starts", minimum=0)
    if learning_starts >= decisions:
        raise ValueError("budget.learning_starts must be less than budget.decisions")
    capacity = _count(values.get("buffer_size"), "budget.buffer_size")
    if capacity < dqn["batch_size"]:
        raise ValueError("budget.buffer_size must be at least dqn.batch_size")
    if dqn.get("n_steps", 1) > capacity:
        raise ValueError("dqn.n_steps must not exceed budget.buffer_size")


def load_config(path: str | Path, protocol: str, budget: str) -> dict:
    data = _table(tomllib.loads(Path(path).read_text()), "", _ROOT_KEYS)
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("schema_version must be the integer 1")
    protocols = _named_tables(data.get("protocol"), "protocol", _PROTOCOL_KEYS)
    budgets = _named_tables(data.get("budget"), "budget", _BUDGET_KEYS)
    if protocol not in protocols:
        raise ValueError(f"unknown protocol: {protocol}")
    if budget not in budgets:
        raise ValueError(f"unknown budget: {budget}")

    spec = {**_table(data.get("environment"), "environment", _PROTOCOL_KEYS), **protocols[protocol]}
    validate_protocol(spec)
    model = dict(_table(data.get("model"), "model", _MODEL_KEYS))
    if _boolean(model.get("use_rnn", False), "model.use_rnn"):
        raise ValueError("model.use_rnn must be false for the feedforward reference; recurrent integration is tracked separately")
    if "rnn_type" in model:
        model["rnn_type"] = normalize_rnn_type(model["rnn_type"])
    if "rnn_hidden_size" in model:
        _count(model["rnn_hidden_size"], "model.rnn_hidden_size")
    if "p_dropout" in model:
        _probability(model["p_dropout"], "model.p_dropout")
    validate_model_widths(**sb3_width_settings(model))
    coordinate_encoding = resolve_model_coordinates(model)
    se_capacity = resolve_model_se_capacity(model)
    model["init_profile"] = model_init_profile(model)
    model.setdefault("se_mode", DEFAULT_SE_MODE)
    model.update(
        coord_mode=coordinate_encoding["mode"], coord_num_freq=coordinate_encoding["num_freq"],
        coord_normalize=coordinate_encoding["normalize"],
    )

    dqn = _table(data.get("dqn"), "dqn", _DQN_KEYS)
    _validate_dqn(dqn)
    values = budgets[budget]
    _validate_budget(values, dqn)
    return {
        "schema_version": 1, "protocol_name": protocol, "budget_name": budget,
        "protocol": spec, "budget": values, "model": model, "dqn": dqn,
        "coordinate_encoding": coordinate_encoding,
        "se_capacity": se_capacity,
        "dropout": resolve_model_dropout(model),
        "image_preprocessing": resolve_dqn_image_preprocessing(data.get("image_preprocessing")),
    }
