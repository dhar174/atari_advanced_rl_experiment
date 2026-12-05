"""Resolve the committed reference experiment and its random streams."""
import hashlib
from pathlib import Path
import tomllib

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


def seeds_for(root: int) -> dict[str, int]:
    if not 0 <= root < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return {
        label: int.from_bytes(hashlib.sha256(f"{root}:{label}".encode()).digest()[:4], "big")
        for label in SEED_LABELS
    }


def validate_protocol(protocol: dict) -> None:
    if protocol["frameskip"] != 1 or protocol["repeat"] != 4:
        raise ValueError("frameskip must be 1 and wrapper repeat must be 4")
    if (protocol["frame_stack"], protocol["screen_size"], protocol["full_action_space"]) != (4, 84, False):
        raise ValueError("the reference requires four 84x84 frames and the minimal action set")
    if not 0 <= protocol["sticky_probability"] <= 1:
        raise ValueError("invalid sticky-action probability")
    if type(protocol["noop_max"]) is not int or protocol["noop_max"] < 0:
        raise ValueError("noop_max must be a nonnegative integer")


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
        if any(expected.get(key) != value or key not in expected for key, value in settings.items()):
            raise ValueError("DQN image preprocessing must use raw_uint8 to unit_float32")
    return expected


MODEL_ONLY_KEYS = SE_MODEL_KEYS | MODEL_WIDTH_KEYS | DROPOUT_MODEL_KEYS | {"init_profile"}


def _validate_model_placement(value: object, path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in MODEL_ONLY_KEYS and path != ("model",):
                raise ValueError(f"{'.'.join((*path, key))} belongs in [model]")
            _validate_model_placement(child, (*path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _validate_model_placement(child, (*path, str(i)))


def load_config(path: str | Path, protocol: str, budget: str) -> dict:
    data = tomllib.loads(Path(path).read_text())
    _validate_model_placement(data)
    if data["schema_version"] != 1:
        raise ValueError("unrecognized config schema")
    if protocol not in data["protocol"]:
        raise ValueError(f"unknown protocol: {protocol}")
    if budget not in data["budget"]:
        raise ValueError(f"unknown budget: {budget}")
    spec = {**data["environment"], **data["protocol"][protocol]}
    validate_protocol(spec)
    model = dict(data["model"])
    if model["use_rnn"]:
        raise ValueError("the reference profile is feedforward; recurrent integration is tracked separately")
    validate_model_widths(**sb3_width_settings(model))
    coordinate_encoding = resolve_model_coordinates(model)
    se_capacity = resolve_model_se_capacity(model)
    model["init_profile"] = model_init_profile(model)
    model.setdefault("se_mode", DEFAULT_SE_MODE)
    model.update(
        coord_mode=coordinate_encoding["mode"],
        coord_num_freq=coordinate_encoding["num_freq"],
        coord_normalize=coordinate_encoding["normalize"],
    )
    values = data["budget"][budget]
    frequency = data["dqn"]["train_freq"]
    if type(frequency) is not int or frequency < 1:
        raise ValueError("train_freq must be a positive integer number of decisions")
    decisions = values["decisions"]
    if type(decisions) is not int or decisions < 1 or decisions % frequency:
        raise ValueError("decisions must be a positive integer multiple of train_freq")
    if not 0 <= values["learning_starts"] < decisions or values["buffer_size"] < data["dqn"]["batch_size"]:
        raise ValueError("invalid training budget")
    return {
        "schema_version": 1, "protocol_name": protocol, "budget_name": budget,
        "protocol": spec, "budget": values, "model": model, "dqn": data["dqn"],
        "coordinate_encoding": coordinate_encoding,
        "se_capacity": se_capacity,
        "dropout": resolve_model_dropout(model),
        "image_preprocessing": resolve_dqn_image_preprocessing(data.get("image_preprocessing")),
    }
