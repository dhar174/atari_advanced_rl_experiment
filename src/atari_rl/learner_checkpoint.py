"""Versioned CPU Assault DQN state and configuration-based reconstruction."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from stable_baselines3 import DQN, __version__ as sb3_version
from stable_baselines3.dqn.policies import CnnPolicy
import torch

from .artifacts import cleanup_on_exit, digest, preserve_primary_error
from .protocol import make_env
from .vision import SB3AtariCNN_Final


CHECKPOINT_VERSION = 1
LEARNER_CHECKPOINT_NAME = "learner-state.pt"
MODEL_VERSION = 1
_MODEL_ADAPTER = "assault_sb3_dqn"
_NETWORKS = {"online_network": "q_net", "target_network": "q_net_target"}
_COUNTERS = {
    "real_agent_decisions": "num_timesteps",
    "vector_steps": "_n_calls",
    "optimizer_updates": "_n_updates",
    "episodes": "_episode_num",
}
_MANIFEST_COUNTS = {
    "real_agent_decisions": "decisions",
    "vector_steps": "vector_steps",
    "optimizer_updates": "optimizer_updates",
}
_OPTIONAL = ("scaler", "fixed_prior")
_DEFERRED = ("replay", "sampler", "rng", "schedules")
_CONSTRUCTION_SEEDS = ("env_seed", "action_seed", "observation_seed")


@dataclass
class RestoredLearner:
    """Reconstructed DQN and the state available at its checkpoint boundary."""

    model: DQN
    checkpoint_id: str
    run_id: str
    config: dict
    sections: dict[str, str]
    scaler_state: dict | None
    fixed_prior_state: dict | None


def _json_copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"missing or invalid {name}; expected a mapping")
    return value


def _model_identity():
    return {
        "adapter": _MODEL_ADAPTER, "version": MODEL_VERSION, "device": "cpu",
        "algorithm": "DQN", "policy": "CnnPolicy", "extractor": "SB3AtariCNN_Final", "optimizer": "Adam",
        "torch_version": str(torch.__version__), "sb3_version": sb3_version,
    }


def _model_spec(model):
    if (type(model) is not DQN or model.device.type != "cpu" or type(model.policy) is not CnnPolicy
            or type(model.policy.optimizer) is not torch.optim.Adam
            or any(type(getattr(model, attr).features_extractor) is not SB3AtariCNN_Final for attr in _NETWORKS.values())):
        raise ValueError("learner checkpoint requires the reference CPU SB3 DQN, Atari extractor, and Adam optimizer")
    return {
        **_model_identity(),
        "environment_count": int(model.n_envs),
        "observation_shape": list(model.observation_space.shape),
        "observation_dtype": str(model.observation_space.dtype),
        "action_count": int(model.action_space.n),
        "action_start": int(model.action_space.start),
    }


def _optional_state(name, state):
    if state is None:
        return {"status": "not_applicable"}
    state = _mapping(state, f"{name} state")
    allowed = (int, float, bool) if name == "scaler" else (torch.Tensor,)
    if any(type(key) is not str or type(value) not in allowed for key, value in state.items()):
        raise ValueError(f"{name} state must contain string keys and compatible state values")
    return {"status": "present", "state": dict(state)}


def save_learner_checkpoint(model: DQN, target: Path, *, run_id: str, config: dict,
                            protocol: dict, seeds: dict, scaler_state=None, fixed_prior_state=None) -> dict:
    """Write a final learner artifact and return its manifest reference."""
    identity = {"checkpoint_version": CHECKPOINT_VERSION, "checkpoint_id": uuid4().hex, "run_id": run_id}
    spec = _model_spec(model)
    if model.policy_kwargs["features_extractor_kwargs"] != config["model"]:
        raise ValueError("model extractor settings do not match the learner checkpoint configuration")
    payload = {
        **identity,
        "model_spec": spec,
        "config": _json_copy(config),
        "protocol": _json_copy(protocol),
        "environment_seeds": {key: seeds[f"train_{key.removesuffix('_seed')}"] for key in _CONSTRUCTION_SEEDS},
        "online_network_state": model.q_net.state_dict(),
        "target_network_state": model.q_net_target.state_dict(),
        "optimizer_state": model.policy.optimizer.state_dict(),
        "learner_counters": {name: int(getattr(model, attr)) for name, attr in _COUNTERS.items()},
        "sections": {
            "scaler": _optional_state("scaler", scaler_state),
            "fixed_prior": _optional_state("fixed_prior", fixed_prior_state),
            **{name: {"status": "not_captured"} for name in _DEFERRED},
        },
    }
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    with cleanup_on_exit("remove temporary learner checkpoint", lambda: Path(name).unlink(missing_ok=True)):
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, target)
    return {**identity, "path": target.name, "sha256": digest(target)}


def _validate_version(record, label):
    version = record.get("checkpoint_version")
    if version is None:
        raise ValueError(f"{label} is missing checkpoint_version")
    if type(version) is not int or version != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported {label} checkpoint_version {version!r}; expected {CHECKPOINT_VERSION}")


def _read_payload(run_dir, reference):
    name = reference.get("path")
    if not isinstance(name, str):
        raise ValueError("learner checkpoint reference is missing its relative path")
    ref = Path(name)
    path = run_dir / ref
    if ref.is_absolute() or len(ref.parts) != 1 or ref.suffix != ".pt" or path.resolve().parent != run_dir.resolve():
        raise ValueError("learner checkpoint path must name a .pt file inside the run directory")
    try:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != reference.get("sha256"):
                raise ValueError("learner checkpoint digest mismatch")
            stream.seek(0)
            # The pinned torch.load also recognizes legacy formats and TorchScript.
            # Admit only the state-dictionary archive written by this adapter.
            if stream.read(4) != b"PK\x03\x04":
                raise ValueError("learner checkpoint must be a Torch state-dictionary ZIP")
            with ZipFile(stream) as archive:
                files = archive.namelist()
                if not any(name.endswith("/data.pkl") for name in files) or any(
                    name.endswith("/constants.pkl") for name in files
                ):
                    raise ValueError("learner checkpoint must be a Torch state-dictionary ZIP")
            stream.seek(0)
            return _mapping(torch.load(stream, map_location="cpu", weights_only=True), "learner checkpoint")
    except (OSError, BadZipFile, pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError(f"cannot read learner checkpoint {ref.name}: {error}") from error


def _section_availability(payload):
    recorded = _mapping(payload.get("sections"), "checkpoint sections")
    availability = {name: "restored" for name in (*_NETWORKS, "optimizer", "learner_counters")}
    optional = {}
    for name in _OPTIONAL:
        section = _mapping(recorded.get(name), f"checkpoint section {name}")
        if section.get("status") == "present":
            state = _mapping(section.get("state"), f"{name} state")
            optional[name] = _optional_state(name, state)["state"]
            availability[name] = "available"
        elif section == {"status": "not_applicable"}:
            optional[name] = None
            availability[name] = "not_applicable"
        else:
            raise ValueError(f"invalid availability for learner checkpoint section {name}")
    for name in _DEFERRED:
        if recorded.get(name) != {"status": "not_captured"}:
            raise ValueError(f"version {CHECKPOINT_VERSION} requires {name} to be declared not_captured")
        availability[name] = "not_captured"
    return availability, optional


def _restore_network(module, state, name):
    expected = module.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"{name} state keys do not match the reconstructed model")
    for key, value in state.items():
        reference = expected[key]
        if not isinstance(value, torch.Tensor) or (value.shape, value.dtype, value.layout) != (
            reference.shape, reference.dtype, reference.layout
        ):
            raise ValueError(f"{name} state tensor {key} has incompatible shape, dtype, or layout")
    module.load_state_dict(state, strict=True)


def _restore_optimizer(optimizer, state, updates):
    groups = state.get("param_groups")
    expected = optimizer.state_dict()["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(expected) or any(
        not isinstance(group, dict) or group.keys() != fresh.keys() or group["params"] != fresh["params"]
        for group, fresh in zip(groups, expected)
    ):
        raise ValueError("optimizer state parameter groups do not match the reconstructed Adam optimizer")
    parameters = {}
    for group, fresh in zip(groups, optimizer.param_groups, strict=True):
        if type(group["amsgrad"]) is not bool:
            raise ValueError("optimizer state requires a boolean Adam amsgrad setting")
        moments = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if group["amsgrad"] else ("exp_avg", "exp_avg_sq")
        for index, parameter in zip(group["params"], fresh["params"], strict=True):
            parameters[index] = (parameter, moments)
    slots = _mapping(state.get("state"), "Adam moment state")
    if (updates and not slots) or slots.keys() - parameters.keys():
        raise ValueError("optimizer state is missing initialized Adam moments or references unknown parameters")
    for index, values in slots.items():
        values = _mapping(values, f"Adam state for parameter {index}")
        step = values.get("step")
        if not isinstance(step, torch.Tensor) or step.ndim != 0 or not step.is_floating_point():
            raise ValueError(f"optimizer state has a missing or invalid Adam step for parameter {index}")
        parameter, moment_names = parameters[index]
        if values.keys() != {"step", *moment_names}:
            raise ValueError(f"optimizer state has incompatible Adam moment keys for parameter {index}")
        for name in moment_names:
            value = values[name]
            if not isinstance(value, torch.Tensor) or (value.shape, value.dtype, value.layout) != (
                parameter.shape, parameter.dtype, parameter.layout
            ):
                raise ValueError(f"optimizer state has a missing or incompatible {name} for parameter {index}")
    optimizer.load_state_dict(state)


def load_learner_checkpoint(run_dir: str | Path) -> RestoredLearner:
    """Validate a run's learner checkpoint and restore it into a new CPU DQN."""
    from .training import build_model

    run_dir = Path(run_dir)
    manifest = _mapping(json.loads((run_dir / "manifest.json").read_text()), "run manifest")
    training = _mapping(manifest.get("training"), "manifest training section")
    reference = _mapping(training.get("learner_checkpoint"), "manifest training.learner_checkpoint")
    _validate_version(reference, "manifest learner checkpoint")
    payload = _read_payload(run_dir, reference)
    _validate_version(payload, "learner checkpoint")
    checkpoint_id, run_id = payload.get("checkpoint_id"), payload.get("run_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id or checkpoint_id != reference.get("checkpoint_id"):
        raise ValueError("learner checkpoint ID does not match the manifest reference")
    if not isinstance(run_id, str) or not run_id or run_id != reference.get("run_id") or run_id != manifest.get("run_id"):
        raise ValueError("learner checkpoint originating run ID does not match the manifest")

    spec = _mapping(payload.get("model_spec"), "checkpoint model_spec")
    if any(type(spec.get(key)) is not type(value) or spec[key] != value for key, value in _model_identity().items()):
        raise ValueError("incompatible learner checkpoint model specification; use the recorded CPU PyTorch/SB3 adapter")
    config = _mapping(payload.get("config"), "checkpoint config")
    if json.dumps(config, sort_keys=True) != json.dumps(manifest.get("config"), sort_keys=True):
        raise ValueError("learner checkpoint model configuration does not match the run manifest")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported learner checkpoint model configuration schema_version; expected 1")
    for name in ("protocol", "model", "dqn", "budget"):
        _mapping(config.get(name), f"checkpoint config {name}")
    protocol = _mapping(payload.get("protocol"), "checkpoint effective protocol")
    if protocol != training.get("protocol"):
        raise ValueError("learner checkpoint effective protocol does not match the manifest")
    env_seeds = _mapping(payload.get("environment_seeds"), "checkpoint environment_seeds")
    if env_seeds.keys() != set(_CONSTRUCTION_SEEDS) or any(
        type(seed) is not int or not 0 <= seed < 2**32 for seed in env_seeds.values()
    ):
        raise ValueError("learner checkpoint environment seeds must be unsigned 32-bit integers")

    states = {name: _mapping(payload.get(f"{name}_state"), f"checkpoint {name}_state")
              for name in (*_NETWORKS, "optimizer")}
    counters = _mapping(payload.get("learner_counters"), "checkpoint learner_counters")
    if counters.keys() != _COUNTERS.keys() or any(type(value) is not int or value < 0 for value in counters.values()):
        raise ValueError("learner checkpoint counters must include all nonnegative integer learner counts")
    if any(type(training.get(key)) is not int or counters[name] != training[key]
           for name, key in _MANIFEST_COUNTS.items()):
        raise ValueError("learner checkpoint counters do not match the run manifest")
    sections, optional = _section_availability(payload)

    env, effective, _ = make_env(config["protocol"], training=True, **env_seeds)
    try:
        if effective != protocol:
            raise ValueError("reconstructed environment protocol or ordered actions differ from the learner checkpoint")
        with torch.random.fork_rng(devices=[]):
            model = build_model(env, config)
        if _model_spec(model) != spec:
            raise ValueError("learner checkpoint model specification does not match the reconstructed model")
        if counters["real_agent_decisions"] != counters["vector_steps"] * model.n_envs:
            raise ValueError("learner checkpoint decision and vector step counts disagree")
        for name, attr in _NETWORKS.items():
            _restore_network(getattr(model, attr), states[name], name)
        _restore_optimizer(model.policy.optimizer, states["optimizer"], counters["optimizer_updates"])
        for name, attr in _COUNTERS.items():
            setattr(model, attr, counters[name])
        if "actions" in effective:
            model.atari_action_meanings = effective["actions"]
    except BaseException as error:
        with preserve_primary_error("close reconstruction environment", error):
            env.close()
        raise
    return RestoredLearner(model, checkpoint_id, run_id, config, sections, optional["scaler"], optional["fixed_prior"])
