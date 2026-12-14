"""Versioned CPU Assault DQN state and configuration-based reconstruction."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import tempfile
from typing import Literal
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from stable_baselines3 import DQN, __version__ as sb3_version
from stable_baselines3.dqn.policies import CnnPolicy
import torch

from .artifacts import cleanup_on_exit, digest, preserve_primary_error
from .continuation_checkpoint import (
    RNG_COVERAGE, capture_rng_state, capture_schedule_state, decode_rng_state, process_rng_state,
    restore_schedule_state, set_process_rng_state,
)
from .protocol import make_env
from .replay_checkpoint import (
    REPLAY_CHECKPOINT_NAME, REPLAY_VERSION, SAMPLER_SPEC, restore_replay_checkpoint, save_replay_checkpoint,
    verify_replay_checkpoint,
)
from .vision import SB3AtariCNN_Final


CHECKPOINT_VERSION = 1
REPLAY_LEARNER_VERSION = 2
CONTINUATION_LEARNER_VERSION = 3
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
    continuation_counters: dict | None = None
    ale: object | None = None


def resume_capabilities(version, replay):
    return {
        "weights_restart": True,
        "learner_resume": version == CONTINUATION_LEARNER_VERSION and replay is not None,
        "exact_simulator_resume": False,
    }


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
                            protocol: dict, seeds: dict, scaler_state=None, fixed_prior_state=None,
                            save_replay_state: bool = False, save_continuation_state: bool = False,
                            training_counts: dict | None = None) -> dict:
    """Write a final learner artifact and return its manifest reference."""
    version = REPLAY_LEARNER_VERSION if save_replay_state else CHECKPOINT_VERSION
    if save_continuation_state:
        version = CONTINUATION_LEARNER_VERSION
    identity = {"checkpoint_version": version, "checkpoint_id": uuid4().hex, "run_id": run_id}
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
    if save_continuation_state:
        payload["sections"].update(
            rng={"status": "present", "state": capture_rng_state(model), "coverage": RNG_COVERAGE},
            schedules={"status": "present", "state": capture_schedule_state(model, training_counts or {})},
        )
    reference = {**identity, "path": target.name}
    replay_path = target.with_name(REPLAY_CHECKPOINT_NAME)
    try:
        if save_replay_state:
            artifact = save_replay_checkpoint(model.replay_buffer, replay_path,
                                              checkpoint_id=identity["checkpoint_id"], run_id=run_id)
            reference["replay"] = artifact
            payload["sections"].update(replay={"status": "present", "artifact": artifact}, sampler=SAMPLER_SPEC)
        fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
        with cleanup_on_exit("remove temporary learner checkpoint", lambda: Path(name).unlink(missing_ok=True)):
            with os.fdopen(fd, "wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            reference["sha256"] = digest(Path(name))
            os.link(name, target)
    except BaseException as error:
        if "replay" in reference:
            with preserve_primary_error("remove unpublished replay checkpoint", error):
                replay_path.unlink(missing_ok=True)
        raise
    reference["resume_capabilities"] = resume_capabilities(version, reference.get("replay"))
    return reference


def _validate_version(record, label):
    version = record.get("checkpoint_version")
    if version is None:
        raise ValueError(f"{label} is missing checkpoint_version")
    if type(version) is not int or version not in (CHECKPOINT_VERSION, REPLAY_LEARNER_VERSION, CONTINUATION_LEARNER_VERSION):
        raise ValueError(f"unsupported {label} checkpoint_version {version!r}; expected 1, 2 or 3")
    return version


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


def _section_availability(payload, reference, version):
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
    has_continuation = version == CONTINUATION_LEARNER_VERSION
    has_replay = version == REPLAY_LEARNER_VERSION or (has_continuation and "replay" in reference)
    for name in _DEFERRED:
        if (has_replay and name in ("replay", "sampler")) or (has_continuation and name in ("rng", "schedules")):
            continue
        if recorded.get(name) != {"status": "not_captured"}:
            raise ValueError(f"version {version} requires {name} to be declared not_captured")
        availability[name] = "not_captured"

    artifact = None
    if has_replay:
        replay = _mapping(recorded.get("replay"), "checkpoint section replay")
        artifact = _mapping(replay.get("artifact"), "replay artifact reference")
        if replay.get("status") != "present" or recorded.get("sampler") != SAMPLER_SPEC:
            raise ValueError("saved replay requires the pinned uniform sampler contract")
        if (artifact.keys() != {"path", "replay_version", "sha256"}
                or artifact.get("path") != REPLAY_CHECKPOINT_NAME or type(artifact.get("replay_version")) is not int
                or artifact["replay_version"] != REPLAY_VERSION or not isinstance(artifact.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])):
            raise ValueError("invalid replay artifact path, version, or digest")
        manifest_artifact = reference.get("replay")
        if (not isinstance(manifest_artifact, dict) or type(manifest_artifact.get("replay_version")) is not int
                or manifest_artifact != artifact):
            raise ValueError("replay artifact does not match the manifest reference")
    elif "replay" in reference:
        raise ValueError("version 1 does not support a replay artifact reference")
    if "resume_capabilities" in reference:
        capabilities = _mapping(reference["resume_capabilities"], "checkpoint resume capabilities")
        if any(type(value) is not bool for value in capabilities.values()) or capabilities != resume_capabilities(version, artifact):
            raise ValueError("declared resume capabilities disagree with the checkpoint sections")
    return availability, optional, artifact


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


def _read_checkpoint(run_dir):
    manifest = _mapping(json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")), "run manifest")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("unsupported run manifest schema_version; expected 1")
    training = _mapping(manifest.get("training"), "manifest training section")
    reference = _mapping(training.get("learner_checkpoint"), "manifest training.learner_checkpoint")
    version = _validate_version(reference, "manifest learner checkpoint")
    payload = _read_payload(run_dir, reference)
    if _validate_version(payload, "learner checkpoint") != version:
        raise ValueError("learner checkpoint version does not match the manifest reference")
    checkpoint_id, run_id = payload.get("checkpoint_id"), payload.get("run_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id or checkpoint_id != reference.get("checkpoint_id"):
        raise ValueError("learner checkpoint ID does not match the manifest reference")
    if not isinstance(run_id, str) or not run_id or run_id != reference.get("run_id") or run_id != manifest.get("run_id"):
        raise ValueError("learner checkpoint originating run ID does not match the manifest")
    return training, reference, version, payload, manifest


def verify_learner_checkpoint(run_dir, *, require_replay=False):
    """Check committed bytes and linked metadata without allocating another replay buffer."""
    training, ref, version, payload, manifest = _read_checkpoint(run_dir)
    _, _, replay = _section_availability(payload, ref, version)
    counts = _mapping(payload.get("learner_counters"), "checkpoint learner counters")
    for name in (*_NETWORKS, "optimizer"):
        _mapping(payload.get(f"{name}_state"), f"checkpoint {name}_state")
    if (payload.get("config") != manifest.get("config") or payload.get("protocol") != training.get("protocol")
            or any(counts.get(name) != training.get(field) for name, field in _MANIFEST_COUNTS.items())):
        raise ValueError("checkpoint configuration, protocol or counters do not match its snapshot")
    if require_replay and not resume_capabilities(version, replay)["learner_resume"]:
        raise ValueError("recovery checkpoint needs version 3 learner state and saved replay")
    if replay is not None:
        verify_replay_checkpoint(run_dir, replay, checkpoint_id=ref["checkpoint_id"], run_id=ref["run_id"],
                                 capacity=payload["config"]["budget"]["buffer_size"])


def load_learner_checkpoint(run_dir: str | Path, *,
                            replay_mode: Literal["auto", "preserve", "empty"] = "auto",
                            restore_rng: bool = False, weights_restart: bool = False) -> RestoredLearner:
    """Validate a run's learner checkpoint and restore it into a new CPU DQN."""
    from .training import build_model

    if replay_mode not in ("auto", "preserve", "empty"):
        raise ValueError("replay_mode must be 'auto', 'preserve', or 'empty'")
    if type(restore_rng) is not bool or type(weights_restart) is not bool:
        raise ValueError("restore_rng and weights_restart must be booleans")
    if weights_restart and (restore_rng or replay_mode != "auto"):
        raise ValueError("weights_restart cannot restore replay or RNG")
    run_dir = Path(run_dir)
    training, reference, version, payload, manifest = _read_checkpoint(run_dir)
    checkpoint_id, run_id = reference["checkpoint_id"], reference["run_id"]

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
    sections, optional, replay = _section_availability(payload, reference, version)
    if replay_mode == "preserve" and replay is None:
        raise ValueError("this learner checkpoint has no saved replay to preserve")

    prior_rng = continuation_counters = None
    if version == CONTINUATION_LEARNER_VERSION and not weights_restart:
        rng = _mapping(payload["sections"].get("rng"), "checkpoint RNG section")
        schedules = _mapping(payload["sections"].get("schedules"), "checkpoint schedules section")
        if rng.get("status") != "present" or rng.get("coverage") != RNG_COVERAGE:
            raise ValueError("version 3 requires the pinned CPU RNG coverage")
        if schedules.get("status") != "present":
            raise ValueError("version 3 requires saved schedule state")
        saved_rng, action_rng = decode_rng_state(rng.get("state"))
        schedule_state = _mapping(schedules.get("state"), "checkpoint schedule state")
        prior_rng = process_rng_state()
    elif restore_rng:
        raise ValueError("this learner checkpoint has no saved RNG state to restore")

    env = None
    try:
        env, effective, ale = make_env(config["protocol"], training=True, **env_seeds)
        if effective != protocol:
            raise ValueError("reconstructed environment protocol or ordered actions differ from the learner checkpoint")
        if weights_restart:
            model = build_model(env, config)
        else:
            with torch.random.fork_rng(devices=[]):
                model = build_model(env, config)
        if _model_spec(model) != spec:
            raise ValueError("learner checkpoint model specification does not match the reconstructed model")
        if weights_restart:
            _restore_network(model.q_net, states["online_network"], "online_network")
            model.q_net_target.load_state_dict(model.q_net.state_dict())
            return RestoredLearner(model, checkpoint_id, run_id, config, {}, None, None, ale=ale)
        if counters["real_agent_decisions"] != counters["vector_steps"] * model.n_envs:
            raise ValueError("learner checkpoint decision and vector step counts disagree")
        for name, attr in _NETWORKS.items():
            _restore_network(getattr(model, attr), states[name], name)
        _restore_optimizer(model.policy.optimizer, states["optimizer"], counters["optimizer_updates"])
        if replay_mode == "empty":
            model.replay_buffer.reset()
            sections.update(replay="empty_recovery", sampler="empty_recovery")
        elif replay is not None:
            restore_replay_checkpoint(model.replay_buffer, run_dir, replay, checkpoint_id=checkpoint_id, run_id=run_id)
            sections.update(replay="restored", sampler="restored")
        for name, attr in _COUNTERS.items():
            setattr(model, attr, counters[name])
        if "actions" in effective:
            model.atari_action_meanings = effective["actions"]
        if prior_rng is not None:
            continuation_counters = restore_schedule_state(model, schedule_state, training)
            generator = model.action_space.np_random.bit_generator
            if type(generator).__name__ != "PCG64":
                raise ValueError("reconstructed action space does not use PCG64")
            generator.state = action_rng
            sections.update(rng="restored" if restore_rng else "available", schedules="restored",
                            action_space_rng="restored", cuda_rng=RNG_COVERAGE["cuda"],
                            environment_rng=RNG_COVERAGE["environment"])
            set_process_rng_state(saved_rng if restore_rng else prior_rng)
    except BaseException as error:
        if env is not None:
            with preserve_primary_error("close reconstruction environment", error):
                env.close()
        if prior_rng is not None:
            with preserve_primary_error("restore caller RNG state", error):
                set_process_rng_state(prior_rng)
        raise
    return RestoredLearner(model, checkpoint_id, run_id, config, sections, optional["scaler"], optional["fixed_prior"],
                           continuation_counters, ale)
