"""Evaluate a saved checkpoint in an independently seeded process and environment."""
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import check_for_correct_spaces, polyak_update
from stable_baselines3.common.vec_env import VecEnv
import torch

from .artifacts import (
    atomic_json, checkpoint_for, cleanup_on_exit, error_reason, module_identity, now,
    preserve_primary_error, runtime_identity,
)
from .attention_diagnostics import EvaluationAttention
from .config import resolve_dqn_image_preprocessing
from .coordinates import CoordinateEncoding, describe_coordinate_encoding, resolve_model_coordinates
from .counters import ale_counter, counter_contract, counter_window, evaluation_snapshot
from .init_profiles import LEGACY_INIT_PROVENANCE, model_init_profile
from .model_widths import sb3_width_settings, validate_model_widths
from .protocol import make_env
from .se_capacity import SE_STAGE_CHANNELS, SECapacity, resolve_model_se_capacity
from .training import reference_model_dropout, reference_model_widths, seed_process, validate_dqn_image_space
from .vision import SB3AtariCNN_Final, sinusoidal_frequency_bands


def collect_episodes(env, policy, *, episodes: int, seed: int, deterministic: bool, observe=None) -> list[dict]:
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    vector = isinstance(env, VecEnv)
    if vector:
        if env.num_envs != 1:
            raise ValueError("evaluation supports a single VecEnv lane")
        env.seed(seed)
        obs = env.reset()
    else:
        obs, _ = env.reset(seed=seed)
    state = None
    start = True
    returns = []
    score = 0.0
    length = 0
    with torch.inference_mode():
        while len(returns) < episodes:
            if observe is not None:
                observe(len(returns), length, obs)
            action, state = policy.predict(
                obs if vector else np.expand_dims(obs, 0),
                state=state, episode_start=np.array([start]), deterministic=deterministic,
            )
            if vector:
                obs, rewards, dones, infos = env.step(np.asarray(action).reshape(1))
                reward, end = float(rewards[0]), bool(dones[0])
                truncated = end and bool(infos[0].get("TimeLimit.truncated", False))
                terminated = end and not truncated
                final = infos[0]["terminal_observation"] if end else None
            else:
                obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
                reward = float(reward)
                end = bool(terminated or truncated)
                final = obs if end else None
            score += reward
            length += 1
            if not math.isfinite(score):
                raise FloatingPointError("nonfinite evaluation return")
            if end:
                returns.append({
                    "return": score, "length": length, "terminated": bool(terminated),
                    "truncated": bool(truncated), "end_reason": "game_over" if terminated else "time_limit",
                    "final_observation_sha256": hashlib.sha256(np.asarray(final).tobytes()).hexdigest(),
                })
                state, score, length = None, 0.0, 0
                if not vector and len(returns) < episodes:
                    obs, _ = env.reset()
            start = end
    return returns


def _fused_band_add(scaled: torch.Tensor, product: torch.Tensor) -> torch.Tensor:
    """Add an exact double-precision product and round once to float32."""
    scaled64 = scaled.double()
    total = scaled64 + product
    # TwoSum recovers the part rounded away by the float64 addition. It only
    # changes the float32 result when the rounded sum is at a float32 midpoint.
    delta = total - scaled64
    error = (scaled64 - (total - delta)) + (product - delta)
    rounded = total.float()
    rounded64 = rounded.double()
    upper = total > rounded64
    infinity = torch.full_like(rounded, torch.inf)
    neighbor = torch.nextafter(rounded, torch.where(upper, infinity, -infinity))
    midpoint = (rounded64 + neighbor.double()) * 0.5
    use_neighbor = (total == midpoint) & (error != 0) & (upper == (error > 0))
    return torch.where(use_neighbor, neighbor, rounded)


def _expected_target_bands(
    model: DQN, online_bands: torch.Tensor, *, add_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if model.tau in (0.0, 1.0):
        return online_bands
    # SB3 applies Polyak updates to frozen Parameters too. Reproduce the rounding
    # of the fixed bands using the cadence and rollout counter saved by DQN.
    interval = max(model.target_update_interval // model.n_envs, 1)
    updates = int(model._n_calls // interval)
    expected = online_bands.detach().clone()
    previous = torch.empty_like(expected)
    addend = None
    if add_dtype is not None:
        alpha = online_bands.new_tensor(model.tau)
        addend = online_bands.to(add_dtype) * alpha.to(add_dtype)
    for _ in range(updates):
        previous.copy_(expected)
        if addend is None:
            polyak_update((online_bands,), (expected,), model.tau)
        else:
            expected.mul_(1 - model.tau)
            if add_dtype == torch.float64:
                expected.copy_(_fused_band_add(expected, addend))
            else:
                expected.add_(addend)
        if torch.equal(expected, previous):
            break
    return expected


def _target_bands_match(model: DQN, online: torch.Tensor, target: torch.Tensor) -> bool:
    if online.shape != target.shape:
        return False
    if torch.allclose(target, _expected_target_bands(model, online), rtol=1e-6, atol=0.0):
        return True
    if online.device.type != "cpu" or online.dtype != torch.float32 or not 0.0 < model.tau < 1.0:
        return False
    # CPU dispatch can fuse the final multiply-add or round the product first.
    # Replay both variants for a moved checkpoint. SIMD tails can mix them.
    separate = _expected_target_bands(model, online, add_dtype=torch.float32)
    fused = _expected_target_bands(model, online, add_dtype=torch.float64)
    return bool((
        torch.isclose(target, separate, rtol=1e-6, atol=0.0)
        | torch.isclose(target, fused, rtol=1e-6, atol=0.0)
    ).all())


def checkpoint_coordinate_encoding(model: DQN, config: dict) -> CoordinateEncoding:
    """Require the configured and saved online and target encodings to agree."""
    expected = resolve_model_coordinates(config["model"])
    declared = config.get("coordinate_encoding", expected)
    if not isinstance(declared, dict) or declared != expected or any(
        type(declared[key]) is not type(value) for key, value in expected.items()
    ):
        raise ValueError("manifest coordinate encoding does not match its model settings")

    online_bands = None
    for name, network in (("online", model.q_net), ("target", model.q_net_target)):
        layer = network.features_extractor.cnn.coord_conv
        actual = describe_coordinate_encoding(layer.mode, layer.num_freq, layer.normalize)
        if (
            actual != expected
            or layer.position_channels != actual["position_channels"]
            or layer.conv.in_channels != model.observation_space.shape[0] + layer.position_channels
        ):
            raise ValueError(f"{name} checkpoint coordinate encoding does not match its manifest")
        if actual["mode"] == "sinusoidal":
            bands = layer.freq_bands
            if online_bands is None:
                expected_bands = sinusoidal_frequency_bands(
                    actual["num_freq"], dtype=bands.dtype, device=bands.device,
                )
                matches = bands.shape == expected_bands.shape and torch.allclose(
                    bands, expected_bands, rtol=1e-6, atol=0.0,
                )
            else:
                matches = _target_bands_match(model, online_bands, bands)
            if not matches:
                raise ValueError(
                    f"{name} checkpoint coordinate frequency bands do not match its manifest"
                )
            if name == "online":
                online_bands = bands
    return expected


def checkpoint_se_capacity(model: DQN, config: dict) -> SECapacity:
    """Check both the derivation and the realized SE capacity of the checkpoint."""
    expected = resolve_model_se_capacity(config["model"])
    declared = config.get("se_capacity", expected)
    # Compare JSON values strictly so that a bool or float cannot stand in for an int.
    if json.dumps(declared, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("manifest SE capacity does not match its model settings")
    saved = resolve_model_se_capacity(model.policy_kwargs.get("features_extractor_kwargs", {}))
    if saved != expected:
        raise ValueError("checkpoint SE settings do not match its manifest")
    for name, network in (("online", model.q_net), ("target", model.q_net_target)):
        cnn = network.features_extractor.cnn
        for block in expected["blocks"]:
            layer = getattr(cnn, block["name"]).se
            channels, hidden = block["channels"], block["hidden_channels"]
            if (
                layer.fc1.weight.shape != (hidden, channels, 1, 1)
                or layer.fc2.weight.shape != (channels, hidden, 1, 1)
                or sum(parameter.numel() for parameter in layer.parameters()) != block["parameter_count"]
            ):
                raise ValueError(f"{name} checkpoint SE capacity does not match {block['name']}")
    return expected


def checkpoint_initialization_profile(model: DQN, config: dict) -> str:
    expected = model_init_profile(config["model"], missing=LEGACY_INIT_PROVENANCE)
    saved = model_init_profile(model.policy_kwargs.get("features_extractor_kwargs", {}),
                               missing=LEGACY_INIT_PROVENANCE)
    if expected != saved:
        raise ValueError("checkpoint initialization profile does not match its manifest")
    if saved != LEGACY_INIT_PROVENANCE and any(
        net.features_extractor.cnn.init_profile != saved for net in (model.q_net, model.q_net_target)
    ):
        raise ValueError("restored network initialization profile does not match its checkpoint")
    return saved


def _width_projections_match(state: dict, width: int, features: int) -> bool:
    shapes = {
        f"cnn.proj_{scale}.weight": (width, channels, 1, 1)
        for scale, channels in zip(("small", "medium", "large"), SE_STAGE_CHANNELS, strict=True)
    }
    shapes.update({"cnn.final_fc.weight": (features, width), "linear.0.weight": (features, features)})
    for network in ("q_net", "q_net_target"):
        for name, shape in shapes.items():
            tensor = state.get(f"{network}.features_extractor.{name}")
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
                return False
    return True


def _load_checkpoint_with_widths(path: Path, manifest: dict) -> tuple[DQN, dict]:
    """Load the reference graph strictly, restoring a proven v1 width expansion."""
    training = manifest["training"]
    expected = sb3_width_settings(manifest["config"]["model"])
    requested, features = expected["d_model"], expected["features_dim"]
    if type(features) is not int or features < 1 or expected["use_rnn"]:
        raise ValueError("reference checkpoint model widths require positive features_dim and no recurrence")

    valid_request = type(requested) is int and requested > 0
    comparable_request = type(requested) in (int, bool) or (
        type(requested) is float and math.isfinite(requested)
    )
    legacy_candidate = "model_widths" not in training and comparable_request and requested < features
    if not valid_request and not legacy_candidate:
        raise ValueError("reference checkpoint model widths require a positive integer d_model")

    custom_objects = {"buffer_size": 1, "seed": None}
    realized = requested
    if legacy_candidate:
        # The old wrapper saved the requested kwargs even when it widened both
        # graphs or replaced a finite but invalid width. Inspect the digest-
        # checked ZIP before choosing the strict constructor's effective width.
        data, params, _ = load_from_zip_file(path, device="cpu", custom_objects=custom_objects)
        policy = data["policy_kwargs"]
        kwargs = policy.get("features_extractor_kwargs", {})
        if (policy.get("features_extractor_class") is not SB3AtariCNN_Final
                or json.dumps(sb3_width_settings(kwargs), sort_keys=True) != json.dumps(expected, sort_keys=True)):
            raise ValueError("checkpoint model widths do not match manifest model settings")
        state = params["policy"]
        if not (valid_request and _width_projections_match(state, requested, features)):
            if features % min(4, features) or not _width_projections_match(state, features, features):
                raise ValueError("checkpoint model widths disagree across projections or Q-networks")
            realized = features
            custom_objects["policy_kwargs"] = {
                **policy, "features_extractor_kwargs": {**kwargs, "d_model": realized},
            }

    effective = dict(expected, d_model=realized)
    validate_model_widths(**effective)
    model = DQN.load(path, device="cpu", custom_objects=custom_objects)
    saved = sb3_width_settings(model.policy_kwargs.get("features_extractor_kwargs", {}))
    if json.dumps(saved, sort_keys=True) != json.dumps(effective, sort_keys=True):
        raise ValueError("checkpoint model widths do not match manifest model settings")
    observed = reference_model_widths(model, requested)
    for name in ("d_model", "features_dim", "num_heads", "ff_dim"):
        if observed[name] != effective[name]:
            raise ValueError(f"checkpoint model widths disagree with realized {name}")
    if ("model_widths" in training
            and json.dumps(training["model_widths"], sort_keys=True) != json.dumps(observed, sort_keys=True)):
        raise ValueError("manifest model widths do not match the restored checkpoint")
    return model, observed


def _checkpoint_training_counts(model: DQN, training: dict) -> dict:
    """Return verified manifest counts, with nulls for fields older manifests omitted."""
    verified = {}
    for field, label, saved in (
        ("decisions", "training decisions", model.num_timesteps),
        ("optimizer_updates", "optimizer updates", model._n_updates),
    ):
        if field not in training:
            verified[field] = None
            continue
        declared = training[field]
        if type(declared) is not int or declared < 1:
            raise ValueError(f"manifest {label} must be a positive integer")
        if type(saved) is not int or saved != declared:
            raise ValueError(f"checkpoint {label} do not match the manifest: saved {saved!r}, declared {declared}")
        verified[field] = saved
    return verified


def _verify_action_meanings(model: DQN, training: dict, effective: dict) -> str:
    """Check both sources when available and report the strongest matched source."""
    training_protocol = training.get("protocol", {})
    sources = (
        ("training_manifest", training_protocol, "actions"),
        ("checkpoint", vars(model), "atari_action_meanings"),
    )
    verified = "unverified"
    for source, metadata, key in sources:
        if key in metadata:
            meanings = metadata[key]
            if not isinstance(meanings, list) or meanings != effective.get("actions"):
                raise ValueError(f"{source.replace('_', ' ')} ordered action meanings do not match evaluation")
            verified = source
    return verified


def evaluate_checkpoint(run_dir: Path, output: Path, *, episodes: int, mode: str,
                        attention: EvaluationAttention | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if attention is not None:
        attention.validate_paths(run_dir, output)
        if output.resolve().is_relative_to(run_dir.resolve()):
            raise ValueError('diagnostic evaluation receipt must be outside the source run')
        attention.observations.clear()
    if episodes < 1 or mode not in {"deterministic", "stochastic"}:
        raise ValueError("invalid evaluation request")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["training"]["status"] != "completed":
        raise ValueError("evaluation requires a completed v1 reference checkpoint")
    training = manifest["training"]
    start = now()
    record = {
        "schema_version": 1, "run_id": manifest["run_id"], "action_mode": mode,
        "requested_episodes": episodes, "started_at": start, "status": "running",
        "evaluator_source": {"modules": module_identity()},
    }
    try:
        checkpoint = training["checkpoint"]
        seeds = manifest["seeds"]
        preprocessing = resolve_dqn_image_preprocessing(manifest["config"].get("image_preprocessing"))
        record.update(checkpoint=checkpoint, seeds={k: v for k, v in seeds.items() if k.startswith("eval_")},
                      phase_protocol=manifest["config"]["protocol_name"], reward="unclipped_extrinsic",
                      recurrent=False)
        path = checkpoint_for(run_dir, checkpoint)
        torch.set_num_threads(2)
        record["evaluator_runtime"] = runtime_identity()
        model, record["model_widths"] = _load_checkpoint_with_widths(path, manifest)
        branches = attention.branches(model) if attention is not None else None
        validate_dqn_image_space(model.observation_space)
        if not all(network.normalize_images is True for network in (model.policy, model.q_net, model.q_net_target)):
            raise ValueError("DQN checkpoint must have SB3 image normalization enabled")
        record["image_preprocessing"] = preprocessing
        record["coordinate_encoding"] = checkpoint_coordinate_encoding(model, manifest["config"])
        record["se_capacity"] = checkpoint_se_capacity(model, manifest["config"])
        record["initialization"] = {"profile": checkpoint_initialization_profile(model, manifest["config"])}
        dropout = reference_model_dropout(model, manifest["config"])
        if ("dropout" in training
                and json.dumps(training["dropout"], sort_keys=True) != json.dumps(dropout, sort_keys=True)):
            raise ValueError("manifest training dropout does not match the restored checkpoint")
        record["dropout"] = dropout
        identity = _checkpoint_training_counts(model, training)
        seed_process(seeds, "eval")
        model.action_space.seed(seeds["eval_policy_action"])
        env, effective, ale = make_env(manifest["config"]["protocol"], training=False, env_seed=seeds["eval_env"],
                                       action_seed=seeds["eval_action"], observation_seed=seeds["eval_observation"])
        with cleanup_on_exit("close evaluation environment", env.close):
            record["protocol"] = effective
            check_for_correct_spaces(env, model.observation_space, model.action_space)
            identity["action_meanings_source"] = _verify_action_meanings(model, training, effective)
            record["checkpoint_identity"] = identity
            frames = ale_counter(ale)
            rollout_start = perf_counter_ns()
            results = collect_episodes(env, model, episodes=episodes, seed=seeds["eval_env"],
                                       deterministic=mode == "deterministic",
                                       **({'observe': attention.observe} if attention is not None else {}))
            rollout_ns = perf_counter_ns() - rollout_start
            rollout_frames = frames.read()
            decisions = sum(row["length"] for row in results)
            window = counter_window(evaluation_snapshot(0, 0 if rollout_frames is not None else None),
                                    evaluation_snapshot(decisions, rollout_frames), rollout_ns)
            record["counters"] = counter_contract({"evaluation": window}, effective,
                                                 lanes=getattr(env, "num_envs", 1))
        if attention is not None:
            record['attention'] = attention.write(model, branches, output, dict(
                run_id=record['run_id'], checkpoint=checkpoint,
                checkpoint_training_decisions=identity['decisions'],
                environment=effective['env_id'], protocol=record['phase_protocol'],
                evaluation_seeds=record['seeds'], action_mode=mode,
            ))
        record.update(
            episodes=results, status="completed",
            epsilon=0.0 if mode == "deterministic" else float(model.exploration_rate),
        )
    except BaseException as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      reason=error_reason(error), ended_at=now())
        with preserve_primary_error("write failed evaluation receipt", error):
            atomic_json(output, record, replace=False)
        raise
    finally:
        if attention is not None:
            attention.observations.clear()
    record["ended_at"] = now()
    atomic_json(output, record, replace=False)
    return record
