"""Evaluate a saved checkpoint in an independently seeded process and environment."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import VecEnv
import torch

from .artifacts import atomic_json, checkpoint_for, module_identity, now, runtime_identity
from .config import resolve_dqn_image_preprocessing
from .coordinates import CoordinateEncoding, describe_coordinate_encoding, resolve_model_coordinates
from .protocol import make_env
from .training import seed_process, validate_dqn_image_space
from .vision import sinusoidal_frequency_bands


def collect_episodes(env, policy, *, episodes: int, seed: int, deterministic: bool) -> list[dict]:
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


def checkpoint_coordinate_encoding(model: DQN, config: dict) -> CoordinateEncoding:
    """Require the configured and saved online and target encodings to agree."""
    expected = resolve_model_coordinates(config["model"])
    declared = config.get("coordinate_encoding", expected)
    if not isinstance(declared, dict) or declared != expected or any(
        type(declared[key]) is not type(value) for key, value in expected.items()
    ):
        raise ValueError("manifest coordinate encoding does not match its model settings")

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
            expected_bands = sinusoidal_frequency_bands(
                actual["num_freq"], dtype=bands.dtype, device=bands.device,
            )
            if bands.shape != expected_bands.shape or not torch.allclose(
                bands, expected_bands, rtol=1e-6, atol=0.0,
            ):
                raise ValueError(f"{name} checkpoint coordinate frequency bands do not match its manifest")
    return expected


def evaluate_checkpoint(run_dir: Path, output: Path, *, episodes: int, mode: str) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if episodes < 1 or mode not in {"deterministic", "stochastic"}:
        raise ValueError("invalid evaluation request")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["training"]["status"] != "completed":
        raise ValueError("evaluation requires a completed v1 reference checkpoint")
    start = now()
    record = {
        "schema_version": 1, "run_id": manifest["run_id"], "action_mode": mode,
        "requested_episodes": episodes, "started_at": start, "status": "running",
        "evaluator_source": {"modules": module_identity()},
    }
    try:
        checkpoint = manifest["training"]["checkpoint"]
        seeds = manifest["seeds"]
        preprocessing = resolve_dqn_image_preprocessing(manifest["config"].get("image_preprocessing"))
        record.update(checkpoint=checkpoint, seeds={k: v for k, v in seeds.items() if k.startswith("eval_")},
                      phase_protocol=manifest["config"]["protocol_name"], reward="unclipped_extrinsic",
                      recurrent=False)
        path = checkpoint_for(run_dir, checkpoint)
        torch.set_num_threads(2)
        record["evaluator_runtime"] = runtime_identity()
        model = DQN.load(path, device="cpu", custom_objects={"buffer_size": 1, "seed": None})
        validate_dqn_image_space(model.observation_space)
        if not all(network.normalize_images is True for network in (model.policy, model.q_net, model.q_net_target)):
            raise ValueError("DQN checkpoint must have SB3 image normalization enabled")
        record["image_preprocessing"] = preprocessing
        record["coordinate_encoding"] = checkpoint_coordinate_encoding(model, manifest["config"])
        seed_process(seeds, "eval")
        model.action_space.seed(seeds["eval_policy_action"])
        env, effective, _ = make_env(manifest["config"]["protocol"], training=False, env_seed=seeds["eval_env"],
                                     action_seed=seeds["eval_action"], observation_seed=seeds["eval_observation"])
        try:
            record["protocol"] = effective
            results = collect_episodes(env, model, episodes=episodes, seed=seeds["eval_env"],
                                       deterministic=mode == "deterministic")
        finally:
            env.close()
        record.update(
            episodes=results, status="completed",
            epsilon=0.0 if mode == "deterministic" else float(model.exploration_rate),
        )
    except BaseException as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      reason={"type": type(error).__name__, "message": str(error)}, ended_at=now())
        atomic_json(output, record, replace=False)
        raise
    record["ended_at"] = now()
    atomic_json(output, record, replace=False)
    return record
