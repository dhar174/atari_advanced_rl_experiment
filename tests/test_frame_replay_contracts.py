"""End-to-end R12.5/R12.6 contracts: telemetry, R07 parity, learner E2E, fresh-process restore, and negative fixtures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch import nn

from atari_rl.actors import BehaviorChoice, RecurrentActorSession, select_behavior
from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.actors.collector import ActorStep
from atari_rl.adapters.native_boundaries import NativeBoundaryEnv
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.learners import RecurrentLearner
from atari_rl.learners.readout import readout_replay
from atari_rl.learners.recurrent_learner import Schedule
from atari_rl.models.config import MemoryConfig
from atari_rl.models.memory import MemoryCore
from atari_rl.models.state import state_parts
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.recurrent_replay_store import (
    RecurrentReplaySpec,
    RecurrentReplayStore,
    RecurrentUniformSampler,
)
from atari_rl.replay import (
    CAPACITY_UNIT,
    FrameReplaySpec,
    FrameReplayStore,
    FrameStoreSpec,
    FrameUniformSampler,
    estimate_frame_store_bytes,
    estimate_materialized_sequence_bytes,
)
from atari_rl.replay_windows import ReplayWindowAssembler
from atari_rl.resources import replay_storage


def _boundary(*, terminated=False, truncated=False, life_lost=False) -> ActorBoundary:
    seg_end = terminated or truncated or life_lost
    return ActorBoundary(
        terminated=terminated,
        truncated=truncated,
        life_lost=life_lost,
        segment_end=seg_end,
        autoreset=seg_end,
        episode_reset=terminated or truncated,
    )


def _frame(value: int, shape: tuple[int, int] = (4, 4)) -> np.ndarray:
    return np.full(shape, value % 256, dtype=np.uint8)


def _lstm_state(value: float, layers: int = 1, hidden: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((layers, 1, hidden), value, dtype=torch.float32),
        torch.full((layers, 1, hidden), -value, dtype=torch.float32),
    )


def _step(
    *,
    actor_id: int = 0,
    episode_id: int = 0,
    segment_id: int = 0,
    step_id: int,
    obs: np.ndarray,
    next_obs: np.ndarray,
    terminal_obs: np.ndarray | None = None,
    action: int = 0,
    reward: float = 0.0,
    observation_reset: bool = False,
    boundary: ActorBoundary | None = None,
    state_val: float = 0.0,
    source: str = "greedy",
    head: int = 0,
    policy_version: int = 1,
    noise_ref: int | None = None,
    layers: int = 1,
    hidden: int = 4,
) -> ActorStep:
    b = boundary if boundary is not None else _boundary()
    behavior: dict[str, object] = {"source": source, "head": head, "policy_version": policy_version}
    if noise_ref is not None:
        behavior["noise_ref"] = noise_ref
    return ActorStep(
        actor_id=actor_id,
        episode_id=episode_id,
        step_id=step_id,
        segment_id=segment_id,
        observation_reset=observation_reset,
        observation=obs,
        pre_state=_lstm_state(state_val, layers=layers, hidden=hidden),
        post_state=_lstm_state(state_val + 0.1, layers=layers, hidden=hidden),
        action=action,
        behavior=behavior,
        reward=reward,
        terminated=b.terminated,
        truncated=b.truncated,
        next_observation=next_obs,
        terminal_observation=terminal_obs,
        info={},
        autoreset_info={} if b.autoreset else None,
        boundary=b,
    )


def test_metadata_provenance_roundtrip_and_alignment_negative_fixtures() -> None:
    # Test F: every provenance field stays aligned with its exact transition.
    spec = FrameReplaySpec(
        capacity_frames=24, frame_shape=(4, 4), actions=6,
        window=ReplayWindow(burn_in=1, learning=3, horizon=2),
        stack_size=2, cell="LSTM", layers=1, hidden=4, bootstrap_heads=4,
    )
    replay = FrameReplayStore(spec)
    for t in range(6):
        is_last = t == 5
        replay.append_tick(
            (_step(
                actor_id=7, episode_id=3, segment_id=4, step_id=100 + t,
                obs=_frame(10 + t), next_obs=_frame(240 if is_last else 11 + t),
                terminal_obs=_frame(16) if is_last else None,
                action=t, reward=float(100 + t), observation_reset=(t == 0),
                boundary=_boundary(life_lost=True) if is_last else _boundary(),
                state_val=float(50 + t), source=f"policy_{t}", head=t % 4,
                policy_version=200 + t, noise_ref=300 + t,
            ),),
            bootstrap_masks=np.array([[j == (t % 4) for j in range(4)]], dtype=bool),
        )

    # Start at step t=1 (context=1 -> first_obs=t=0, learning=t=1,2,3, lookahead=t=4, obs=t=0..5).
    ref = replay.index.get_plan_for_slot(1).to_ref()  # type: ignore[union-attr]
    batch = replay.materializer.materialize([ref])
    meta = batch.sequences[0]
    assert meta.actor_id == 7
    assert meta.episode_id == 3
    assert meta.segment_id == 4
    assert meta.start_step_id == 100
    assert int(batch.sample_ids[0]) == ref.sequence_id
    assert int(batch.pre_state_policy_versions[0]) == 200
    assert batch.behavior_noise_refs.shape == (1, 5)
    assert batch.behavior_noise_refs[0].tolist() == [300, 301, 302, 303, 304]
    assert batch.actions[0].tolist() == [0, 1, 2, 3, 4]
    assert batch.rewards[0].tolist() == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert [b.source for b in meta.behavior] == [f"policy_{t}" for t in range(5)]
    assert [b.head for b in meta.behavior] == [t % 4 for t in range(5)]
    assert [b.policy_version for b in meta.behavior] == [200 + t for t in range(5)]
    assert batch.bootstrap_mask is not None
    assert batch.bootstrap_mask[0].tolist() == [
        [False, True, False, False],
        [False, False, True, False],
        [False, False, False, True],
    ]

    # Verify state_policy_version tracks the policy version that produced pre_state,
    # NOT the current transition's behavior policy_version.
    no_burn = FrameReplayStore(FrameReplaySpec(
        capacity_frames=16, frame_shape=(4, 4), actions=4,
        window=ReplayWindow(burn_in=0, learning=2, horizon=1),
        stack_size=1, cell="LSTM", layers=1, hidden=4,
    ))
    for t in range(4):
        no_burn.append_tick((_step(
            actor_id=1, episode_id=0, segment_id=0, step_id=t,
            obs=_frame(t), next_obs=_frame(t + 1),
            observation_reset=(t == 0), policy_version=200 + t,
            state_val=float(t),
        ),))
    ref_t1 = no_burn.index.get_plan_for_slot(1).to_ref()  # type: ignore[union-attr]
    b_t1 = no_burn.materializer.materialize([ref_t1])
    assert int(b_t1.pre_state_policy_versions[0]) == 200  # produced by step 0's post_state
    assert b_t1.sequences[0].behavior[0].policy_version == 201

    # Real negative fixtures: corrupted mask fails batch.validate(), cross-episode stack
    # and autoreset-as-terminal_obs fail verify_stack_parity=True.
    bad_lmask = batch.learning_mask.clone()
    bad_lmask[0, 0] = True
    with pytest.raises(ValueError, match="invalid burn-in, learning or lookahead mask"):
        replace(batch, learning_mask=bad_lmask).validate()

    parity_rep = FrameReplayStore(FrameReplaySpec(
        capacity_frames=16, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1),
        stack_size=2, stack_pad_mode="zero", stack_boundary="segment",
    ))
    parity_rep.append_tick((_step(
        actor_id=0, episode_id=0, segment_id=0, step_id=0,
        obs=np.stack([_frame(0), _frame(10)]),
        next_obs=np.stack([_frame(10), _frame(11)]),
        observation_reset=True,
    ),), verify_stack_parity=True)
    # Cross-episode observation carrying previous episode frame 10 must be rejected.
    with pytest.raises(ValueError, match="reconstructed frame stack disagrees"):
        parity_rep.append_tick((_step(
            actor_id=0, episode_id=1, segment_id=1, step_id=1,
            obs=np.stack([_frame(10), _frame(20)]),
            next_obs=np.stack([_frame(20), _frame(21)]),
            observation_reset=True,
        ),), verify_stack_parity=True)
    # Autoreset observation substituted as terminal_obs must be rejected.
    with pytest.raises(ValueError, match="reconstructed terminal frame stack disagrees"):
        parity_rep.append_tick((_step(
            actor_id=0, episode_id=0, segment_id=0, step_id=1,
            obs=np.stack([_frame(10), _frame(11)]),
            next_obs=np.stack([_frame(0), _frame(99)]),
            terminal_obs=np.stack([_frame(0), _frame(99)]),
            observation_reset=False, boundary=_boundary(terminated=True),
        ),), verify_stack_parity=True)

    # Verify life_lost boundary stays distinct from terminated/truncated.
    ref_last = replay.index.get_plan_for_slot(5).to_ref()  # type: ignore[union-attr]
    b_last = replay.materializer.materialize([ref_last])
    assert bool(b_last.life_lost[0, 1])
    assert bool(b_last.segment_end[0, 1])
    assert bool(b_last.autoreset[0, 1])
    assert not bool(b_last.terminated[0, 1])
    assert not bool(b_last.truncated[0, 1])
    assert not bool(b_last.episode_reset[0, 1])
    assert not (b_last.observations == 240).any()


def test_exact_capacity_accounting_reference_math_and_resources_integration() -> None:
    # Test G: static arithmetic regression guard for audited scales.
    bytes_200k = estimate_frame_store_bytes(200_000, (84, 84))
    bytes_1m = estimate_frame_store_bytes(1_000_000, (84, 84))
    bytes_mat_200k = estimate_materialized_sequence_bytes(200_000, 121, 4, (84, 84))
    assert abs(bytes_200k / (1024 ** 3) - 1.314) < 0.005
    assert abs(bytes_1m / (1024 ** 3) - 6.571) < 0.005
    assert abs(bytes_mat_200k / (1024 ** 3) - 636.11) < 0.02

    # Negative fixture: ambiguous/wrong capacity unit is rejected on both spec types.
    with pytest.raises(ValueError, match="capacity_unit"):
        FrameStoreSpec(capacity_frames=16, frame_shape=(8, 8), actions=4, capacity_unit="sequences")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capacity_unit"):
        FrameReplaySpec(
            capacity_frames=16, frame_shape=(8, 8), actions=4,
            window=ReplayWindow(burn_in=0, learning=1, horizon=1),
            capacity_unit="sequences",  # type: ignore[arg-type]
        )

    # Changing (b, u, n) changes valid_sequence_starts without changing raw_frame_bytes.
    short_replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=64, frame_shape=(8, 8), actions=4,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1), stack_size=4,
        cell="LSTM", layers=1, hidden=4, boundary_policy="exclude_incomplete",
        default_batch_size=2,
    ))
    long_replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=64, frame_shape=(8, 8), actions=4,
        window=ReplayWindow(burn_in=4, learning=8, horizon=3), stack_size=4,
        cell="LSTM", layers=1, hidden=4, boundary_policy="exclude_incomplete",
        default_batch_size=2,
    ))
    for t in range(18):
        is_last = t == 17
        step = _step(
            step_id=t, obs=_frame(t, shape=(8, 8)), next_obs=_frame(t + 1, shape=(8, 8)),
            terminal_obs=_frame(t + 1, shape=(8, 8)) if is_last else None,
            observation_reset=(t == 0), boundary=_boundary(terminated=is_last),
        )
        short_replay.append_tick((step,))
        long_replay.append_tick((step,))

    # Materialize one batch so staging pool is populated and verified separately from durable bytes.
    _ = FrameUniformSampler(seed=3).sample(short_replay, 2)
    short_rep = short_replay.memory_report()
    long_rep = long_replay.memory_report()
    assert short_rep.valid_sequence_starts > long_rep.valid_sequence_starts > 0
    assert short_rep.raw_frame_bytes == long_rep.raw_frame_bytes == 64 * 8 * 8
    assert short_rep.transition_metadata_bytes == 64 * 167  # 127 original bytes + 32 write identities + 8 decision ID
    assert short_rep.index_bytes == 64 * 40  # 2 int32 + 4 int64
    assert short_rep.bootstrap_behavior_metadata_bytes == 64 * 22  # int16 + int32 + 2 int64
    assert short_rep.recurrent_state_bytes == 64 * 13 + 64 * 1 * 4 * 4 * 2  # meta + LSTM (h, c) fp32
    assert short_rep.staging_pool_bytes == 2 * 2 * 4 * 8 * 8  # [B=2, O=2, C=4, H=8, W=8] uint8
    assert short_rep.staging_inflight_batches == 0
    assert short_rep.capacity_unit == CAPACITY_UNIT
    assert short_rep.priority_bytes == 0
    assert short_rep.feature_cache_bytes == 0

    assert short_rep.total_replay_bytes == (
        short_rep.raw_frame_bytes
        + short_rep.transition_metadata_bytes
        + short_rep.index_bytes
        + short_rep.recurrent_state_bytes
        + short_rep.bootstrap_behavior_metadata_bytes
        + short_rep.priority_bytes
    )

    # Verify resources.replay_storage consumes FrameReplayStore cleanly and preserves pin_memory_requested.
    res = replay_storage(long_replay)
    assert res["status"] == "measured"
    assert res["unit"] == "unique_frames"
    assert res["capacity_frames"] == 64
    assert res["observation_layout"] == "frame_addressed_uint8_ring"
    assert res["observation_bytes"] == 64 * 8 * 8
    assert res["total_bytes"] == long_rep.total_replay_bytes
    assert res["sequence_starts"] == long_rep.valid_sequence_starts
    assert res["feature_cache_bytes"] == 0
    assert "pin_memory_requested" in res
    assert res["pin_memory_requested"] == long_rep.pin_memory_requested

    # Verify resources.replay_storage preserves custom mappings even when status != "measured".
    class _PartialReporter:
        def storage_report(self):
            return {"status": "partial", "reason": "custom_probe"}

    assert replay_storage(_PartialReporter()) == {"status": "partial", "reason": "custom_probe"}


def test_bounded_staging_under_repeated_sampling_and_wraparound() -> None:
    # Test H integration: repeated sample/collect cycles never grow staging pool or leak leases.
    spec = FrameReplaySpec(
        capacity_frames=16, frame_shape=(4, 4), actions=4,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=2, max_inflight_batches=2, default_batch_size=3,
    )
    replay = FrameReplayStore(spec)
    sampler = FrameUniformSampler(seed=99)
    ep_id = 0
    seg_step = 0
    for step_id in range(80):
        is_last = seg_step == 9
        replay.append_tick((_step(
            episode_id=ep_id, segment_id=ep_id, step_id=step_id,
            obs=_frame(step_id), next_obs=_frame(step_id + 1),
            terminal_obs=_frame(step_id + 1) if is_last else None,
            observation_reset=(seg_step == 0),
            boundary=_boundary(terminated=is_last),
        ),))
        if is_last:
            ep_id += 1
            seg_step = 0
        else:
            seg_step += 1
        if replay.valid_start_count >= 3:
            batch = sampler.sample(replay, 3)
            assert batch.observations.dtype == torch.uint8
            assert replay.staging_pool.inflight_count == 0
            assert replay.staging_pool.allocated_bytes <= 2 * (3 * 4 * 2 * 4 * 4)
            with sampler.sample_staged(replay, 3) as staged:
                assert replay.staging_pool.inflight_count == 1
                assert staged.observations.shape == (3, 4, 2, 4, 4)
            assert replay.staging_pool.inflight_count == 0
    assert replay.store.total_evicted > 3 * replay.capacity_frames


def test_fresh_process_checkpoint_roundtrip_and_deterministic_continuation(tmp_path: Path) -> None:
    # Test I: save after nontrivial wraparound, restore in a fresh Python subprocess.
    spec = FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), actions=4,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=2, cell="LSTM", layers=1, hidden=3, bootstrap_heads=2,
        default_batch_size=2,
    )
    replay = FrameReplayStore(spec)
    sampler = FrameUniformSampler(seed=1234)
    for t in range(20):
        is_last = (t + 1) % 7 == 0
        ep = t // 7
        replay.append_tick(
            (_step(
                episode_id=ep, segment_id=ep, step_id=t,
                obs=_frame(t * 5), next_obs=_frame((t + 1) * 5),
                terminal_obs=_frame(t * 5 + 2) if is_last else None,
                action=t % 4, reward=float(t) * 0.5,
                observation_reset=(t % 7 == 0),
                boundary=_boundary(terminated=is_last),
                state_val=float(t + 1), source="eps", head=t % 2, policy_version=10 + ep,
                noise_ref=500 + t, layers=1, hidden=3,
            ),),
            bootstrap_masks=np.array([[True, t % 2 == 0]], dtype=bool),
        )
    # Advance sampler RNG before saving so continuation checks restored generator state.
    _ = sampler.sample(replay, 2)
    saved_replay_sd = replay.state_dict()
    ckpt_path = tmp_path / "r12_replay_ckpt.pt"
    torch.save({
        "spec": asdict(spec),
        "replay": saved_replay_sd,
        "sampler": sampler.state_dict(),
    }, ckpt_path)

    # Confirm restoring onto a live store bumps epoch (preventing cross-restore race aliasing).
    epoch_before = replay.store.epoch
    replay.load_state_dict(deepcopy(saved_replay_sd))
    assert replay.store.epoch > epoch_before

    control_batch = sampler.sample(replay, 2)
    expected_report = replay.memory_report().to_dict()

    code = f"""
import numpy as np
import torch
from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.actors.collector import ActorStep
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import FrameReplaySpec, FrameReplayStore, FrameUniformSampler

payload = torch.load({str(ckpt_path)!r}, weights_only=False)
raw = payload["spec"]
spec = FrameReplaySpec(**{{**raw, "frame_shape": tuple(raw["frame_shape"]), "window": ReplayWindow(**raw["window"])}})
replay = FrameReplayStore(spec)
replay.load_state_dict(payload["replay"])
sampler = FrameUniformSampler(seed=0)
sampler.load_state_dict(payload["sampler"])
batch = sampler.sample(replay, 2)
restored_sd = replay.state_dict()

# Append a post-restore tick using a fresh actor_id.
b = ActorBoundary(terminated=False, truncated=False, life_lost=False, segment_end=False, autoreset=False, episode_reset=False)
step = ActorStep(
    actor_id=99, episode_id=99, step_id=0, segment_id=99, observation_reset=True,
    observation=np.full((4, 4), 77, dtype=np.uint8),
    pre_state=(torch.zeros((1, 1, 3)), torch.zeros((1, 1, 3))),
    post_state=(torch.ones((1, 1, 3)), -torch.ones((1, 1, 3))),
    action=1, behavior={{"source": "post", "head": 0, "policy_version": 99, "noise_ref": 999}},
    reward=2.5, terminated=False, truncated=False,
    next_observation=np.full((4, 4), 78, dtype=np.uint8),
    terminal_observation=None, info={{}}, autoreset_info=None, boundary=b,
)
inserted_before = replay.store.total_inserted
replay.append_tick((step,), bootstrap_masks=np.array([[True, False]], dtype=bool))

torch.save({{
    "restored_sd": restored_sd,
    "ids": batch.sample_ids,
    "obs": batch.observations,
    "actions": batch.actions,
    "rewards": batch.rewards,
    "state_h": batch.pre_state[0],
    "state_c": batch.pre_state[1],
    "obs_valid": batch.observation_valid,
    "burn_in": batch.burn_in,
    "learning_mask": batch.learning_mask,
    "lookahead_valid": batch.lookahead_valid,
    "reset": batch.reset,
    "segment_end": batch.segment_end,
    "autoreset": batch.autoreset,
    "episode_reset": batch.episode_reset,
    "bmask": batch.bootstrap_mask,
    "noise": batch.behavior_noise_refs,
    "sver": batch.pre_state_policy_versions,
    "behavior": [[(x.source, x.head, x.policy_version) for x in s.behavior] for s in batch.sequences],
    "inserted_delta": replay.store.total_inserted - inserted_before,
}}, {str(tmp_path / "restored_out.pt")!r})
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"

    restored = torch.load(tmp_path / "restored_out.pt", weights_only=False)
    def _assert_tree_equal(a: object, b: object, path: str) -> None:
        if isinstance(a, np.ndarray):
            assert isinstance(b, np.ndarray) and np.array_equal(a, b), f"array mismatch: {path}"
        elif isinstance(a, torch.Tensor):
            assert isinstance(b, torch.Tensor) and torch.equal(a, b), f"tensor mismatch: {path}"
        elif isinstance(a, dict):
            assert isinstance(b, dict) and a.keys() == b.keys(), f"dict keys mismatch: {path}"
            for k in a:
                _assert_tree_equal(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert isinstance(b, list) and len(a) == len(b), f"list mismatch: {path}"
            for idx_item, (xa, xb) in enumerate(zip(a, b, strict=True)):
                _assert_tree_equal(xa, xb, f"{path}[{idx_item}]")
        else:
            assert a == b, f"value mismatch at {path}: {a!r} != {b!r}"

    # Full store, index, and lane state_dict equality (frames, frame_ids, generations, links, plans, state_h/c).
    rsd = restored["restored_sd"]
    _assert_tree_equal(rsd["store"], saved_replay_sd["store"], "store")
    _assert_tree_equal(rsd["index"], saved_replay_sd["index"], "index")
    _assert_tree_equal(rsd["lanes"], saved_replay_sd["lanes"], "lanes")
    assert torch.equal(restored["ids"], control_batch.sample_ids)
    assert torch.equal(restored["obs"], control_batch.observations)
    assert torch.equal(restored["actions"], control_batch.actions)
    assert torch.equal(restored["rewards"], control_batch.rewards)
    assert torch.equal(restored["state_h"], control_batch.pre_state[0])
    assert torch.equal(restored["state_c"], control_batch.pre_state[1])
    for attr in (
        "obs_valid", "burn_in", "learning_mask", "lookahead_valid",
        "reset", "segment_end", "autoreset", "episode_reset",
    ):
        ctrl_attr = "observation_valid" if attr == "obs_valid" else attr
        assert torch.equal(restored[attr], getattr(control_batch, ctrl_attr)), f"mask mismatch: {attr}"
    assert torch.equal(restored["bmask"], control_batch.bootstrap_mask)
    assert torch.equal(restored["noise"], control_batch.behavior_noise_refs)
    assert torch.equal(restored["sver"], control_batch.pre_state_policy_versions)
    assert restored["behavior"] == [
        [(x.source, x.head, x.policy_version) for x in s.behavior] for s in control_batch.sequences
    ]
    assert restored["inserted_delta"] == 2  # obs frame + open frontier next_obs frame
    assert expected_report["evicted_frames"] > 0

    # Stride > 1 state_free_list and pool occupancy roundtrip cleanly.
    s2_spec = FrameReplaySpec(
        capacity_frames=10, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1),
        stack_size=1, cell="LSTM", layers=1, hidden=2, state_snapshot_stride=2,
    )
    s2 = FrameReplayStore(s2_spec)
    for t in range(13):
        s2.append_tick((_step(
            episode_id=0, segment_id=0, step_id=t,
            obs=_frame(t), next_obs=_frame(t + 1),
            observation_reset=(t == 0), state_val=float(t), hidden=2,
        ),))
    s2_sd = s2.state_dict()
    s2_restored = FrameReplayStore(s2_spec)
    s2_restored.load_state_dict(deepcopy(s2_sd))
    assert s2_restored.store.state_pool_used == s2.store.state_pool_used
    assert s2_restored.state_dict()["store"]["state"]["state_free_list"] == s2_sd["store"]["state"]["state_free_list"]
    assert s2_restored.valid_start_count == s2.valid_start_count

    # Tampered index, frames dtype, and missing lane cursor field must fail loudly.
    bad = deepcopy(saved_replay_sd)
    bad["index"]["plans"] = []
    with pytest.raises(ValueError, match="disagrees"):
        FrameReplayStore(spec).load_state_dict(bad)

    bad_dtype = deepcopy(saved_replay_sd)
    bad_dtype["store"]["state"]["frames"] = bad_dtype["store"]["state"]["frames"].astype(np.float32)
    with pytest.raises(ValueError, match="frames"):
        FrameReplayStore(spec).load_state_dict(bad_dtype)

    bad_lane = deepcopy(saved_replay_sd)
    del bad_lane["lanes"][0]["segment_step"]
    with pytest.raises(ValueError, match="lane"):
        FrameReplayStore(spec).load_state_dict(bad_lane)


class _TinyPixelEnv(gym.Env):
    def __init__(self, ep_len: int = 5):
        super().__init__()
        self.observation_space = gym.spaces.Box(0, 255, shape=(4, 4), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(2)
        self._ep_len = ep_len
        self._t = 0
        self._base = 1

    def _obs(self) -> np.ndarray:
        return np.full((4, 4), (self._base * 17 + self._t) % 256, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._base += 1
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        terminated = self._t >= self._ep_len
        return self._obs(), float(self._t + action), terminated, False, {}


class _TinyRecurrentModel(nn.Module):
    def __init__(self, cell: str):
        super().__init__()
        self.memory = MemoryCore(16, MemoryConfig(cell=cell, hidden_size=4, layers=1, learnable_init=False))
        self.head = nn.Linear(4, 2)

    def forward(self, observations: torch.Tensor, state):
        flat = observations.reshape(*observations.shape[:2], -1).float() / 255.0
        out, post = self.memory(flat, state)
        return self.head(out), post

    def initial_state(self, batch_size: int):
        return self.memory.initial_state(batch_size)


def test_r07_parity_between_recurrent_replay_store_and_frame_replay_store() -> None:
    window = ReplayWindow(burn_in=1, learning=2, horizon=2)
    model = _TinyRecurrentModel("LSTM")
    vec = DummyVecEnv([
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=5), life_loss_segments=False, lives_reader=lambda _env: 1)
    ])
    adapter = SB3VecEnvAdapter(vec, require_native_boundaries=True)
    session = RecurrentActorSession(
        adapter, (0,), initial_state=model.initial_state,
        forward=lambda obs, st: (model(obs.unsqueeze(1), st)[0][:, 0], model(obs.unsqueeze(1), st)[1]),
    )
    session.reset(seed=11)
    assembler = ReplayWindowAssembler(window, (0,))
    r07_store = RecurrentReplayStore(RecurrentReplaySpec(
        capacity=16, window=window, observation_shape=(4, 4), observation_dtype="uint8",
        actions=2, cell="LSTM", layers=1, hidden=4,
    ))
    r12_store = FrameReplayStore(FrameReplaySpec(
        capacity_frames=32, frame_shape=(4, 4), actions=2, window=window,
        stack_size=1, start_stride=window.learning, cell="LSTM", layers=1, hidden=4,
    ))

    choices = (BehaviorChoice("greedy", policy_version=1),)
    rng = np.random.default_rng(5)
    for _ in range(10):
        def publish(records):
            assembler.append_tick(records, publish=r07_store.append_many)
            r12_store.append_tick(records)
        session.collect(lambda scores: select_behavior(scores, choices, rng=rng), publish)
    assembler.drain(publish=r07_store.append_many)
    r12_store.drain()
    vec.close()

    assert len(r07_store) == len(r12_store) > 0
    for idx in range(len(r07_store)):
        r07_row = r07_store[idx]
        r12_ref = r12_store[idx]
        r12_batch = r12_store.materializer.materialize([r12_ref])
        assert torch.equal(r12_batch.observations[0, :, 0], r07_row.observations)
        assert torch.equal(r12_batch.actions[0], r07_row.actions)
        assert torch.equal(r12_batch.rewards[0], r07_row.rewards)
        assert torch.equal(r12_batch.observation_valid[0], r07_row.observation_valid)
        assert torch.equal(r12_batch.reset[0], r07_row.reset)
        assert torch.equal(r12_batch.burn_in[0], r07_row.burn_in)
        assert torch.equal(r12_batch.lookahead_valid[0], r07_row.lookahead_valid)
        assert torch.equal(r12_batch.transition_valid[0], r07_row.transition_valid)
        assert torch.equal(r12_batch.learning_mask[0], r07_row.learning_mask)
        for flag in ("terminated", "truncated", "life_lost", "segment_end", "autoreset", "episode_reset"):
            assert torch.equal(getattr(r12_batch, flag)[0], getattr(r07_row, flag)), f"boundary mismatch: {flag}"
        assert r12_batch.sequences[0].actor_id == r07_row.actor_id
        assert r12_batch.sequences[0].episode_id == r07_row.episode_id
        assert r12_batch.sequences[0].segment_id == r07_row.segment_id
        assert r12_batch.sequences[0].start_step_id == r07_row.start_step_id
        assert r12_batch.sequences[0].behavior == r07_row.behavior
        assert torch.equal(r12_batch.pre_state[0], r07_row.pre_state[0])
        assert torch.equal(r12_batch.pre_state[1], r07_row.pre_state[1])

    # Confirm readout_replay runs directly on FrameReplayBatch and matches RecurrentReplayBatch outputs & carry.
    r07_batch = RecurrentUniformSampler(7).sample(r07_store, len(r07_store))
    r12_full = r12_store.materializer.materialize([r12_store[i] for i in r07_batch.fifo_positions])

    class _ObsReadoutModel(nn.Module):
        def initial_state(self, batch_size: int):
            return model.initial_state(batch_size)

        def __call__(self, observations: torch.Tensor, state):
            obs_hw = observations.squeeze(2) if observations.ndim == 5 else observations
            return model(obs_hw, state)

    out_r07 = readout_replay(_ObsReadoutModel(), r07_batch, seed=r07_batch.pre_state)
    out_r12 = readout_replay(_ObsReadoutModel(), r12_full, seed=r12_full.pre_state)
    assert torch.allclose(out_r07.outputs, out_r12.outputs)
    assert torch.allclose(out_r07.final_outputs, out_r12.final_outputs)
    for p0, p1 in zip(state_parts(out_r07.final_state), state_parts(out_r12.final_state), strict=True):
        assert torch.allclose(p0, p1)


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_recurrent_learner_end_to_end_with_frame_replay_store(cell: str) -> None:
    window = ReplayWindow(burn_in=1, learning=2, horizon=2)

    class _ReadoutAdapter(nn.Module):
        def __init__(self, core: _TinyRecurrentModel):
            super().__init__()
            self.core = core

        def initial_state(self, batch_size: int):
            return self.core.initial_state(batch_size)

        def __call__(self, observations: torch.Tensor, state):
            # Take newest stacked frame [B, T, H, W] for recurrent readout.
            return self.core(observations[:, :, -1], state)

    def _compute_values(model: _TinyRecurrentModel, batch) -> torch.Tensor:
        ro = readout_replay(_ReadoutAdapter(model), batch, seed=batch.pre_state)
        q_all = ro.outputs[:, :-1][batch.learning_mask]
        actions = batch.actions[batch.learning_mask].unsqueeze(-1)
        return q_all.gather(-1, actions)

    def build_learner() -> RecurrentLearner:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            online = _TinyRecurrentModel(cell)
        return RecurrentLearner(
            model_spec={"model": "r12-learner-fixture", "version": 1},
            config={"cell": cell, "window": asdict(window)},
            online=online,
            target=deepcopy(online),
            optimizer=torch.optim.Adam(online.parameters(), lr=0.01),
            replay=FrameReplayStore(FrameReplaySpec(
                capacity_frames=20, frame_shape=(4, 4), actions=2, window=window,
                stack_size=2, cell=cell, layers=1, hidden=4, default_batch_size=2,
            )),
            sampler=FrameUniformSampler(seed=17),
            batch_size=2,
            schedule=Schedule(learning_starts=2, update_interval=1),
            evaluator=lambda model, n: float(n),
            targets=lambda target, batch: _compute_values(target, batch) + batch.rewards[batch.learning_mask].unsqueeze(1),
            loss=lambda model, batch, targets: (_compute_values(model, batch) - targets).square().mean(),
        )

    learner = build_learner()
    vec = DummyVecEnv([
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=5), life_loss_segments=False, lives_reader=lambda _env: 1),
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=4), life_loss_segments=False, lives_reader=lambda _env: 1),
    ])
    session = RecurrentActorSession(
        SB3VecEnvAdapter(vec, require_native_boundaries=True), (0, 1),
        initial_state=learner.online.initial_state,
        forward=lambda obs, st: (
            learner.online(obs.unsqueeze(1), st)[0][:, 0],
            learner.online(obs.unsqueeze(1), st)[1],
        ),
    )
    session.reset(seed=5)
    choices = (BehaviorChoice("greedy", policy_version=1), BehaviorChoice("greedy", policy_version=1))
    rng = np.random.default_rng(19)
    learner.attach_actor_collection(session, lambda scores: select_behavior(scores, choices, rng=rng))

    # Collect across >=1 ring wraparound with multiple learner updates executing MemoryCore gradients.
    mem_before = [p.detach().clone() for p in learner.online.memory.parameters()]
    updates = 0
    for _ in range(14):
        assert learner.collect(1) == 2
        if learner.can_update():
            batch = learner.sample_batch()
            loss_val = learner.update(batch)
            assert np.isfinite(loss_val)
            updates += 1
    assert updates >= 3
    assert learner.replay.store.total_evicted > 0
    assert any(not torch.equal(p0, p1) for p0, p1 in zip(mem_before, learner.online.memory.parameters(), strict=True))

    pre_drain_len = len(learner.replay)
    drained = learner.drain_collection()
    assert drained == len(learner.replay) - pre_drain_len
    vec.close()

    ckpt = learner.state_dict()
    restored = RecurrentLearner.load_state_dict(ckpt, build=build_learner)
    assert restored.counters == learner.counters
    assert len(restored.replay) == len(learner.replay)
    assert restored.schedule == learner.schedule
    next_orig = learner.sampler.sample(learner.replay, 2)
    next_rest = restored.sampler.sample(restored.replay, 2)
    assert torch.equal(next_orig.sample_ids, next_rest.sample_ids)
    assert torch.equal(next_orig.observations, next_rest.observations)

    # Reusing actor_ids already present in restored FrameReplayStore lane history must be rejected.
    vec_reused = DummyVecEnv([
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=4), life_loss_segments=False, lives_reader=lambda _env: 1),
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=4), life_loss_segments=False, lives_reader=lambda _env: 1),
    ])
    session_reused = RecurrentActorSession(
        SB3VecEnvAdapter(vec_reused, require_native_boundaries=True), (0, 1),
        initial_state=restored.online.initial_state,
        forward=lambda obs, st: (
            restored.online(obs.unsqueeze(1), st)[0][:, 0],
            restored.online(obs.unsqueeze(1), st)[1],
        ),
    )
    with pytest.raises(ValueError, match="actor_ids already present"):
        restored.attach_actor_collection(session_reused, lambda scores: select_behavior(scores, choices, rng=rng))
    vec_reused.close()

    # Fresh actor_ids attach and collect cleanly after restore.
    vec_fresh = DummyVecEnv([
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=4), life_loss_segments=False, lives_reader=lambda _env: 1),
        lambda: NativeBoundaryEnv(_TinyPixelEnv(ep_len=4), life_loss_segments=False, lives_reader=lambda _env: 1),
    ])
    session_fresh = RecurrentActorSession(
        SB3VecEnvAdapter(vec_fresh, require_native_boundaries=True), (10, 11),
        initial_state=restored.online.initial_state,
        forward=lambda obs, st: (
            restored.online(obs.unsqueeze(1), st)[0][:, 0],
            restored.online(obs.unsqueeze(1), st)[1],
        ),
    )
    session_fresh.reset(seed=23)
    restored.attach_actor_collection(session_fresh, lambda scores: select_behavior(scores, choices, rng=rng))
    assert restored.collect(2) == 4
    vec_fresh.close()
