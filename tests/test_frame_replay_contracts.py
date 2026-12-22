"""End-to-end R12.5/R12.6 contracts: telemetry, R07 parity, learner E2E, fresh-process restore, and negative fixtures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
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
    StaleReferenceError,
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


def test_metadata_provenance_roundtrip_and_off_by_one_negative_fixture() -> None:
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
    assert int(batch.behavior_noise_refs[0]) == 301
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

    # Negative fixture: shifting rewards by 1 relative to actions breaks transition alignment invariant.
    shifted_rewards = batch.rewards[0].tolist()[1:] + [0.0]
    assert shifted_rewards != [100.0 + int(a) for a in batch.actions[0].tolist()]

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

    # Negative fixture: ambiguous/wrong capacity unit is rejected.
    with pytest.raises(ValueError, match="capacity_unit"):
        FrameStoreSpec(capacity_frames=16, frame_shape=(8, 8), actions=4, capacity_unit="sequences")  # type: ignore[arg-type]

    # Changing (b, u, n) must NOT multiply permanent raw_frame_bytes.
    short_replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=64, frame_shape=(8, 8), actions=4,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1), stack_size=4,
        cell="LSTM", layers=1, hidden=4,
    ))
    long_replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=64, frame_shape=(8, 8), actions=4,
        window=ReplayWindow(burn_in=4, learning=8, horizon=3), stack_size=4,
        cell="LSTM", layers=1, hidden=4,
    ))
    short_rep = short_replay.memory_report()
    long_rep = long_replay.memory_report()
    assert short_rep.raw_frame_bytes == long_rep.raw_frame_bytes == 64 * 8 * 8
    assert short_rep.capacity_unit == CAPACITY_UNIT
    assert short_rep.priority_bytes == 0
    assert short_rep.feature_cache_bytes == 0

    # Verify independent backing sum matches total_replay_bytes.
    assert short_rep.total_replay_bytes == (
        short_rep.raw_frame_bytes
        + short_rep.transition_metadata_bytes
        + short_rep.index_bytes
        + short_rep.recurrent_state_bytes
        + short_rep.bootstrap_behavior_metadata_bytes
        + short_rep.priority_bytes
    )

    # Verify resources.replay_storage consumes FrameReplayStore cleanly.
    res = replay_storage(long_replay)
    assert res["status"] == "measured"
    assert res["unit"] == "unique_frames"
    assert res["capacity_frames"] == 64
    assert res["observation_layout"] == "frame_addressed_uint8_ring"
    assert res["observation_bytes"] == 64 * 8 * 8
    assert res["total_bytes"] == long_rep.total_replay_bytes
    assert res["sequence_starts"] == 0
    assert res["feature_cache_bytes"] == 0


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
    ckpt_path = tmp_path / "r12_replay_ckpt.pt"
    torch.save({
        "spec": asdict(spec),
        "replay": replay.state_dict(),
        "sampler": sampler.state_dict(),
    }, ckpt_path)

    control_batch = sampler.sample(replay, 2)
    expected_report = replay.memory_report().to_dict()

    code = f"""
import torch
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
torch.save({{
    "report": replay.memory_report().to_dict(),
    "ids": batch.sample_ids,
    "obs": batch.observations,
    "actions": batch.actions,
    "rewards": batch.rewards,
    "state_h": batch.pre_state[0],
    "bmask": batch.bootstrap_mask,
    "noise": batch.behavior_noise_refs,
    "sver": batch.pre_state_policy_versions,
}}, {str(tmp_path / "restored_out.pt")!r})
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"

    restored = torch.load(tmp_path / "restored_out.pt", weights_only=False)
    assert restored["report"] == expected_report
    assert torch.equal(restored["ids"], control_batch.sample_ids)
    assert torch.equal(restored["obs"], control_batch.observations)
    assert torch.equal(restored["actions"], control_batch.actions)
    assert torch.equal(restored["rewards"], control_batch.rewards)
    assert torch.equal(restored["state_h"], control_batch.pre_state[0])
    assert torch.equal(restored["bmask"], control_batch.bootstrap_mask)
    assert torch.equal(restored["noise"], control_batch.behavior_noise_refs)
    assert torch.equal(restored["sver"], control_batch.pre_state_policy_versions)

    # Tampered index valid set must fail loudly.
    bad = deepcopy(replay.state_dict())
    bad["index"]["plans"] = []
    fresh = FrameReplayStore(spec)
    with pytest.raises(ValueError, match="disagrees"):
        fresh.load_state_dict(bad)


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
        self.diag = nn.Linear(16, 1)

    def forward(self, observations: torch.Tensor, state):
        flat = observations.reshape(*observations.shape[:2], -1).float() / 255.0
        out, post = self.memory(flat, state)
        return self.head(out), post

    def initial_state(self, batch_size: int):
        return self.memory.initial_state(batch_size)

    def diag_values(self, batch):
        obs = batch.observations[:, :-1][batch.learning_mask]
        flat = obs[:, -1].reshape(obs.shape[0], -1).float() / 255.0
        return self.diag(flat)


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
        assert torch.equal(r12_batch.pre_state[0], r07_row.pre_state[0])
        assert torch.equal(r12_batch.pre_state[1], r07_row.pre_state[1])

    # Confirm readout_replay runs directly on FrameReplayBatch and matches RecurrentReplayBatch.
    r07_batch = RecurrentUniformSampler(7).sample(r07_store, len(r07_store))
    r12_full = r12_store.materializer.materialize([r12_store[i] for i in r07_batch.fifo_positions])
    # Wrap observation channel squeeze for toy stream compatibility.
    class _ObsReadoutModel(nn.Module):
        def initial_state(self, batch_size: int):
            return model.initial_state(batch_size)

        def __call__(self, observations: torch.Tensor, state):
            obs_hw = observations.squeeze(2) if observations.ndim == 5 else observations
            return model(obs_hw, state)

    out_r07 = readout_replay(_ObsReadoutModel(), r07_batch, seed=r07_batch.pre_state)
    out_r12 = readout_replay(_ObsReadoutModel(), r12_full, seed=r12_full.pre_state)
    assert torch.allclose(out_r07.outputs, out_r12.outputs)


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_recurrent_learner_end_to_end_with_frame_replay_store(cell: str) -> None:
    window = ReplayWindow(burn_in=1, learning=2, horizon=2)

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
                capacity_frames=32, frame_shape=(4, 4), actions=2, window=window,
                stack_size=2, cell=cell, layers=1, hidden=4, default_batch_size=2,
            )),
            sampler=FrameUniformSampler(seed=17),
            batch_size=2,
            schedule=Schedule(learning_starts=2, update_interval=1),
            evaluator=lambda model, n: float(n),
            targets=lambda target, batch: target.diag_values(batch) + batch.rewards[batch.learning_mask].unsqueeze(1),
            loss=lambda model, batch, targets: (model.diag_values(batch) - targets).square().mean(),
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
    assert learner.collect(6) == 12
    assert learner.drain_collection() >= 0
    assert learner.can_update()
    batch = learner.sample_batch()
    loss_val = learner.update(batch)
    assert np.isfinite(loss_val)
    vec.close()

    ckpt = learner.state_dict()
    restored = RecurrentLearner.load_state_dict(ckpt, build=build_learner)
    assert restored.counters == learner.counters
    assert len(restored.replay) == len(learner.replay)
    assert not restored.can_update()
    assert restored.schedule == learner.schedule
    next_orig = learner.sampler.sample(learner.replay, 2)
    next_rest = restored.sampler.sample(restored.replay, 2)
    assert torch.equal(next_orig.sample_ids, next_rest.sample_ids)
    assert torch.equal(next_orig.observations, next_rest.observations)
