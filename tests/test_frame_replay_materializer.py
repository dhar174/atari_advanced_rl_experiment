"""Contract tests for R12.4 lazy frame-stack materialization, staging, and R08 compatibility."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import torch

from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.actors.collector import ActorStep
from atari_rl.learners.targets import ChronologyBatch, build_recurrent_alignment
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import (
    FrameReplaySpec,
    FrameReplayStore,
    FrameUniformSampler,
    OverwriteRaceError,
    StagingPool,
)


def _raw_frame(val: int, shape: tuple[int, int] = (4, 4)) -> np.ndarray:
    return np.full(shape, val % 256, dtype=np.uint8)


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


def _lstm_state(val: float, layers: int = 1, hidden: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((layers, 1, hidden), val, dtype=torch.float32),
        torch.full((layers, 1, hidden), -val, dtype=torch.float32),
    )


def _make_step(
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
    behavior: dict | None = None,
    layers: int = 1,
    hidden: int = 3,
) -> ActorStep:
    b = boundary if boundary is not None else _boundary()
    return ActorStep(
        actor_id=actor_id,
        episode_id=episode_id,
        step_id=step_id,
        segment_id=segment_id,
        observation_reset=observation_reset,
        observation=obs,
        pre_state=_lstm_state(state_val, layers=layers, hidden=hidden),
        post_state=_lstm_state(state_val + 0.5, layers=layers, hidden=hidden),
        action=action,
        behavior=behavior if behavior is not None else {"source": "greedy", "head": 1, "policy_version": 3, "noise_ref": 42},
        reward=reward,
        terminated=b.terminated,
        truncated=b.truncated,
        next_observation=next_obs,
        terminal_observation=terminal_obs,
        info={},
        autoreset_info={} if b.autoreset else None,
        boundary=b,
    )


def test_exact_frame_stack_reconstruction_zero_and_repeat_first() -> None:
    # Test A: cover episode start, middle, terminal, next episode first, and short episodes.
    for pad_mode in ("zero", "repeat_first"):
        spec = FrameReplaySpec(
            capacity_frames=32, frame_shape=(4, 4), actions=4,
            window=ReplayWindow(burn_in=2, learning=3, horizon=2),
            stack_size=4, stack_pad_mode=pad_mode, stack_boundary="segment",
            boundary_policy="pad_and_mask", cell="LSTM", layers=1, hidden=3,
        )
        replay = FrameReplayStore(spec)
        # Episode 0: length 6 (raw frames 10..15, terminal frame 16)
        for t in range(6):
            is_last = t == 5
            replay.append_tick((_make_step(
                episode_id=0, segment_id=0, step_id=t,
                obs=_raw_frame(10 + t),
                next_obs=_raw_frame(200 if is_last else 11 + t),
                terminal_obs=_raw_frame(16) if is_last else None,
                action=t % 4, reward=float(t + 1),
                observation_reset=(t == 0),
                boundary=_boundary(terminated=True) if is_last else _boundary(),
                state_val=float(100 + t),
            ),))
        # Episode 1: short 1-step episode (raw frame 50, terminal 51, autoreset sentinel 255)
        replay.append_tick((_make_step(
            episode_id=1, segment_id=1, step_id=6,
            obs=_raw_frame(50), next_obs=_raw_frame(255), terminal_obs=_raw_frame(51),
            action=2, reward=9.0, observation_reset=True,
            boundary=_boundary(terminated=True), state_val=200.0,
        ),))

        # Check start at Episode 0 t=0 (left-padded burn-in, obs_valid starts at slot 2).
        ref0 = replay.index.get_plan_for_slot(0).to_ref()  # type: ignore[union-attr]
        batch0 = replay.materializer.materialize([ref0])
        assert batch0.observations.dtype == torch.uint8
        assert tuple(batch0.observations.shape) == (1, 7, 4, 4, 4)
        # Slot 2 is frame 10; slot 3 is frame 11; slot 6 is frame 14.
        fill = 10 if pad_mode == "repeat_first" else 0
        assert [int(batch0.observations[0, 2, c, 0, 0]) for c in range(4)] == [fill, fill, fill, 10]
        assert [int(batch0.observations[0, 3, c, 0, 0]) for c in range(4)] == [fill, fill, 10, 11]
        assert [int(batch0.observations[0, 4, c, 0, 0]) for c in range(4)] == [fill, 10, 11, 12]
        assert [int(batch0.observations[0, 5, c, 0, 0]) for c in range(4)] == [10, 11, 12, 13]
        assert [int(batch0.observations[0, 6, c, 0, 0]) for c in range(4)] == [11, 12, 13, 14]
        assert not (batch0.observations == 200).any()

        # Check start at Episode 0 t=5 (terminal frame 16 must appear, autoreset 200 must NEVER appear).
        ref5 = replay.index.get_plan_for_slot(5).to_ref()  # type: ignore[union-attr]
        batch5 = replay.materializer.materialize([ref5])
        assert [int(batch5.observations[0, 2, c, 0, 0]) for c in range(4)] == [12, 13, 14, 15]
        assert [int(batch5.observations[0, 3, c, 0, 0]) for c in range(4)] == [13, 14, 15, 16]
        assert not (batch5.observations == 200).any()
        assert bool(batch5.terminated[0, 2]) and not bool(batch5.truncated[0, 2])
        assert torch.equal(batch5.pre_state[0], torch.full((1, 1, 3), 103.0))  # state before obs 0 (frame 13)

        # Check short Episode 1 (frame 50 must NEVER leak frames 14/15/16 from Episode 0!).
        ep1_slot = 7  # frames 10..15 (0..5), terminal 16 (6), ep1 frame 50 (7)
        ref_ep1 = replay.index.get_plan_for_slot(ep1_slot).to_ref()  # type: ignore[union-attr]
        batch_ep1 = replay.materializer.materialize([ref_ep1])
        fill1 = 50 if pad_mode == "repeat_first" else 0
        assert [int(batch_ep1.observations[0, 2, c, 0, 0]) for c in range(4)] == [fill1, fill1, fill1, 50]
        assert [int(batch_ep1.observations[0, 3, c, 0, 0]) for c in range(4)] == [fill1, fill1, 50, 51]
        assert not (batch_ep1.observations == 255).any()
        assert bool(batch_ep1.reset[0, 2])
        assert int(batch_ep1.learning_mask.sum()) == 1
        assert float(batch_ep1.rewards[0, 2]) == 9.0
        assert int(batch_ep1.actions[0, 2]) == 2


def test_burn_in_learning_lookahead_masks_and_alignment() -> None:
    # Test B: b=2, u=3, n=2, C=4 -> T_trans=6, T_obs=7.
    spec = FrameReplaySpec(
        capacity_frames=20, frame_shape=(4, 4), actions=4,
        window=ReplayWindow(burn_in=2, learning=3, horizon=2),
        stack_size=4, stack_pad_mode="zero", cell="LSTM", layers=1, hidden=2,
        bootstrap_heads=3,
    )
    replay = FrameReplayStore(spec)
    for t in range(8):
        is_last = t == 7
        replay.append_tick(
            (_make_step(
                step_id=t, obs=_raw_frame(t + 1),
                next_obs=_raw_frame(250 if is_last else t + 2),
                terminal_obs=_raw_frame(99) if is_last else None,
                action=t % 4, reward=float(10 + t),
                observation_reset=(t == 0),
                boundary=_boundary(truncated=True) if is_last else _boundary(),
                state_val=float(t + 1),
                behavior={"source": "eps", "head": t % 3, "policy_version": 50 + t, "noise_ref": 1000 + t},
                layers=1, hidden=2,
            ),),
            bootstrap_masks=np.array([[t % 2 == 0, True, t % 3 == 0]], dtype=bool),
        )

    # Start at t=2 (full burn-in: t=0,1; learning: t=2,3,4; lookahead transition: t=5; obs: t=0..6).
    ref = replay.index.get_plan_for_slot(2).to_ref()  # type: ignore[union-attr]
    batch = replay.materializer.materialize([ref])
    assert batch.observation_valid.tolist() == [[True] * 7]
    assert batch.burn_in.tolist() == [[True, True, False, False, False, False, False]]
    assert batch.burn_in_mask.tolist() == [[True, True, False, False, False, False]]
    assert batch.learning_mask.tolist() == [[False, False, True, True, True, False]]
    assert batch.lookahead_valid.tolist() == [[False, False, False, True, True, True, True]]
    assert batch.reset.tolist() == [[True, False, False, False, False, False, False]]
    assert batch.actions[0].tolist() == [0, 1, 2, 3, 0, 1]
    assert batch.rewards[0].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert int(batch.pre_state_policy_versions[0]) == 50
    assert batch.behavior_noise_refs[0].tolist() == [1000, 1001, 1002, 1003, 1004, 1005]
    assert batch.bootstrap_mask is not None
    assert tuple(batch.bootstrap_mask.shape) == (1, 3, 3)
    assert batch.bootstrap_mask[0, 0].tolist() == [True, True, False]
    assert batch.bootstrap_mask[0, 1].tolist() == [False, True, True]
    assert batch.bootstrap_mask[0, 2].tolist() == [True, True, False]

    # Verify R08 ChronologyBatch.from_replay and build_recurrent_alignment compatibility.
    chrono = ChronologyBatch.from_replay(batch)
    assert chrono.learning_indices.tolist() == [[2, 3, 4]]

    class _ToyStream:
        def initial_state(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
            z = torch.zeros((1, batch_size, 2), dtype=torch.float32)
            return (z, z.clone())

        def __call__(self, observations: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
            mean = observations.float().mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1)
            out = mean.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 4, 5)
            h, c = state
            return out, (h + mean.transpose(0, 1), c)

    alignment = build_recurrent_alignment(
        _ToyStream(), _ToyStream(), chrono, horizon=2,
        online_seed=(batch.pre_state[0].clone(), batch.pre_state[1].clone()),
        target_seed=(batch.pre_state[0].clone(), batch.pre_state[1].clone()),
    )
    assert tuple(alignment.online_learning.shape) == (1, 3, 3, 4, 5)
    assert alignment.bootstrap_indices.tolist() == [[4, 5, 6]]
    assert alignment.bootstrap_valid.tolist() == [[True, True, True]]


class _CounterEnv(gym.Env):
    """Minimal env yielding uint8 frames filled with step counter values."""

    def __init__(self, ep_len: int = 4):
        super().__init__()
        self.observation_space = gym.spaces.Box(0, 255, shape=(1, 4, 4), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(2)
        self._ep_len = ep_len
        self._t = 0
        self._counter = 1

    def _obs(self) -> np.ndarray:
        return np.full((1, 4, 4), self._counter % 256, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._counter += 1
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        self._counter += 1
        terminated = self._t >= self._ep_len
        return self._obs(), 1.0, terminated, False, {}


def test_visual_equivalence_against_live_sb3_and_gymnasium_framestack() -> None:
    # Test E: SB3 VecFrameStack (zero pad) parity across >=2 episodes, including materialized stacks.
    vec = VecFrameStack(DummyVecEnv([lambda: _CounterEnv(ep_len=5)]), n_stack=4, channels_order="first")
    obs = vec.reset()
    replay_sb3 = FrameReplayStore(FrameReplaySpec(
        capacity_frames=32, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=4, stack_pad_mode="zero", stack_boundary="segment",
    ))
    sb3_obs_by_step: dict[int, np.ndarray] = {}
    sb3_term_by_step: dict[int, np.ndarray] = {}
    ep_id = 0
    step_id = 0
    done_prev = True
    for _ in range(11):
        prev_obs = obs[0].copy()
        next_obs, rewards, dones, infos = vec.step([0])
        done = bool(dones[0])
        term_obs = infos[0].get("terminal_observation") if done else None
        sb3_obs_by_step[step_id] = prev_obs
        if term_obs is not None:
            sb3_term_by_step[step_id] = np.asarray(term_obs, dtype=np.uint8).copy()
        replay_sb3.append_tick(
            (_make_step(
                episode_id=ep_id, segment_id=ep_id, step_id=step_id,
                obs=prev_obs, next_obs=next_obs[0], terminal_obs=term_obs,
                reward=float(rewards[0]), observation_reset=(step_id == 0 or done_prev),
                boundary=_boundary(terminated=done),
            ),),
            verify_stack_parity=True,
        )
        done_prev = done
        if done:
            ep_id += 1
        step_id += 1
        obs = next_obs
    assert ep_id >= 2
    assert replay_sb3.valid_start_count > 0
    for pos in range(replay_sb3.valid_start_count):
        ref = replay_sb3[pos]
        batch = replay_sb3.materializer.materialize([ref])
        start_step = int(replay_sb3.store.resolve_frame(ref.start_ref).step_id)
        plan = replay_sb3.index.get_plan_for_slot(ref.start_ref.slot)
        assert plan is not None
        burn_in = replay_sb3.spec.window.burn_in
        pad = burn_in - plan.context
        for k in range(batch.observations.shape[1]):
            if not bool(batch.observation_valid[0, k]):
                continue
            target_step = start_step - burn_in + k
            if plan.has_terminal_obs and k == pad + plan.transition_count:
                assert np.array_equal(batch.observations[0, k].numpy(), sb3_term_by_step[target_step - 1])
            else:
                assert np.array_equal(batch.observations[0, k].numpy(), sb3_obs_by_step[target_step])

    # Gymnasium FrameStackObservation (repeat_first pad) parity across >=2 episodes, including materialized stacks.
    env = gym.wrappers.FrameStackObservation(
        gym.wrappers.TransformObservation(
            _CounterEnv(ep_len=5),
            lambda x: x[0],
            gym.spaces.Box(0, 255, shape=(4, 4), dtype=np.uint8),
        ),
        stack_size=4,
        padding_type="reset",
    )
    g_obs, _ = env.reset()
    replay_gym = FrameReplayStore(FrameReplaySpec(
        capacity_frames=32, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=4, stack_pad_mode="repeat_first", stack_boundary="segment",
    ))
    gym_obs_by_step: dict[int, np.ndarray] = {}
    gym_term_by_step: dict[int, np.ndarray] = {}
    g_ep = 0
    g_done_prev = True
    for t in range(11):
        prev_g = np.asarray(g_obs, dtype=np.uint8).copy()
        next_g, rew, term, trunc, _ = env.step(0)
        done = term or trunc
        next_g_arr = np.asarray(next_g, dtype=np.uint8).copy()
        gym_obs_by_step[t] = prev_g
        if done:
            gym_term_by_step[t] = next_g_arr
        replay_gym.append_tick(
            (_make_step(
                episode_id=g_ep, segment_id=g_ep, step_id=t,
                obs=prev_g, next_obs=next_g_arr,
                terminal_obs=next_g_arr if done else None,
                reward=float(rew), observation_reset=g_done_prev,
                boundary=_boundary(terminated=term, truncated=trunc),
            ),),
            verify_stack_parity=True,
        )
        g_done_prev = done
        if done:
            g_ep += 1
            g_obs, _ = env.reset()
        else:
            g_obs = next_g
    assert g_ep >= 2
    assert replay_gym.valid_start_count > 0
    for pos in range(replay_gym.valid_start_count):
        ref = replay_gym[pos]
        batch = replay_gym.materializer.materialize([ref])
        start_step = int(replay_gym.store.resolve_frame(ref.start_ref).step_id)
        plan = replay_gym.index.get_plan_for_slot(ref.start_ref.slot)
        assert plan is not None
        burn_in = replay_gym.spec.window.burn_in
        pad = burn_in - plan.context
        for k in range(batch.observations.shape[1]):
            if not bool(batch.observation_valid[0, k]):
                continue
            target_step = start_step - burn_in + k
            if plan.has_terminal_obs and k == pad + plan.transition_count:
                assert np.array_equal(batch.observations[0, k].numpy(), gym_term_by_step[target_step - 1])
            else:
                assert np.array_equal(batch.observations[0, k].numpy(), gym_obs_by_step[target_step])


def test_staging_pool_bounds_pin_fallback_and_overwrite_race_retry() -> None:
    # Test H: StagingPool enforces strict max_inflight_batches and graceful CPU pin fallback.
    pool = StagingPool(batch_shape=(2, 4, 4, 4, 4), max_inflight_batches=2, pin_memory=True)
    if not torch.cuda.is_available():
        assert pool.pin_memory_requested is True
        assert pool.pin_memory_active is False

    with pool.lease() as b1:
        with pool.lease() as b2:
            assert pool.inflight_count == 2
            with pytest.raises(RuntimeError, match="exhausted"):
                pool.acquire()
            assert b1.shape == b2.shape == (2, 4, 4, 4, 4)
    assert pool.inflight_count == 0
    bytes_after_warmup = pool.allocated_bytes
    for _ in range(20):
        with pool.lease():
            pass
    assert pool.allocated_bytes == bytes_after_warmup

    # Deterministic overwrite-race injection during materialization.
    injected = {"count": 0}
    spec = FrameReplaySpec(
        capacity_frames=10, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=2, horizon=1),
        stack_size=2, max_inflight_batches=1, max_resample_retries=3,
    )

    def race_hook() -> None:
        if injected["count"] == 0:
            injected["count"] += 1
            # After 9 frames in capacity=10, write_cursor=9; write 2 frames to overwrite slot 0 mid-gather.
            for k in range(2):
                replay.store.append_frame(
                    _raw_frame(222 + k), actor_id=9, episode_id=9 + k, segment_id=9 + k, step_id=0, observation_reset=True,
                )

    replay = FrameReplayStore(spec, before_revalidate=race_hook)
    for t in range(8):
        is_last = t == 7
        replay.append_tick((_make_step(
            step_id=t, obs=_raw_frame(t), next_obs=_raw_frame(t + 1),
            terminal_obs=_raw_frame(t + 1) if is_last else None,
            observation_reset=(t == 0),
            boundary=_boundary(terminated=is_last),
        ),))

    # Direct materialize must fail loudly with OverwriteRaceError and leak zero leases.
    ref0 = replay.index.get_plan_for_slot(0).to_ref()  # type: ignore[union-attr]
    with pytest.raises(OverwriteRaceError):
        replay.materializer.materialize([ref0])
    assert replay.staging_pool.inflight_count == 0

    # Inject permanent race: sampler exhausts retries cleanly with zero leaked leases.
    always_race = FrameReplayStore(
        spec,
        before_revalidate=lambda: replay_perm_overwrite(always_race),
    )

    def replay_perm_overwrite(target: FrameReplayStore) -> None:
        # Advance via FrameReplayStore so index stays consistent and every retry hits gather/revalidation race.
        nonlocal perm_calls
        perm_calls += 1
        actor = 100 + perm_calls * target.capacity_frames
        for k in range(target.capacity_frames):
            ep = 5000 + perm_calls * 100 + k
            target.append_tick((_make_step(
                actor_id=actor + k, episode_id=ep, segment_id=ep, step_id=0,
                obs=_raw_frame(250), next_obs=_raw_frame(251), terminal_obs=_raw_frame(251),
                observation_reset=True, boundary=_boundary(terminated=True),
            ),))

    perm_calls = 0
    always_race = FrameReplayStore(
        spec,
        before_revalidate=lambda: replay_perm_overwrite(always_race),
    )
    for t in range(5):
        always_race.append_tick((_make_step(
            step_id=t, obs=_raw_frame(t), next_obs=_raw_frame(t + 1),
            observation_reset=(t == 0),
        ),))
    sampler = FrameUniformSampler(seed=7)
    gen_before = sampler.state_dict()["generator"].clone()
    with pytest.raises(OverwriteRaceError, match="exhausted"):
        sampler.sample(always_race, 1)
    assert perm_calls == always_race.spec.max_resample_retries + 1
    assert always_race.staging_pool.inflight_count == 0
    assert torch.equal(sampler.state_dict()["generator"], gen_before)

    # Double-release and foreign tensor rejection on StagingPool.
    buf = pool.acquire()
    pool.release(buf)
    with pytest.raises(RuntimeError, match="already-released"):
        pool.release(buf)
    with pytest.raises(RuntimeError, match="unknown"):
        pool.release(torch.empty_like(buf))

    # Post-gather validation failure with own_observations=False must NOT leak a lease.
    spec_l = FrameReplaySpec(
        capacity_frames=8, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1),
        stack_size=1, max_inflight_batches=1,
    )
    rep_l = FrameReplayStore(spec_l)
    rep_l.append_tick((_make_step(
        step_id=0, obs=_raw_frame(1), next_obs=_raw_frame(2), terminal_obs=_raw_frame(2),
        observation_reset=True, boundary=_boundary(terminated=True),
    ),))
    r_valid = rep_l[0]
    with pytest.raises(ValueError, match="finite and positive"):
        rep_l.materializer.materialize([r_valid], sampling_probabilities=[0.0], own_observations=False)
    assert rep_l.staging_pool.inflight_count == 0

    # Transient 1-shot race via sampler.sample() must succeed cleanly on retry.
    shot = {"done": False}

    def one_shot_race() -> None:
        if not shot["done"]:
            shot["done"] = True
            t_race.store.append_frame(
                _raw_frame(222), actor_id=99, episode_id=99, segment_id=99, step_id=0, observation_reset=True,
            )

    t_race = FrameReplayStore(
        FrameReplaySpec(
            capacity_frames=6, frame_shape=(4, 4), actions=2,
            window=ReplayWindow(burn_in=0, learning=1, horizon=1),
            stack_size=1, max_inflight_batches=1, max_resample_retries=3,
        ),
        before_revalidate=one_shot_race,
    )
    # 5 frames inserted -> write_cursor=5 (empty); overwrite slot 0 on second append inside hook.
    for t in range(4):
        is_last = t == 3
        t_race.append_tick((_make_step(
            step_id=t, obs=_raw_frame(t), next_obs=_raw_frame(t + 1),
            terminal_obs=_raw_frame(t + 1) if is_last else None,
            observation_reset=(t == 0), boundary=_boundary(terminated=is_last),
        ),))
    batch_ok = FrameUniformSampler(seed=3).sample(t_race, 1)
    assert batch_ok.observations.dtype == torch.uint8
    assert t_race.staging_pool.inflight_count == 0
    assert shot["done"] is True


def test_mixed_boundaries_life_loss_episode_stack_and_exclude_incomplete() -> None:
    # Test D: life_lost with terminal_obs + follow-on segment under both stack_boundary modes.
    for stack_boundary in ("segment", "episode"):
        replay = FrameReplayStore(FrameReplaySpec(
            capacity_frames=20, frame_shape=(4, 4), actions=2,
            window=ReplayWindow(burn_in=1, learning=2, horizon=1),
            stack_size=3, stack_pad_mode="zero", stack_boundary=stack_boundary,
            boundary_policy="pad_and_mask", cell="LSTM", layers=1, hidden=2,
        ))
        # Segment 0: step 0 (open) -> step 1 (life_lost, terminal_obs=12, autoreset sentinel=255)
        replay.append_tick((_make_step(
            episode_id=0, segment_id=0, step_id=0,
            obs=_raw_frame(10), next_obs=_raw_frame(11), observation_reset=True,
            boundary=_boundary(), state_val=1.0, layers=1, hidden=2,
        ),))
        replay.append_tick((_make_step(
            episode_id=0, segment_id=0, step_id=1,
            obs=_raw_frame(11), next_obs=_raw_frame(255), terminal_obs=_raw_frame(12),
            observation_reset=False, boundary=_boundary(life_lost=True),
            state_val=2.0, layers=1, hidden=2,
        ),))
        # Segment 1 (same episode_id=0!): step 2 (open) -> step 3 (truncated, terminal_obs=None, sentinel=254)
        replay.append_tick((_make_step(
            episode_id=0, segment_id=1, step_id=2,
            obs=_raw_frame(20), next_obs=_raw_frame(21), observation_reset=True,
            boundary=_boundary(), state_val=3.0, layers=1, hidden=2,
        ),))
        replay.append_tick((_make_step(
            episode_id=0, segment_id=1, step_id=3,
            obs=_raw_frame(21), next_obs=_raw_frame(254), terminal_obs=None,
            observation_reset=False, boundary=_boundary(truncated=True),
            state_val=4.0, layers=1, hidden=2,
        ),))

        # Segment 0 life-loss start MUST remain valid with terminal_obs=12 (never orphaned by segment 1!).
        plan0 = replay.index.get_plan_for_slot(0)
        assert plan0 is not None and plan0.has_terminal_obs is True
        b0 = replay.materializer.materialize([plan0.to_ref()])
        assert bool(b0.life_lost[0, 2]) and not bool(b0.terminated[0, 2]) and not bool(b0.episode_reset[0, 2])
        assert int(b0.observations[0, 3, -1, 0, 0]) == 12
        assert not (b0.observations == 255).any()

        # Segment 1 truncated start (terminal_obs=None): sentinel 254 must never appear!
        plan1 = replay.index.get_plan_for_slot(3)
        assert plan1 is not None and plan1.has_terminal_obs is False
        b1 = replay.materializer.materialize([plan1.to_ref()])
        assert bool(b1.truncated[0, 2]) and bool(b1.episode_reset[0, 2]) and not bool(b1.terminated[0, 2])
        assert not bool(b1.observation_valid[0, 3])
        assert not (b1.observations == 254).any()
        assert bool(b1.reset[0, 1])
        # Stack at seg1 first obs: zero-padded in segment mode, carries frame 11 in episode mode.
        expected_prev = 0 if stack_boundary == "segment" else 11
        assert int(b1.observations[0, 1, -2, 0, 0]) == expected_prev

    # Verify exclude_incomplete materializes only complete windows.
    ex = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=2, boundary_policy="exclude_incomplete",
    ))
    for t in range(4):
        last = t == 3
        ex.append_tick((_make_step(
            step_id=t, obs=_raw_frame(t + 1), next_obs=_raw_frame(200 if last else t + 2),
            terminal_obs=_raw_frame(99) if last else None,
            observation_reset=(t == 0), boundary=_boundary(truncated=last),
        ),))
    assert ex.valid_start_count == 2  # t=1 (b=1, learn=2) and t=2 (b=1, learn=2, term=99)
    b_ex = ex.materializer.materialize([ex[0]])
    assert bool(b_ex.observation_valid.all()) and bool(b_ex.transition_valid.all())


def test_frame_replay_batch_validate_catches_corrupted_masks_and_append_tick_atomicity() -> None:
    from dataclasses import replace

    replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=2, cell="LSTM", layers=1, hidden=2, bootstrap_heads=2,
    ))
    for t in range(4):
        last = t == 3
        replay.append_tick(
            (_make_step(
                actor_id=0, episode_id=0, segment_id=0, step_id=t,
                obs=_raw_frame(t + 1), next_obs=_raw_frame(200 if last else t + 2),
                terminal_obs=_raw_frame(50) if last else None,
                observation_reset=(t == 0), boundary=_boundary(terminated=last),
                state_val=float(t + 1), layers=1, hidden=2,
            ),),
            bootstrap_masks=np.array([[True, False]], dtype=bool),
        )
    batch = replay.materializer.materialize([replay[0]])
    assert batch.behavior_noise_refs.shape == (1, 3)

    bad_burn = batch.burn_in.clone()
    bad_burn[0, 1] = True
    with pytest.raises(ValueError, match="burn-in"):
        replace(batch, burn_in=bad_burn).validate()

    bad_look = batch.lookahead_valid.clone()
    bad_look[0, 0] = True
    with pytest.raises(ValueError, match="lookahead"):
        replace(batch, lookahead_valid=bad_look).validate()

    bad_reset = batch.reset.clone()
    bad_reset[0, 2] = True
    with pytest.raises(ValueError, match="reset"):
        replace(batch, reset=bad_reset).validate()

    # Verify bootstrap_mask outside learning_mask fails on a padded short-episode batch.
    short_rep = FrameReplayStore(FrameReplaySpec(
        capacity_frames=8, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=2, cell="LSTM", layers=1, hidden=2, bootstrap_heads=2,
    ))
    short_rep.append_tick(
        (_make_step(
            actor_id=0, episode_id=0, segment_id=0, step_id=0,
            obs=_raw_frame(1), next_obs=_raw_frame(200), terminal_obs=_raw_frame(50),
            observation_reset=True, boundary=_boundary(terminated=True),
            state_val=1.0, layers=1, hidden=2,
        ),),
        bootstrap_masks=np.array([[True, False]], dtype=bool),
    )
    short_batch = short_rep.materializer.materialize([short_rep[0]])
    assert not bool(short_batch.learning_mask[0, 2])
    bad_bmask = short_batch.bootstrap_mask.clone()  # type: ignore[union-attr]
    bad_bmask[0, 1, 0] = True
    with pytest.raises(ValueError, match="bootstrap_mask"):
        replace(short_batch, bootstrap_mask=bad_bmask).validate()

    bad_noise = batch.behavior_noise_refs.clone()
    bad_noise[0, 0] = -2
    with pytest.raises(ValueError, match="behavior_noise_refs"):
        replace(batch, behavior_noise_refs=bad_noise).validate()

    # Multi-lane append_tick atomicity: lane 1 fails -> lane 0 must NOT commit.
    multi = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=1, horizon=1), stack_size=1,
    ))
    with pytest.raises(ValueError, match="action"):
        multi.append_tick((
            _make_step(actor_id=0, episode_id=0, segment_id=0, step_id=0,
                       obs=_raw_frame(1), next_obs=_raw_frame(2), observation_reset=True, action=0),
            _make_step(actor_id=1, episode_id=1, segment_id=1, step_id=0,
                       obs=_raw_frame(3), next_obs=_raw_frame(4), observation_reset=True, action=99),
        ))
    assert multi.store.total_inserted == 0
    assert multi.store.total_transitions == 0
    assert multi.valid_start_count == 0

    # Single step bad reward must leave zero orphan frames.
    with pytest.raises(ValueError, match="reward"):
        multi.append_tick((_make_step(
            actor_id=0, episode_id=0, segment_id=0, step_id=0,
            obs=_raw_frame(1), next_obs=_raw_frame(2), observation_reset=True, reward=float("nan"),
        ),))
    assert multi.store.total_inserted == 0

    # First step for a new lane with observation_reset=False must fail loudly.
    with pytest.raises(ValueError, match="observation_reset=True"):
        multi.append_tick((_make_step(
            actor_id=5, episode_id=5, segment_id=5, step_id=0,
            obs=_raw_frame(1), next_obs=_raw_frame(2), observation_reset=False,
        ),))
    assert multi.store.total_inserted == 0

    # Explicit reset mid-segment (extra_resets > 0) flushes prior lane frontier cleanly.
    fl = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=0, learning=2, horizon=2), stack_size=1,
    ))
    fl.append_tick((_make_step(
        actor_id=0, episode_id=0, segment_id=0, step_id=0,
        obs=_raw_frame(1), next_obs=_raw_frame(2), observation_reset=True,
    ),))
    assert fl.valid_start_count == 0
    fl.append_tick((_make_step(
        actor_id=0, episode_id=1, segment_id=1, step_id=1,
        obs=_raw_frame(10), next_obs=_raw_frame(11), observation_reset=True,
    ),))
    assert fl.valid_start_count == 1


def test_patterned_spatial_frames_and_materialize_parity() -> None:
    def pat(t: int) -> np.ndarray:
        grid = np.arange(16, dtype=np.int32).reshape(4, 4)
        return ((grid + t * 13) % 256).astype(np.uint8)

    replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=16, frame_shape=(4, 4), actions=2,
        window=ReplayWindow(burn_in=1, learning=2, horizon=1),
        stack_size=4, stack_pad_mode="zero",
    ))
    for t in range(5):
        last = t == 4
        replay.append_tick((_make_step(
            step_id=t, obs=pat(t), next_obs=pat(200 if last else t + 1),
            terminal_obs=pat(99) if last else None,
            observation_reset=(t == 0), boundary=_boundary(terminated=last),
        ),))
    batch = replay.materializer.materialize([replay[1]])
    assert np.array_equal(batch.observations[0, 0, -1].numpy(), pat(0))
    assert np.array_equal(batch.observations[0, 1, -1].numpy(), pat(1))
    assert np.array_equal(batch.observations[0, 1, -2].numpy(), pat(0))
    assert np.array_equal(batch.observations[0, 2, -1].numpy(), pat(2))
    assert np.array_equal(batch.observations[0, 3, -1].numpy(), pat(3))
