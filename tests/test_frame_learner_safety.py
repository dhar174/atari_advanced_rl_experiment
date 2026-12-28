"""Learner-facing replay controls for membership, recovery, and bounded sampling."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from atari_rl.actors import BehaviorChoice, RecurrentActorSession, select_behavior
from atari_rl.adapters.native_boundaries import NativeBoundaryEnv
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.learners.recurrent_learner import RecurrentLearner, Schedule
from atari_rl.models.state import state_parts
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.replay import FrameReplaySpec, FrameReplayStore, FrameUniformSampler, OverwriteRaceError
from atari_rl.replay_windows import ReplayWindowAssembler
from test_frame_replay_contracts import _TinyPixelEnv, _TinyRecurrentModel, _boundary, _frame, _step


def build(heads=None):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(112)
        model = _TinyRecurrentModel("GRU")
        model.head = torch.nn.Linear(4, 4 * 2)

    def masked_loss(online, batch, target):
        mask = batch.bootstrap_mask[:, 0]
        assert mask.any(dim=1).all()
        # Re-evaluate each chosen action under all four independent heads.
        scores, _ = online(batch.observations[:, :1, -1], batch.pre_state)
        actions = batch.actions[:, :1, None].expand(-1, 4, 1)
        chosen = scores.reshape(-1, 4, 2).gather(2, actions).squeeze(-1)
        return (chosen - target).square()[mask].mean()

    return RecurrentLearner(
        model_spec={"cell": "GRU"}, config={"heads": heads},
        online=model, target=deepcopy(model), optimizer=torch.optim.Adam(model.parameters()),
        replay=FrameReplayStore(FrameReplaySpec(
            capacity_frames=32, frame_shape=(4, 4), stack_size=2, actions=2,
            cell="GRU", hidden=4, window=ReplayWindow(0, 1, 1), bootstrap_heads=heads,
        )),
        sampler=FrameUniformSampler(23), schedule=Schedule(2, 1), batch_size=2,
        evaluator=lambda *_: 0., targets=lambda _, batch: batch.rewards[:, :1] + 10,
        loss=masked_loss,
    )


@contextmanager
def actors(learner, episode):
    vec = DummyVecEnv([lambda: NativeBoundaryEnv(_TinyPixelEnv(), life_loss_segments=False,
                                               lives_reader=lambda _: 1) for _ in range(2)])
    rng = np.random.default_rng(5)

    def forward(obs, state):
        values, post = learner.online(obs.unsqueeze(1), state)
        return values.reshape(-1, 4, 2, 1), post

    actor = RecurrentActorSession(SB3VecEnvAdapter(vec, require_native_boundaries=True), (7, 3),
                                  initial_state=learner.online.initial_state,
                                  forward=forward, starting_episode=episode)
    try:
        actor.reset(seed=1)
        choices = (BehaviorChoice("greedy", head=3, policy_version=42),) * 2
        yield actor, lambda scores: select_behavior(scores, choices, rng=rng)
    finally:
        vec.close()


def test_missing_membership_rejected_before_stepping():
    learner = build(4)
    with actors(learner, 0) as args, pytest.raises(ValueError, match="bootstrap"):
        learner.attach_actor_collection(*args)
    assert learner.counters.real_agent_decisions == 0


def test_fresh_episode_reuses_ids_without_linking_old_history():
    learner = build()
    with actors(learner, 4) as args:
        learner.attach_actor_collection(*args)
        learner.collect(2)
    restored = RecurrentLearner.load_state_dict(learner.state_dict(), build=build)
    old = restored.replay[0]
    original = restored.replay.materializer.materialize([old])
    with actors(restored, 4) as args, pytest.raises(ValueError, match="actor_ids"):
        restored.attach_actor_collection(*args)
    with actors(restored, 5) as args:
        restored.attach_actor_collection(*args)
        assert restored.collect(1) == 2
    assert torch.equal(restored.replay.materializer.materialize([old]).observations, original.observations)
    batch = restored.sampler.sample(restored.replay, len(restored.replay))
    new = [i for i, s in enumerate(batch.sequences) if s.episode_id == 5]
    assert len(new) == 2 and all(batch.sequences[i].start_step_id == 0 for i in new)
    assert batch.reset[new, 0].all() and not batch.observations[new, 0, 0].any()
    assert not batch.pre_state[:, new].any()
    restored.replay.validate_history(restored.counters)


def membership(records):
    return np.asarray([[j == (s.actor_id + s.episode_id) % 3 for j in range(4)] for s in records])


def test_learner_preserves_membership_into_loss_and_after_restart():
    learner = build(4)
    with actors(learner, 0) as args:
        learner.attach_actor_collection(*args, bootstrap_membership=membership)
        learner.collect(1)
    batch = learner.sample_batch()
    before = learner.online.head.bias.detach().clone()
    assert np.isfinite(learner.update(batch))
    changed = (learner.online.head.bias != before).reshape(4, 2).any(dim=1)
    assert changed.tolist() == [True, True, False, False]
    restored = RecurrentLearner.load_state_dict(learner.state_dict(), build=lambda: build(4))
    with actors(restored, 1) as args:
        restored.attach_actor_collection(*args, bootstrap_membership=membership)
        restored.collect(1)
    all_rows = restored.sampler.sample(restored.replay, 4)
    assert all(s.behavior[0].head == 3 for s in all_rows.sequences)
    assert np.array_equal(all_rows.bootstrap_mask[:, 0].numpy(), membership(all_rows.sequences))
    assert np.isfinite(restored.update(restored.sample_batch()))
    restored.replay.validate_history(restored.counters)


def test_restore_rejects_missing_or_regressed_actor_namespace():
    learner = build()
    with actors(learner, 4) as args:
        learner.attach_actor_collection(*args)
        learner.collect(1)
    replay = learner.replay
    old = replay[0]
    for remove in (False, True):
        saved = replay.state_dict()
        if remove:
            saved["lanes"].pop()
        else:
            saved["lanes"][0]["last_episode_id"] = 1
        with pytest.raises(ValueError, match="lane"):
            replay.load_state_dict(saved)
        assert replay.index.validate_start(old).to_ref() == old


def test_sample_bound_and_ownership_cost():
    r = FrameReplayStore(FrameReplaySpec(
        capacity_frames=12, frame_shape=(4, 4), stack_size=2, actions=2,
        window=ReplayWindow(0, 1, 1), max_batch_size=2,
    ))
    for i in range(3):
        r.append_tick([_step(actor_id=i, episode_id=0, segment_id=0, step_id=0,
                             obs=_frame(i), next_obs=_frame(i + 1), observation_reset=True)])
    sampler = FrameUniformSampler(4)
    with pytest.raises(ValueError, match="max_batch_size"):
        sampler.sample(r, 3)
    with pytest.raises(ValueError, match="max_batch_size"):
        r.materializer.materialize([r[i] for i in range(3)])
    with pytest.raises(ValueError, match="max_batch_size"):
        r.staging_pool.acquire((3, 2, 2, 4, 4))
    assert r.staging_pool.allocated_bytes == 0
    batch = sampler.sample(r, 2)
    report = r.memory_report()
    assert report.max_batch_size == 2
    assert report.owned_observation_bytes == batch.observations.numel()
    assert report.assembly_scratch_bytes == 2 * 2 * 2 * (np.dtype(np.intp).itemsize + 1)
    assert report.staging_capacity_bytes == report.owned_observation_bytes * 2
    assert report.sampler_permutation_bytes == 3 * 8
    assert r.storage_report()["owned_observation_bytes"] == report.owned_observation_bytes
    assert report.sample_metadata_bytes == sum(
        v.numel() * v.element_size() for k, v in vars(batch).items()
        if isinstance(v, torch.Tensor) and k != "observations"
    )
    with sampler.sample_staged(r, 2) as staged:
        assert batch.observations.data_ptr() != staged.observations.data_ptr()


@pytest.mark.parametrize("invalid", [None, np.ones((2, 4)), np.ones((1, 4), dtype=bool)])
def test_invalid_provider_output_does_not_publish(invalid):
    learner = build(4)
    with actors(learner, 0) as args:
        learner.attach_actor_collection(*args, bootstrap_membership=lambda _: invalid)
        with pytest.raises(ValueError, match="bootstrap_masks"):
            learner.collect(1)
    assert learner.counters.real_agent_decisions == learner.replay.store.total_inserted == 0


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_four_channel_rows_match_r07_across_mixed_lanes_and_wrap(cell):
    window = ReplayWindow(1, 2, 2)
    ids = (7, 3)
    oracle = ReplayWindowAssembler(window, ids)
    r = FrameReplayStore(FrameReplaySpec(
        capacity_frames=24, frame_shape=(4, 4), actions=2, stack_size=4, cell=cell,
        hidden=4, window=window, start_stride=window.learning,
    ))
    expected = {}
    episodes = [0, 0]
    segments = [0, 0]
    stacks = [np.stack([_frame(0)] * 3 + [_frame(value)]) for value in (1, 100)]
    compared = set()

    def compare(rows):
        for row in rows:
            expected[row.actor_id, row.start_step_id] = row
        if not len(r):
            return
        batch = r.materializer.materialize([r[i] for i in range(len(r))])
        for i, meta in enumerate(batch.sequences):
            key = meta.actor_id, meta.start_step_id
            row = expected[key]
            compared.add(key)
            assert (meta.episode_id, meta.segment_id, meta.behavior) == (
                row.episode_id, row.segment_id, row.behavior,
            )
            for field in (
                "observations", "actions", "rewards", "transition_valid", "observation_valid",
                "learning_mask", "lookahead_valid", "burn_in", "reset", "terminated", "truncated",
                "life_lost", "segment_end", "episode_reset", "autoreset",
            ):
                assert torch.equal(getattr(batch, field)[i], getattr(row, field)), (key, field)
            for part, want in zip(state_parts(batch.pre_state), state_parts(row.pre_state), strict=True):
                assert torch.equal(part[:, i:i + 1], want)

    for t in range(36):
        tick = []
        for lane, actor_id in enumerate(ids):
            length = (5, 7)[lane]
            end = (t + 1) % length == 0
            boundary = _boundary(
                life_lost=end and lane == 0 and segments[lane] % 2 == 0,
                terminated=end and lane == 0 and segments[lane] % 2 == 1,
                truncated=end and lane == 1,
            )
            pixels = _frame((2, 101)[lane] + t)
            shifted = np.concatenate((stacks[lane][1:], pixels[None]))
            successor = np.stack([_frame(0)] * 3 + [pixels]) if end else shifted
            step = _step(
                actor_id=actor_id, episode_id=episodes[lane], segment_id=segments[lane], step_id=t,
                obs=stacks[lane], next_obs=successor, observation_reset=t % length == 0,
                terminal_obs=shifted if end else None, boundary=boundary, reward=t + lane,
                action=(t + lane) % 2, state_val=100 * lane + t, policy_version=t,
            )
            if cell == "GRU":
                step = replace(step, pre_state=step.pre_state[0], post_state=step.post_state[0])
            tick.append(step)
            episodes[lane] += int(boundary.episode_reset)
            segments[lane] += int(boundary.segment_end)
            stacks[lane] = successor
        r.append_tick(tick, verify_stack_parity=True)
        compare(oracle.append_tick(tick))
    r.drain()
    compare(oracle.drain())
    assert r.store.total_evicted > 2 * r.capacity_frames
    assert compared == set(expected)


def test_restore_during_gather_rejects_batch_even_for_same_history():
    spec = FrameReplaySpec(capacity_frames=6, frame_shape=(4, 4), actions=2,
                           window=ReplayWindow(0, 1, 1), stack_size=1)

    def restore():
        r.load_state_dict(saved)

    r = FrameReplayStore(spec, before_revalidate=restore)
    r.append_tick([_step(actor_id=0, episode_id=0, segment_id=0, step_id=0,
                         observation_reset=True, obs=_frame(1), next_obs=_frame(2))])
    saved = r.state_dict()
    old = r[0]
    with pytest.raises(OverwriteRaceError, match="restored"):
        r.materializer.materialize([old])
    assert r.staging_pool.inflight_count == 0
    assert r.index.validate_start(old).to_ref() == old


def test_restarting_actor_flushes_saved_tail_exactly_once_after_validation():
    replay = FrameReplayStore(FrameReplaySpec(
        capacity_frames=16, frame_shape=(4, 4), actions=2, window=ReplayWindow(1, 2, 2), stack_size=2,
    ))

    def record(episode):
        return _step(actor_id=4, episode_id=episode, segment_id=0, step_id=0, observation_reset=True,
                     obs=_frame(10 * episode), next_obs=_frame(10 * episode + 1))

    replay.append_tick([record(1)])
    replay.load_state_dict(replay.state_dict())
    with pytest.raises(ValueError, match="action"):
        replay.append_tick([replace(record(2), action=9)], new_session=True)
    assert len(replay) == replay.index.published_starts == 0
    assert replay.append_tick([record(2)], new_session=True) == 1
    assert replay.drain() == 1 and replay.drain() == 0
    batch = replay.materializer.materialize([replay[0], replay[1]])
    assert batch.observations[:, 1:3, :, 0, 0].tolist() == [[[0, 10], [10, 11]], [[0, 20], [20, 21]]]
    assert replay.index.published_starts == replay.store.total_transitions == 2
