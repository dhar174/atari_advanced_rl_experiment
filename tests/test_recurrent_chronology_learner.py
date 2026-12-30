"""Native actor-to-learner chronology contracts for the R08 diagnostic path."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch import nn

from atari_rl.actors import RecurrentActorSession
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.learners import RecurrentLearner
from atari_rl.learners.recurrent_learner import Schedule
from atari_rl.learners.replay_history import PreparedRecurrentBatch, RetainedHistory
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.recurrent_replay_store import RecurrentReplaySpec, RecurrentReplayStore, RecurrentUniformSampler
from recurrent_smoke import assert_equal
from test_native_env_boundaries import ScriptedEnv, wrap


class CountingEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (1,), dtype=np.uint8)
    action_space = gym.spaces.Discrete(5)

    def __init__(self, start=1, *, overrides=None, timeout=None):
        self.start, self.overrides, self.timeout = start, overrides or {}, timeout
        self.resets = 0
        self.lives = 3

    def frame(self, decision):
        return np.array([self.overrides.get(decision, self.start + 20 * (self.resets - 1) + decision)],
                        dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.decision = 0
        return self.frame(0), {}

    def step(self, action):
        self.decision += 1
        done = self.timeout is not None and self.decision == self.timeout
        return self.frame(self.decision), 1.0, False, done, {}


class SpyAccumulator(nn.Module):
    """Hand-computable streams; the two LSTM components have distinct updates."""

    def __init__(self, cell, scale, start):
        super().__init__()
        self.cell = cell
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.start = nn.Parameter(torch.tensor(float(start)))
        self.burn_only = nn.Parameter(torch.tensor(0.25))
        self.child = nn.Identity()
        offsets = (torch.arange(3)[:, None, None] * 100
                   + torch.arange(5)[None, :, None] * 10 + torch.arange(7)[None, None, :])
        self.register_buffer("offsets", offsets)
        self.visits = []

    def initial_state(self, batch_size):
        hidden = self.start.expand(1, batch_size, 1).clone()
        return (hidden, hidden * 2) if self.cell == "LSTM" else hidden

    def forward(self, observations, state):
        if observations.ndim == 2:  # Actor interface, before the time axis is added.
            observations = observations.unsqueeze(1)
        inputs = observations[:, 0, 0].float().reshape(1, -1, 1)
        hidden = state[0] if self.cell == "LSTM" else state
        cell = state[1] if self.cell == "LSTM" else None
        for lane, value in enumerate(inputs.flatten().tolist()):
            self.visits.append((value, float(hidden[0, lane, 0].detach()),
                                float(cell[0, lane, 0].detach()) if cell is not None else None,
                                torch.is_grad_enabled(), self.training))
        next_hidden = hidden + self.scale * inputs
        if self.training and not torch.is_grad_enabled():
            next_hidden = next_hidden + self.burn_only
        if cell is not None:
            next_cell = cell + (self.scale + 1) * inputs
            values = next_hidden + next_cell
            post = next_hidden, next_cell
        else:
            values, post = next_hidden, next_hidden
        return values[0, :, 0, None, None, None, None] + self.offsets, post


class CaptureObjective:
    def __init__(self):
        self.records = []

    def __call__(self, prepared, alignment):
        self.records.append({
            "online": alignment.online_outputs.detach().clone(),
            "target": alignment.target_outputs.detach().clone(),
            "learning": alignment.online_learning.detach().clone(),
            "online_bootstrap": alignment.online_bootstrap.detach().clone(),
            "target_bootstrap": alignment.target_bootstrap.detach().clone(),
            "learning_indices": alignment.learning_indices.clone(),
            "bootstrap_indices": alignment.bootstrap_indices.clone(),
            "bootstrap_valid": alignment.bootstrap_valid.clone(),
            "learning_grad": alignment.online_learning.requires_grad,
            "bootstrap_grad": (alignment.online_bootstrap.requires_grad, alignment.target_bootstrap.requires_grad),
        })
        valid = alignment.learning_indices >= 0
        return (alignment.online_learning[valid] - 0.5).square().mean()


def build(cell="GRU", *, window=ReplayWindow(2, 4, 2), batch_size=2, capacity=12, objective=None):
    online, target = SpyAccumulator(cell, 2, 1), SpyAccumulator(cell, 5, -3)
    if objective is None:
        objective = CaptureObjective()
    return RecurrentLearner(
        model_spec={"model": "chronology-spy", "cell": cell}, config={"window": asdict(window)},
        online=online, target=target, optimizer=torch.optim.Adam(online.parameters(), lr=0.01),
        replay=RecurrentReplayStore(RecurrentReplaySpec(
            capacity=capacity, window=window, observation_shape=(1,), observation_dtype="uint8",
            actions=5, cell=cell, layers=1, hidden=1,
        )), sampler=RecurrentUniformSampler(37), batch_size=batch_size, schedule=Schedule(1, 1),
        evaluator=lambda _model, count: float(count), chronology_objective=objective,
    )


def attach(learner, *envs):
    vector = DummyVecEnv([lambda env=env: wrap(env) for env in envs])
    try:
        actor = RecurrentActorSession(SB3VecEnvAdapter(vector, require_native_boundaries=True),
                                      tuple(range(len(envs))), initial_state=learner.online.initial_state,
                                      forward=learner.online)
        actor.reset(seed=9)
        learner.attach_actor_collection(
            actor, lambda _scores: (np.zeros(len(envs), dtype=np.int64), ({},) * len(envs)),
        )
    except BaseException:
        vector.close()
        raise
    return vector


def reference(prepared, cell, *, scale, start, online):
    batch = prepared.chronology
    expected = torch.zeros((*batch.observation_valid.shape, 3, 5, 7))
    pre = {}
    offsets = (torch.arange(3)[:, None, None] * 100
               + torch.arange(5)[None, :, None] * 10 + torch.arange(7)[None, None, :])
    for lane in range(len(prepared.raw.sequences)):
        hidden, cell_value = float(start), float(start * 2)
        for time in range(batch.observation_valid.shape[1]):
            if not batch.observation_valid[lane, time]:
                continue
            if batch.reset[lane, time]:
                hidden, cell_value = float(start), float(start * 2)
            obs = float(batch.observations[lane, time, 0])
            pre[lane, time] = (obs, hidden, cell_value if cell == "LSTM" else None)
            hidden += scale * obs
            if online and batch.burn_in[lane, time]:
                hidden += 0.25
            if cell == "LSTM":
                cell_value += (scale + 1) * obs
            expected[lane, time] = hidden + (cell_value if cell == "LSTM" else 0) + offsets
    return expected, pre


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_native_update_recovers_independent_history_and_gradients(cell):
    learner = build(cell)
    vector = attach(learner, CountingEnv())
    try:
        assert learner.collect(9) == 9
        assert learner.can_update()
        batch = learner.sample_batch()
        assert isinstance(batch, PreparedRecurrentBatch)
        assert {meta.sequence_id for meta in batch.raw.sequences} == {0, 1}
        assert {meta.sequence_id: length for meta, length in zip(batch.raw.sequences, batch.prefix_lengths)} == {0: 0, 1: 2}
        assert batch.extension == 2 and batch.chronology.observations.shape == (2, 10, 1)
        assert batch.bootstrap_candidates.shape == (2, 4)
        # The scripted environment emits these frames in this order, independently
        # of the chronology reconstruction and the additive reference below.
        event_log = {0: [1, 2, 3, 4, 5, 6], 1: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
        for lane, meta in enumerate(batch.raw.sequences):
            valid = batch.chronology.observation_valid[lane]
            frames = batch.chronology.observations[lane, valid, 0].tolist()
            resets = batch.chronology.reset[lane, valid].tolist()
            assert frames == event_log[meta.sequence_id]
            assert resets == [True] + [False] * (len(event_log[meta.sequence_id]) - 1)
            assert not batch.chronology.reset[lane, ~valid].any()
        # The actor's saved carry is not a learner-history seed.
        parts = batch.raw.pre_state if cell == "LSTM" else (batch.raw.pre_state,)
        for part in parts:
            part.fill_(999)
        expected_online, online_pre = reference(batch, cell, scale=2, start=1, online=True)
        expected_target, target_pre = reference(batch, cell, scale=5, start=-3, online=False)
        learner.online.visits.clear()
        learner.target.visits.clear()
        learner.online.eval()
        learner.online.child.train()
        learner.target.train()
        learner.target.child.eval()
        before_modes = ([m.training for m in learner.online.modules()], [m.training for m in learner.target.modules()])
        before_online = deepcopy(learner.online.state_dict())
        before_target = deepcopy(learner.target.state_dict())
        assert learner.update(batch) > 0
        captured = learner.chronology_objective.records[-1]
        torch.testing.assert_close(captured["online"], expected_online, rtol=0, atol=0)
        torch.testing.assert_close(captured["target"], expected_target, rtol=0, atol=0)
        assert captured["learning"].shape == (2, 4, 3, 5, 7)
        assert captured["learning_indices"].tolist() == [[4, 5, 6, 7], [4, 5, 6, 7]]
        assert captured["bootstrap_indices"].tolist() == [[6, 7, 8, 9], [6, 7, 8, 9]]
        for lane, meta in enumerate(batch.raw.sequences):
            first = int(batch.raw.observation_valid[lane].nonzero(as_tuple=True)[0][0])
            logical = [meta.start_step_id + t - batch.extension - first
                       for t in captured["learning_indices"][lane].tolist()]
            assert logical == ([0, 1, 2, 3] if meta.sequence_id == 0 else [4, 5, 6, 7])
        if cell == "GRU":
            lane = next(i for i, meta in enumerate(batch.raw.sequences) if meta.sequence_id == 0)
            assert captured["online_bootstrap"][lane, 0, 0, 0, 0] == 13
            assert captured["target_bootstrap"][lane, 0, 0, 0, 0] == 27
        assert captured["learning_grad"] and captured["bootstrap_grad"] == (False, False)
        assert not torch.count_nonzero(captured["target_bootstrap"][~captured["bootstrap_valid"]])
        for lane, index in (captured["learning_indices"] >= 0).nonzero().tolist():
            t = int(captured["learning_indices"][lane, index])
            assert batch.bootstrap_candidates[lane, index] == t + 2
            torch.testing.assert_close(captured["learning"][lane, index], expected_online[lane, t])
            if captured["bootstrap_valid"][lane, index]:
                end = int(captured["bootstrap_indices"][lane, index])
                assert end == t + 2
                torch.testing.assert_close(captured["target_bootstrap"][lane, index], expected_target[lane, end])
                torch.testing.assert_close(captured["online_bootstrap"][lane, index], expected_online[lane, end])
                assert not torch.equal(expected_online[lane, end], expected_target[lane, end])

        for model, expected_pre in ((learner.online, online_pre), (learner.target, target_pre)):
            visits = Counter((value, h, c) for value, h, c, _, _ in model.visits)
            assert visits == Counter(expected_pre.values())
            assert len(model.visits) == int(batch.chronology.observation_valid.sum())
            expected_order = []
            for time in range(batch.chronology.observation_valid.shape[1]):
                groups = (True, False) if model is learner.online else (None,)
                for burn in groups:
                    for lane in range(len(batch.raw.sequences)):
                        if (lane, time) not in expected_pre:
                            continue
                        is_burn = bool(batch.chronology.burn_in[lane, time])
                        if burn is not None and burn != is_burn:
                            continue
                        expected_order.append((*expected_pre[lane, time],
                                               model is learner.online and not is_burn,
                                               model is learner.online))
            assert model.visits == expected_order
        assert all(not enabled and not training for _, _, _, enabled, training in learner.target.visits)
        assert all(training for _, _, _, _, training in learner.online.visits)
        assert sum(not enabled for _, _, _, enabled, _ in learner.online.visits) == int(batch.chronology.burn_in.sum())
        assert learner.online.scale.grad is not None and torch.isfinite(learner.online.scale.grad)
        assert learner.online.scale.grad != 0 and learner.online.burn_only.grad is None
        assert not torch.equal(learner.online.scale, before_online["scale"])
        assert all(torch.equal(value, before_target[key]) for key, value in learner.target.state_dict().items())
        assert all(parameter.grad is None for parameter in learner.target.parameters())
        assert learner.counters.optimizer_updates == 1 and learner.schedule.last_update_at == 2
        assert before_modes == ([m.training for m in learner.online.modules()], [m.training for m in learner.target.modules()])
    finally:
        vector.close()


def test_waiting_and_rejected_preparation_preserve_rng_and_counters(monkeypatch):
    learner = build(batch_size=2)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(5)
        before_rng = learner.sampler.state_dict()["generator"]
        before_counts = asdict(learner.counters)
        before_schedule = learner.schedule.last_update_at
        assert not learner.can_update()
        readiness = learner.chronology_readiness()
        assert (readiness.eligible_count, readiness.required_count, readiness.exclusions) == (1, 2, {})
        assert not learner.can_update()
        with pytest.raises(RuntimeError, match="waiting for eligible replay.*eligible=1.*required=2"):
            learner.sample_batch()
        torch.testing.assert_close(learner.sampler.state_dict()["generator"], before_rng)
        assert asdict(learner.counters) == before_counts and learner.schedule.last_update_at == before_schedule
        learner.collect(4)

        def fail_after_draw(_history, _batch):
            raise ValueError("injected chronology preparation failure")

        with monkeypatch.context() as patch:
            patch.setattr(RetainedHistory, "prepare", fail_after_draw)
            with pytest.raises(ValueError, match="injected chronology"):
                learner.sample_batch()
        torch.testing.assert_close(learner.sampler.state_dict()["generator"], before_rng)
        assert learner.counters.sampled_transitions == 0 and learner.schedule.last_update_at == 0
    finally:
        vector.close()


def test_uniform_eligible_draw_matches_known_private_generator_and_legacy_pool():
    learner = build(batch_size=2)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(9)
        generator = torch.Generator(device="cpu").manual_seed(37)
        expected = tuple(torch.randperm(2, generator=generator)[:2].tolist())
        old = RecurrentUniformSampler(37).sample(learner.replay, 2)
        sample = learner.sample_batch()
        assert sample.raw.fifo_positions == old.fifo_positions == expected
        torch.testing.assert_close(learner.sampler.state_dict()["generator"], generator.get_state())
        assert learner.counters.sampled_transitions == int(sample.raw.transition_valid.sum())
        assert learner.counters.burn_in_positions == int(sample.raw.burn_in_mask.sum())
        assert learner.counters.sampled_valid_learning_positions == int(sample.raw.learning_mask.sum())
    finally:
        vector.close()


def test_mixed_eligibility_draw_uses_fifo_eligible_permutation():
    learner = build(window=ReplayWindow(2, 3, 2), batch_size=1)
    vector = attach(learner, CountingEnv(), CountingEnv(40))
    try:
        learner.collect(10)
        replay = RecurrentReplayStore(learner.replay.spec)
        replay.append_many([learner.replay[i] for i in (0, 2, 3, 4, 5)])
        sampler = RecurrentUniformSampler(11)
        before = sampler.state_dict()["generator"]
        for _ in range(2):
            readiness = sampler.chronology_readiness(replay, 2)
            assert readiness.eligible_count == 3 and readiness.exclusions == {"missing_reset_anchor": 2}
        torch.testing.assert_close(sampler.state_dict()["generator"], before)
        generator = torch.Generator(device="cpu").manual_seed(11)
        eligible = (0, 1, 3)
        expected = tuple(eligible[i] for i in torch.randperm(3, generator=generator)[:2].tolist())
        assert sampler.sample_chronology(replay, 2).raw.fifo_positions == expected
        torch.testing.assert_close(sampler.state_dict()["generator"], generator.get_state())
    finally:
        vector.close()


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_actor_pre_state_changes_do_not_change_paired_update_outputs(cell):
    outputs = []
    for poison in (False, True):
        learner = build(cell, batch_size=1)
        vector = attach(learner, CountingEnv())
        try:
            learner.collect(9)
            batch = learner.sample_batch()
            if poison:
                parts = batch.raw.pre_state if cell == "LSTM" else (batch.raw.pre_state,)
                for part in parts:
                    part.fill_(1234)
            learner.update(batch)
            outputs.append(learner.chronology_objective.records[-1])
        finally:
            vector.close()
    for key in ("online", "target", "learning", "online_bootstrap", "target_bootstrap"):
        torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=0, atol=0)


def test_prepared_float_prefix_cannot_be_mutated_to_nonfinite():
    learner = build(batch_size=2)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(9)
        batch = learner.sample_batch()
        raw = replace(batch.raw, observations=batch.raw.observations.float())
        chronology = replace(batch.chronology, observations=batch.chronology.observations.float())
        converted = replace(batch, raw=raw, chronology=chronology)
        converted.validate()
        lane = next(i for i, length in enumerate(converted.prefix_lengths) if length)
        first = int(raw.observation_valid[lane].nonzero(as_tuple=True)[0][0])
        begin = converted.extension + first - converted.prefix_lengths[lane]
        chronology.observations[lane, begin, 0] = float("nan")
        with pytest.raises(ValueError, match="prefix observations must be finite"):
            converted.validate()
    finally:
        vector.close()


def test_conflicting_overlap_fails_even_with_enough_other_eligible_rows():
    learner = build(batch_size=1)
    vector = attach(learner, CountingEnv(), CountingEnv(40))
    try:
        learner.collect(9)
        row = learner.replay[2]
        row.observations[0] = 200  # Overlaps decision 2 in actor zero's first row.
        replay = RecurrentReplayStore(learner.replay.spec)
        replay.append_many([learner.replay[0], learner.replay[1], row])
        sampler = RecurrentUniformSampler(37)
        before = sampler.state_dict()["generator"]
        with pytest.raises(ValueError, match="conflicting observation.*\\(0, 0, 0, 2\\)"):
            sampler.sample_chronology(replay, 1)
        torch.testing.assert_close(sampler.state_dict()["generator"], before)
    finally:
        vector.close()


def test_prepared_draw_remains_usable_after_its_reset_anchor_is_evicted():
    window = ReplayWindow(2, 3, 2)
    evicted = build(window=window, batch_size=3, capacity=3)
    control = build(window=window, batch_size=3, capacity=3)
    first, second = attach(evicted, CountingEnv()), attach(control, CountingEnv())
    try:
        for learner in (evicted, control):
            learner.collect(10)
            assert [learner.replay[i].start_step_id for i in range(3)] == [0, 1, 4]
        prepared, untouched = evicted.sample_batch(), control.sample_batch()
        torch.testing.assert_close(prepared.chronology.observations, untouched.chronology.observations)
        evicted.collect(3)
        assert [evicted.replay[i].start_step_id for i in range(3)] == [1, 4, 7]
        assert not evicted.can_update()
        readiness = evicted.chronology_readiness()
        assert readiness.eligible_count == 0 and readiness.exclusions == {"missing_reset_anchor": 3}
        evicted.update(prepared)
        control.update(untouched)
        for key in ("online", "target", "learning", "online_bootstrap", "target_bootstrap"):
            torch.testing.assert_close(evicted.chronology_objective.records[-1][key],
                                       control.chronology_objective.records[-1][key], rtol=0, atol=0)
        assert evicted.counters.optimizer_updates == 1
    finally:
        first.close()
        second.close()


def test_gap_exclusion_and_conflicting_transition_metadata():
    window = ReplayWindow(2, 3, 2)
    learner = build(window=window, batch_size=1)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(13)
        assert [learner.replay[i].start_step_id for i in range(4)] == [0, 1, 4, 7]
        gap = RecurrentReplayStore(learner.replay.spec)
        gap.append_many([learner.replay[0], learner.replay[3]])
        sampler = RecurrentUniformSampler(37)
        readiness = sampler.chronology_readiness(gap, 1)
        assert readiness.eligible_count == 1 and readiness.exclusions == {"decision_gap": 1}
        assert sampler.sample_chronology(gap, 1).raw.fifo_positions == (0,)

        first, overlap = learner.replay[0], learner.replay[1]
        last = int(first.transition_valid.nonzero(as_tuple=True)[0][-1])
        for name in ("terminated", "segment_end", "autoreset", "episode_reset"):
            getattr(first, name)[last] = True
        first.validate()
        conflict = RecurrentReplayStore(learner.replay.spec)
        conflict.append_many([first, overlap])
        before = sampler.state_dict()["generator"]
        with pytest.raises(ValueError, match="conflicting transition boundary or successor"):
            sampler.sample_chronology(conflict, 1)
        torch.testing.assert_close(sampler.state_dict()["generator"], before)
    finally:
        vector.close()


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_future_perturbation_through_learner_and_shifted_pass_negative_control(cell):
    def run(overrides):
        learner = build(cell, batch_size=4)
        vector = attach(learner, CountingEnv(overrides=overrides), CountingEnv(40))
        try:
            learner.collect(9)
            batch = learner.sample_batch()
            identities = [(meta.sequence_id, meta.actor_id, meta.start_step_id) for meta in batch.raw.sequences]
            learner.update(batch)
            return identities, learner.chronology_objective.records[-1]
        finally:
            vector.close()

    ids, baseline = run({})
    later_ids, later = run({7: 70})
    earlier_ids, earlier = run({0: 2})
    assert ids == later_ids == earlier_ids
    lane = next(i for i, (_, actor, start) in enumerate(ids) if actor == 0 and start == 2)
    assert baseline["bootstrap_indices"][lane, 0] >= 0
    for key in ("learning", "online_bootstrap", "target_bootstrap"):
        torch.testing.assert_close(baseline[key][lane, 0], later[key][lane, 0], rtol=0, atol=0)
        assert not torch.equal(baseline[key][lane, 0], earlier[key][lane, 0])
    assert not torch.equal(baseline["learning"][lane, 3], later["learning"][lane, 3])
    for other, (_, actor, _) in enumerate(ids):
        if actor == 1:
            for key in ("learning", "online_bootstrap", "target_bootstrap"):
                torch.testing.assert_close(baseline[key][other], later[key][other], rtol=0, atol=0)

    def shifted_prediction(scale, start, replacements):
        observations = [replacements.get(i, i + 1) for i in range(8)]
        # B06: seed the earlier next-state pass with carry after the later unroll.
        model = SpyAccumulator(cell, scale, start).eval()
        state = model.initial_state(1)
        for observation in observations:
            _, state = model(torch.tensor([[[observation]]]), state)
        result, _ = model(torch.tensor([[[observations[6]]]]), state)
        return result.detach()

    for scale, start in ((2, 1), (5, -3)):
        with pytest.raises(AssertionError):
            torch.testing.assert_close(shifted_prediction(scale, start, {}),
                                       shifted_prediction(scale, start, {7: 70}), rtol=0, atol=0)


def test_native_boundaries_keep_final_and_autoreset_histories_distinct():
    window = ReplayWindow(1, 2, 2)
    learner = build(window=window, batch_size=6)
    vector = attach(
        learner,
        ScriptedEnv((80, False, True, 3), (50, False, False, 3)),
        ScriptedEnv((81, True, False, 0), (51, False, False, 3)),
        ScriptedEnv((82, False, False, 2), (30, False, False, 2), (52, False, False, 2)),
    )
    try:
        learner.collect(2)
        assert learner.drain_collection() == 3
        batch = learner.sample_batch()
        assert len(batch.raw.sequences) == 6
        learner.update(batch)  # No candidate reaches the full horizon, but learning remains valid.
        captured = learner.chronology_objective.records[-1]
        assert not captured["bootstrap_valid"].any()
        for lane, meta in enumerate(batch.raw.sequences):
            raw = batch.raw
            first = int(raw.observation_valid[lane].nonzero(as_tuple=True)[0][0])
            final = first + 1
            time = batch.extension + final
            if meta.start_step_id == 0:
                assert raw.observations[lane, first, 0] == 10
                assert raw.observations[lane, final, 0] == 80 + meta.actor_id
                assert raw.segment_end[lane, first]
                assert bool(raw.truncated[lane, first]) == (meta.actor_id == 0)
                assert bool(raw.terminated[lane, first]) == (meta.actor_id == 1)
                assert bool(raw.life_lost[lane, first]) == (meta.actor_id in (1, 2))
                assert captured["target"][lane, time, 0, 0, 0] == -3 + 5 * (10 + 80 + meta.actor_id)
            else:
                assert meta.start_step_id == 1 and raw.reset[lane, first]
                fresh = 30 if meta.actor_id == 2 else 20
                assert raw.observations[lane, first, 0] == fresh
                assert captured["target"][lane, batch.extension + first, 0, 0, 0] == -3 + 5 * fresh
    finally:
        vector.close()


def test_failed_objective_restores_modes_and_does_not_advance_schedule():
    def fail(_batch, _alignment):
        raise RuntimeError("objective failed")

    learner = build(batch_size=1, objective=fail)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(5)
        batch = learner.sample_batch()
        with pytest.raises(ValueError, match="batch type"):
            learner.update(batch.raw)
        learner.online.eval()
        learner.online.child.train()
        learner.target.train()
        learner.target.child.eval()
        modes = ([m.training for m in learner.online.modules()], [m.training for m in learner.target.modules()])
        before = deepcopy(learner.target.state_dict())
        with pytest.raises(RuntimeError, match="objective failed"):
            learner.update(batch)
        assert modes == ([m.training for m in learner.online.modules()], [m.training for m in learner.target.modules()])
        assert learner.counters.optimizer_updates == learner.schedule.last_update_at == 0
        assert all(torch.equal(value, before[key]) for key, value in learner.target.state_dict().items())
    finally:
        vector.close()


def test_learner_requires_one_update_contract_and_rejects_crossed_batch_types():
    from atari_rl.replay import UniformSampler
    from test_recurrent_replay_learner import build as build_legacy

    original = build(batch_size=1)
    arguments = dict(
        model_spec=original.model_spec, config=original.config, online=original.online, target=original.target,
        optimizer=original.optimizer, replay=original.replay, sampler=original.sampler,
        batch_size=1, schedule=Schedule(1, 1), evaluator=original.evaluator,
    )
    with pytest.raises(ValueError, match="choose either"):
        RecurrentLearner(**arguments)
    with pytest.raises(ValueError, match="choose either"):
        RecurrentLearner(**arguments, targets=lambda _target, _batch: None)
    with pytest.raises(ValueError, match="choose either"):
        RecurrentLearner(**arguments, targets=lambda _target, _batch: None,
                         loss=lambda _online, _batch, _target: None,
                         chronology_objective=lambda _sample, _alignment: None)
    with pytest.raises(ValueError, match="native recurrent FIFO and uniform sampler"):
        RecurrentLearner(**{**arguments, "sampler": UniformSampler(1)},
                         chronology_objective=lambda _sample, _alignment: None)
    vector = attach(original, CountingEnv())
    try:
        original.collect(5)
        prepared = original.sample_batch()
        with pytest.raises(ValueError, match="batch type"):
            original.update(prepared.raw)
        with pytest.raises(ValueError, match="batch type"):
            build_legacy("GRU").update(prepared)
    finally:
        vector.close()


def test_reset_anchor_in_physical_burn_in_and_short_learning_tail():
    learner = build(batch_size=2)
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(1)
        assert learner.drain_collection() == 1
        learner.collect(5)
        batch = learner.sample_batch()
        lane = next(i for i, meta in enumerate(batch.raw.sequences) if meta.sequence_id == 1)
        assert batch.extension == 0 and batch.prefix_lengths == (0, 0)
        assert batch.raw.reset[lane, 1] and batch.raw.burn_in[lane, 1]
        assert not batch.raw.observation_valid[lane, 0]
        learner.update(batch)
        captured = learner.chronology_objective.records[-1]
        assert (captured["learning_indices"] < 0).any()
        assert not torch.count_nonzero(captured["learning"][captured["learning_indices"] < 0])
        assert not torch.count_nonzero(captured["online_bootstrap"][~captured["bootstrap_valid"]])
    finally:
        vector.close()


def test_missing_final_observation_is_never_a_bootstrap_endpoint():
    from atari_rl.recurrent_replay import build_replay_row
    from test_recurrent_replay_row import TIMEOUT, steps

    window = ReplayWindow(1, 2, 2)
    learner = build(window=window, batch_size=1)
    item = steps(1, start=0, end=TIMEOUT, have_final=False)[0]
    item = replace(item, pre_state=torch.zeros(1, 1, 1), post_state=torch.zeros(1, 1, 1))
    row = build_replay_row([item], window=window, context=0, sequence_id=0)
    learner.replay.append(row)
    learner.counters.collected_sequences = learner.counters.real_agent_decisions = 1
    batch = learner.sample_batch()
    assert batch.bootstrap_candidates.tolist() == [[3, -1]]
    assert not batch.raw.observation_valid[0, 2]
    learner.update(batch)
    result = learner.chronology_objective.records[-1]
    assert result["bootstrap_indices"].tolist() == [[-1, -1]]
    assert not result["bootstrap_valid"].any()


def test_timeout_final_is_a_replayed_candidate_before_discount_policy():
    from atari_rl.learners.targets import build_recurrent_alignment
    from test_recurrent_alignment import Accumulator
    from test_recurrent_replay_store import row, store

    replay = store(cell="GRU")
    replay.append(row(0, count=2, cell="GRU"))
    sample = RecurrentUniformSampler(37).sample_chronology(replay, 1)
    result = build_recurrent_alignment(
        Accumulator("GRU", 2, 1), Accumulator("GRU", 5, -3), sample.chronology,
        horizon=sample.raw.window.horizon,
    )
    assert sample.raw.fifo_positions == (0,)
    assert sample.raw.truncated[0, 2]
    assert sample.bootstrap_candidates.tolist() == [[3, 4]]
    assert result.bootstrap_indices.tolist() == [[3, -1]]
    assert result.bootstrap_valid.tolist() == [[True, False]]
    assert result.target_bootstrap[0, 0, 0, 0, 0] == 867
    assert result.online_bootstrap[0, 0, 0, 0, 0] == 349


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
@pytest.mark.parametrize("outer_cache", [True, False])
def test_cpu_bfloat16_autocast_keeps_real_gradients_after_burn_in(cell, outer_cache):
    from atari_rl.models.config import MemoryConfig
    from atari_rl.models.memory import MemoryCore

    class TinyRecurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1, 4, bias=False)
            self.memory = MemoryCore(4, MemoryConfig(cell=cell, hidden_size=4, layers=1, learnable_init=False))
            self.head = nn.Linear(4, 1, bias=False)
            self.visits = []

        def initial_state(self, batch_size):
            return self.memory.initial_state(batch_size)

        def forward(self, observations, state):
            if observations.ndim == 2:
                observations = observations.unsqueeze(1)
            features = self.encoder(observations.float() / 255)
            self.visits.append((torch.is_grad_enabled(), self.training, features.dtype,
                                torch.is_autocast_cache_enabled()))
            features, state = self.memory(features, state)
            values = self.head(features)
            return values[:, :, None, None, :], state

    torch.manual_seed(17)
    online = TinyRecurrent()
    target = deepcopy(online)
    window = ReplayWindow(2, 3, 1)
    learner = RecurrentLearner(
        model_spec={"model": "small-autocast-recurrent", "cell": cell}, config={"window": asdict(window)},
        online=online, target=target, optimizer=torch.optim.Adam(online.parameters(), lr=0.001),
        replay=RecurrentReplayStore(RecurrentReplaySpec(
            capacity=4, window=window, observation_shape=(1,), observation_dtype="uint8",
            actions=5, cell=cell, layers=1, hidden=4,
        )), sampler=RecurrentUniformSampler(37), batch_size=2, schedule=Schedule(1, 1),
        evaluator=lambda _model, count: float(count),
        chronology_objective=lambda _sample, alignment: alignment.online_learning.float().square().mean(),
    )
    vector = attach(learner, CountingEnv())
    try:
        learner.collect(6)
        batch = learner.sample_batch()
        assert batch.chronology.burn_in.any()
        online.visits.clear()
        target.visits.clear()
        before = {name: value.detach().clone() for name, value in online.named_parameters()}
        target_before = deepcopy(target.state_dict())
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=outer_cache):
            assert torch.is_autocast_cache_enabled() == outer_cache
            loss = learner.update(batch)
            assert torch.is_autocast_cache_enabled() == outer_cache
            assert torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert np.isfinite(loss)
        assert online.visits[0] == (False, True, torch.bfloat16, False)
        assert any(grad and training and dtype == torch.bfloat16 for grad, training, dtype, _ in online.visits)
        assert all(not cache for _, _, _, cache in online.visits + target.visits)
        assert target.visits and all(not grad and not training and dtype == torch.bfloat16
                                     for grad, training, dtype, _ in target.visits)
        for name in ("encoder.weight", "memory.rnn.weight_ih_l0", "head.weight"):
            parameter = dict(online.named_parameters())[name]
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad)
            assert not torch.equal(parameter, before[name])
        assert all(torch.equal(value, target_before[name]) for name, value in target.state_dict().items())
        assert all(parameter.grad is None for parameter in target.parameters())
    finally:
        vector.close()


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
@pytest.mark.parametrize("learned", [False, True])
def test_reduced_native_model_diagnostic_updates_through_actor_replay(cell, learned):
    from advanced_smoke import small
    from atari_rl.models import build_advanced_model

    config = small(cell, learned=learned)

    class ImageEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 1, config.chw, dtype=np.float32)
        action_space = gym.spaces.Discrete(config.value.actions)

        def __init__(self):
            self.lives = 3

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.full(config.chw, 0.25, dtype=np.float32), {}

        def step(self, action):
            return np.full(config.chw, 0.5, dtype=np.float32), 1.0, False, False, {}

    torch.manual_seed(29)
    online, target = build_advanced_model(config), build_advanced_model(config)
    window = ReplayWindow(1, 1, 1)
    learner = RecurrentLearner(
        model_spec=config.model_spec, config={"cell": cell, "learned": learned},
        online=online, target=target,
        optimizer=torch.optim.Adam((p for p in online.parameters() if p.requires_grad), lr=0.0001),
        replay=RecurrentReplayStore(RecurrentReplaySpec(
            capacity=2, window=window, observation_shape=config.chw, observation_dtype="float32",
            actions=config.value.actions, cell=cell, layers=config.memory.layers, hidden=config.memory.hidden_size,
        )), sampler=RecurrentUniformSampler(5), batch_size=1, schedule=Schedule(1, 1),
        evaluator=lambda _model, count: float(count),
        chronology_objective=lambda _sample, aligned: aligned.online_learning.square().mean(),
    )
    vector = attach(learner, ImageEnv())
    try:
        learner.collect(1)
        assert learner.can_update()
        batch = learner.sample_batch()
        target_before = deepcopy(target.state_dict())
        before = deepcopy(online.state_dict())
        assert np.isfinite(learner.update(batch))
        assert any(not torch.equal(value, before[name]) for name, value in online.state_dict().items())
        assert all(torch.equal(value, target_before[name]) for name, value in target.state_dict().items())
        assert all(parameter.grad is None for parameter in target.parameters())
    finally:
        vector.close()


def checkpoint_continuation(learner):
    readiness = asdict(learner.chronology_readiness())
    assert readiness == {"eligible_count": 2, "required_count": 2, "exclusions": {"missing_reset_anchor": 4}}
    assert learner.can_update()
    batch = learner.sample_batch()
    assert {entry.sequence_id for entry in batch.raw.sequences} == {8, 9}
    loss = learner.update(batch)
    assert np.isfinite(loss)
    return {
        "readiness": readiness,
        "batch": asdict(batch),
        "alignment": learner.chronology_objective.records[-1],
        "loss": loss,
        "after": learner.state_dict(),
    }


def checkpoint_worker(phase, cell, artifact):
    torch.set_num_threads(1)
    window = ReplayWindow(1, 2, 2)
    factory = lambda: build(cell, window=window, batch_size=2, capacity=6)
    if phase == "save":
        learner = factory()
        vector = attach(learner, CountingEnv(), CountingEnv(40, timeout=3))
        try:
            learner.collect(3)
            learner.update(learner.sample_batch())  # Populate Adam before the saved boundary.
            learner.collect(6)
            learner.drain_collection()
            state = learner.state_dict()
            continuation = checkpoint_continuation(learner)
        finally:
            vector.close()
        receipt = {"state": state, "continuation": continuation}
        with Path(artifact).open("xb") as stream:
            torch.save(receipt, stream)
        assert_equal(torch.load(artifact, map_location="cpu", weights_only=True), receipt)
    elif phase == "restore":
        receipt = torch.load(artifact, map_location="cpu", weights_only=True)
        state = receipt["state"]
        learner = RecurrentLearner.load_state_dict(state, build=factory)
        assert_equal(learner.state_dict(), state)
        continuation = checkpoint_continuation(learner)
        assert_equal(continuation, receipt["continuation"])
    else:
        raise ValueError("expected save or restore")
    assert state["state_version"] == 1
    assert state["sections"]["replay"]["state"]["version"] == 2
    assert state["sections"]["rng"] == {"status": "present", "coverage": "sampler.generator"}
    assert state["sections"]["environment"] == {"status": "not_captured"}
    assert state["optimizer_state"]["state"]
    print(json.dumps({
        "phase": phase, "cell": cell, "python": sys.version.split()[0], "torch": torch.__version__,
        "readiness": continuation["readiness"],
        "ids": [item["sequence_id"] for item in continuation["batch"]["raw"]["sequences"]],
        "prefix_lengths": continuation["batch"]["prefix_lengths"], "loss": continuation["loss"],
        "updates": continuation["after"]["learner_counters"]["optimizer_updates"],
    }, allow_nan=False))


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_fresh_process_restores_eligible_draw_and_scheduled_update(tmp_path, cell):
    artifact = tmp_path / "chronology-checkpoint.pt"
    results = []
    for phase in ("save", "restore"):
        run = subprocess.run([sys.executable, "-B", __file__, phase, cell, str(artifact)],
                             timeout=60, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        assert not run.stderr
        result = json.loads(run.stdout)
        assert result.pop("phase") == phase
        results.append(result)
    assert results[0] == results[1]


if __name__ == "__main__":
    checkpoint_worker(*sys.argv[1:])
