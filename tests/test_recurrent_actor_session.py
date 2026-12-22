from collections import defaultdict

import numpy as np
import pytest
import torch

from atari_rl.actors.behavior import BehaviorChoice, select_behavior
from atari_rl.actors.boundaries import ActorBoundary
from atari_rl.actors.session import RecurrentActorSession
from atari_rl.adapters.sb3_env import VectorReset, VectorStep
from atari_rl.models.config import MemoryConfig
from atari_rl.models.memory import MemoryCore
from atari_rl.models.state import merge_lanes, snapshot_state, state_parts, validate_state_like


class VectorFixture:
    def reset(self, *, seed=None):
        self.tick = 0
        self.obs = np.array([[1], [2], [3]], dtype=np.uint8)
        return VectorReset(self.obs.copy(), ({}, {}, {}))

    def step(self, actions):
        self.tick += 1
        self.obs += 1
        final = [None] * 3
        infos = [None] * 3
        boundaries = [ActorBoundary(False, False, False, False, False, False)] * 3
        lane = self.tick - 2
        if 0 <= lane < 3:
            terminal = lane != 1
            truncated = lane == 1
            life = lane == 2
            boundaries[lane] = ActorBoundary(terminal and not life, truncated, life, True, True, not life)
            final[lane] = self.obs[lane].copy()
            self.obs[lane] += 100
            infos[lane] = {}
        return VectorStep(self.obs.copy(), np.zeros(3), np.array([b.autoreset for b in boundaries]),
                          np.array([b.terminated for b in boundaries]),
                          np.array([b.truncated for b in boundaries]),
                          ({}, {}, {}), tuple(final), tuple(infos), tuple(boundaries))


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_shape_adversary_state_split_roundtrip(cell):
    h = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
    state = (h, h + 41) if cell == "LSTM" else h
    lanes = [snapshot_state(state, slice(i, i + 1), cpu=True) for i in range(3)]
    assert all(state_parts(lane, batch_size=1)[0].shape == (2, 1, 5) for lane in lanes)
    for expected, actual in zip(state_parts(state), state_parts(merge_lanes(lanes)), strict=True):
        torch.testing.assert_close(actual, expected)
        assert actual.untyped_storage().data_ptr() != expected.untyped_storage().data_ptr()
    with pytest.raises(ValueError, match="shape"):
        state_parts(h.transpose(0, 1), shape=(2, 3, 5))
    with pytest.raises(ValueError, match="dtype"):
        state_parts((h, h.double()))


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_actor_history_and_vector_boundary_policy(cell):
    env = VectorFixture()
    source_records = defaultdict(list)
    rng = np.random.default_rng(42)
    calls = []

    def initial(n):
        h = torch.full((2, n, 5), 7.0)
        return (h, h + 13) if cell == "LSTM" else h

    def forward(x, previous):
        calls.append(x.clone())
        parts = state_parts(previous)
        values = tuple(part + x.reshape(1, -1, 1) for part in parts)
        scores = torch.stack((values[0][0, :, 0], -values[0][0, :, 0]), dim=1)
        return scores, values if cell == "LSTM" else values[0]

    session = RecurrentActorSession(env, [10, 11, 12], initial_state=initial, forward=forward)
    session.reset(seed=42)
    for modes in [("warmup_random",) * 3, ("warmup_random", "epsilon_greedy", "warmup_random"),
                  ("greedy", "noisy", "greedy"), ("greedy",) * 3, ("greedy",) * 3]:
        choices = tuple(BehaviorChoice(mode, policy_version=17, epsilon=float(mode == "epsilon_greedy"))
                        for mode in modes)
        session.collect(lambda scores: select_behavior(scores, choices, rng=rng),
                        lambda rows: [source_records[row.actor_id].append(row) for row in rows])

    assert len(calls) == 5
    for lane, records in enumerate(source_records.values()):
        end = lane + 1
        for time, record in enumerate(records):
            assert record.step_id == time
            assert record.segment_id == int(time > end)
            assert record.episode_id == int(time > end and lane != 2)
            assert record.observation_reset == (time in (0, end + 1))
            pre, post = state_parts(record.pre_state), state_parts(record.post_state)
            if record.observation_reset:
                for actual, expected in zip(pre, state_parts(initial(1)), strict=True):
                    torch.testing.assert_close(actual, expected)
            else:
                previous_parts = state_parts(records[time - 1].post_state)
                for actual, expected in zip(pre, previous_parts, strict=True):
                    torch.testing.assert_close(actual, expected)
            for before, after in zip(pre, post, strict=True):
                torch.testing.assert_close(after, before + int(record.observation[0]))
        boundary_record = records[end]
        assert boundary_record.terminal_observation[0] + 100 == records[end + 1].observation[0]
        assert boundary_record.boundary.life_lost == (lane == 2)
    assert source_records[10][0].behavior["source"] == "warmup_random"
    assert source_records[11][1].behavior["source"] == "epsilon_random"
    assert source_records[11][2].behavior["source"] == "noisy"
    assert state_parts(source_records[12][2].pre_state)[0][0, 0, 0] == 14


def test_state_dtype_transition_requires_matching_autocast_context():
    initial = (torch.zeros(2, 1, 5), torch.zeros(2, 1, 5))
    carry = tuple(part.bfloat16() for part in initial)
    with pytest.raises(ValueError, match="dtype"):
        validate_state_like(carry, initial, batch_size=1)
    validate_state_like(carry, initial, batch_size=1, autocast_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        validate_state_like(carry, initial, batch_size=1, autocast_dtype=torch.float16)
    with pytest.raises(ValueError, match="LSTM tensors must share"):
        validate_state_like((carry[0], initial[1]), initial, batch_size=1, autocast_dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        validate_state_like(carry, initial, batch_size=1)
        validate_state_like(initial, carry, batch_size=1)
        with pytest.raises(ValueError, match="dtype"):
            validate_state_like(tuple(part.half() for part in initial), initial, batch_size=1)
        with pytest.raises(ValueError, match="shape"):
            validate_state_like(carry, initial, batch_size=2)
        with pytest.raises(ValueError, match="LSTM"):
            validate_state_like(carry[0], initial, batch_size=1)
        with pytest.raises(ValueError, match="must be on cpu"):
            validate_state_like(tuple(part.to("meta") for part in carry), initial, batch_size=1)
        with pytest.raises(ValueError, match="dtype"):
            merge_lanes((initial, carry))


def test_cpu_bfloat16_lstm_collector_keeps_carry_dtype_across_lane_reset():
    env = VectorFixture()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        core = MemoryCore(1, MemoryConfig(cell="LSTM", hidden_size=5, layers=2, learnable_init=False))
    core.h0.fill_(0.25)
    core.c0.fill_(0.5)
    ticks = []

    def forward(obs, state):
        assert torch.is_autocast_enabled("cpu")
        features = obs.to(torch.get_autocast_dtype("cpu")).unsqueeze(1)
        scores, carry = core(features, tuple(part.to(features.dtype) for part in state))
        return scores[:, 0], carry

    def choose(_scores):
        return np.zeros(3, dtype=np.int64), ({}, {}, {})

    session = RecurrentActorSession(env, [10, 11, 12], initial_state=core.initial_state, forward=forward)
    initial = core.initial_state(1)
    session.reset()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for _ in range(3):
            session.collect(choose, ticks.append)

    first, ending, following = ticks
    assert env.tick == 3
    assert all(part.dtype == torch.float32 for part in first[0].pre_state)
    assert all(part.dtype == torch.bfloat16 for tick in ticks for record in tick for part in record.post_state)
    assert ending[0].boundary.terminated and not any(record.boundary.segment_end for record in ending[1:])
    assert following[0].observation_reset
    for before, template, ended in zip(following[0].pre_state, initial, ending[0].post_state, strict=True):
        torch.testing.assert_close(before, template.bfloat16(), rtol=0, atol=0)
        assert not torch.equal(before, ended)
    for record, previous in zip(following[1:], ending[1:], strict=True):
        assert not record.observation_reset
        for before, carry in zip(record.pre_state, previous.post_state, strict=True):
            torch.testing.assert_close(before, carry, rtol=0, atol=0)


def test_native_session_requires_reset_only_after_possible_environment_advance():
    env = VectorFixture()
    session = RecurrentActorSession(
        env, [1, 2, 3], initial_state=lambda n: torch.zeros(2, n, 5),
        forward=lambda obs, state: (obs.float(), state),
    )
    session.reset()

    def fail(*_args):
        raise failure

    failure = RuntimeError("original callback error")
    select = lambda _: (np.zeros(3, dtype=np.int64), ({}, {}, {}))
    with pytest.raises(RuntimeError) as untouched:
        session.collect(fail, fail)
    assert untouched.value is failure
    assert env.tick == 0
    with pytest.raises(RuntimeError) as advanced:
        session.collect(select, fail)
    assert advanced.value is failure
    assert env.tick == 1
    with pytest.raises(RuntimeError, match="reset"):
        session.collect(select, fail)
    session.reset()
    records = []
    session.collect(select, records.extend)
    assert [r.episode_id for r in records] == [1, 1, 1]
    assert [r.step_id for r in records] == [0, 0, 0]


def test_head_selection_records_behavior_provenance():
    scores = torch.tensor([[[[0.0, 0.0], [8.0, 8.0]], [[3.0, 3.0], [0.0, 0.0]]]])
    rng = np.random.default_rng(5)
    indices, modes = select_behavior(scores, (BehaviorChoice("noisy", head=1, policy_version=9),), rng=rng)
    assert indices.tolist() == [0]
    assert modes == ({"source": "noisy", "head": 1, "policy_version": 9},)
    indices, _ = select_behavior(scores, (BehaviorChoice("greedy"),), rng=rng)
    assert indices.tolist() == [1]
