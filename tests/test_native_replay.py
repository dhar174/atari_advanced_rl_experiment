"""Contract tests for the bounded native replay and independent sampler."""
from dataclasses import replace

import pytest
import torch

from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic
from atari_rl.learners.recurrent_learner import Counters, RecurrentLearner
from atari_rl.replay import Sequence, SequenceSpec, SequenceStore, UniformSampler
from recurrent_smoke import assert_equal, assert_snapshot


FEATURES = SequenceSpec(capacity=3, sequence_length=2, observation_shape=(3,),
                        observation_dtype="float32", actions=4)
PIXELS = replace(FEATURES, observation_shape=(1, 2, 3), observation_dtype="uint8",
                 successor_observation=True, transition_metadata=True)


def feature_row(index):
    return Sequence(torch.full((2, 3), float(index)), torch.tensor([1, 2]))


def pixel_row(index):
    values = (torch.arange(3, dtype=torch.uint8) + 3 * index).reshape(3, 1, 1, 1)
    return Sequence(values.expand(3, 1, 2, 3), torch.tensor([1, 2]),
                    learning_mask=torch.tensor([False, True]), burn_in_mask=torch.tensor([True, False]),
                    rewards=torch.tensor([0.0, 0.5]), terminated=torch.tensor([True, index % 2 == 0]),
                    truncated=torch.tensor([False, index % 2 == 0]))


@pytest.mark.parametrize("filled", [2, 5])
def test_sample_preserves_fifo_order_and_explicit_successors(filled):
    store = SequenceStore(PIXELS)
    sampler = UniformSampler(17)
    for index in range(filled):
        store.append(pixel_row(index))
    count = min(PIXELS.capacity, filled)
    first = filled - count
    assert [int(store[i].observations[0, 0, 0, 0]) for i in range(count)] == [3 * i for i in range(first, filled)]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(17))
    global_rng = torch.random.get_rng_state()
    batch = sampler.sample(store, count)
    assert torch.equal(torch.random.get_rng_state(), global_rng)
    batch.validate()
    assert batch.observations.dtype == torch.uint8 and batch.observations.shape == (count, 3, 1, 2, 3)
    starts = 3 * (order + first)
    assert torch.equal(batch.observations[:, :, 0, 0, 0], starts[:, None] + torch.arange(3))
    assert torch.equal(batch.actions, torch.tensor([[1, 2]]).expand(count, 2))
    assert torch.equal(batch.rewards, torch.tensor([[0.0, 0.5]]).expand(count, 2))
    ends = (order + first) % 2 == 0
    assert torch.equal(batch.terminated, torch.stack((torch.ones_like(ends), ends), dim=-1))
    assert torch.equal(batch.truncated, torch.stack((torch.zeros_like(ends), ends), dim=-1))
    assert torch.equal(batch.learning_mask, torch.tensor([[False, True]]).expand(count, 2))
    assert torch.equal(batch.burn_in_mask, torch.tensor([[True, False]]).expand(count, 2))
    store.validate_history(Counters(collected_sequences=filled, real_agent_decisions=filled * 2))


def test_owned_rows_snapshots_and_batches():
    store = SequenceStore(FEATURES)
    source = torch.arange(12., requires_grad=True)
    obs = (source * 2).view(2, 6)[:, ::2]
    row = Sequence(obs, torch.tensor([0, 1]))
    store.append(row)
    expected = obs.detach().clone()
    with torch.no_grad():
        obs.zero_()
    row.actions.zero_()
    read = store[0]
    assert read.observations.grad_fn is None and not read.observations.requires_grad
    assert read.observations.is_contiguous()
    read.observations.zero_()
    snapshot = store.state_dict()
    snapshot["items"][0]["observations"].zero_()
    batch = UniformSampler(1).sample(store, 1)
    batch.validate()
    assert torch.equal(batch.observations[0], expected)
    assert batch.learning_mask.all() and not batch.burn_in_mask.any()
    batch.observations.zero_()
    assert torch.equal(store[0].observations, expected)
    assert store[0].actions.tolist() == [0, 1]


@pytest.mark.parametrize("changes,message", [
    ({"capacity": True}, "capacity"), ({"sequence_length": 0}, "sequence_length"),
    ({"observation_shape": (2, False)}, "observation_shape"),
    ({"observation_dtype": "float64"}, "observation_dtype"), ({"actions": 0}, "actions"),
    ({"successor_observation": 1}, "boolean"), ({"transition_metadata": True}, "successor"),
])
def test_validate_spec_before_storage(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(FEATURES, **changes)


@pytest.mark.parametrize("changes,message", [
    ({"observations": torch.zeros(2, 1, 2, 3, dtype=torch.uint8)}, "observations"),
    ({"observations": torch.zeros(3, 1, 2, 3, device="meta")}, "CPU"),
    ({"actions": torch.tensor([1, 4])}, "action"),
    ({"actions": torch.tensor([1., 2.])}, "action"),
    ({"learning_mask": torch.tensor([True, True])}, "overlap"),
    ({"burn_in_mask": None}, "masks"),
    ({"rewards": None}, "supplied together"),
    ({"rewards": torch.tensor([float("nan"), 0.])}, "finite"),
    ({"terminated": torch.tensor([0, 1])}, "boolean"),
])
def test_malformed_append_cannot_evict_a_good_row(changes, message):
    store = SequenceStore(replace(PIXELS, capacity=1))
    store.append(pixel_row(0))
    snapshot = store.state_dict()
    with pytest.raises(ValueError, match=message):
        store.append(replace(pixel_row(1), **changes))
    assert_equal(store.state_dict(), snapshot)


def test_sampler_and_replay_round_trip_after_eviction():
    store = SequenceStore(PIXELS)
    sampler = UniformSampler(17)
    for index in range(5):
        store.append(pixel_row(index))
    sampler.sample(store, 1)
    saved_rows, saved_rng = store.state_dict(), sampler.state_dict()
    fresh, fresh_sampler = SequenceStore(PIXELS), UniformSampler(1)
    fresh.load_state_dict(saved_rows)
    fresh_sampler.load_state_dict(saved_rng)
    assert_equal(fresh.state_dict(), saved_rows)
    assert_equal(fresh_sampler.state_dict(), saved_rng)
    for _ in range(3):
        assert_equal(vars(fresh_sampler.sample(fresh, 3)), vars(sampler.sample(store, 3)))
    saved_rows["items"][0]["observations"].zero_()
    assert torch.equal(fresh[0].observations, store[0].observations)


def test_burn_in_only_rows_cannot_make_the_learner_ready():
    config = SmokeConfig(seed=42, cell="lstm", input_size=3, hidden_size=5, actions=4,
                         sequence_length=2, capacity=3, batch_size=1, learning_starts=1,
                         update_interval=1, learning_rate=0.001)
    learner = build_diagnostic(config)
    before = learner.state_dict()
    row = replace(feature_row(0), learning_mask=torch.zeros(2, dtype=torch.bool),
                  burn_in_mask=torch.ones(2, dtype=torch.bool))
    learner.collector = lambda *_: (row, 2)
    with pytest.raises(ValueError, match="learning positions"):
        learner.collect()
    assert not learner.can_update()
    assert_equal(learner.state_dict(), before)


@pytest.mark.parametrize("mutate,message", [
    (lambda row: replace(row, observations=row.observations.float()), "observations"),
    (lambda row: replace(row, actions=row.actions.int()), "actions"),
    (lambda row: replace(row, rewards=row.rewards.long()), "rewards"),
    (lambda row: replace(row, rewards=torch.tensor([float("nan"), 0.])), "finite"),
    (lambda row: replace(row, truncated=None), "truncated"),
    (lambda row: replace(row, learning_mask=None), "both position masks"),
])
def test_invalid_backend_rows_do_not_promote_or_advance_rng(mutate, message):
    class Backend(SequenceStore):
        def __getitem__(self, index):
            row = super().__getitem__(index)
            return mutate(row) if index == 1 else row

    store = Backend(PIXELS)
    store.append(pixel_row(0))
    store.append(pixel_row(1))
    sampler = UniformSampler(5)
    before = sampler.state_dict()
    with pytest.raises(ValueError, match=message):
        sampler.sample(store, 2)
    assert_equal(sampler.state_dict(), before)


def test_invalid_sampling_and_loads_preserve_live_state():
    store = SequenceStore(FEATURES)
    sampler = UniformSampler(5)
    before = sampler.state_dict()
    with pytest.raises(ValueError, match="occupancy"):
        sampler.sample(store, 1)
    store.append(feature_row(0))
    store.append(feature_row(1))
    for size in (0, -1, True, 1.0, 3):
        with pytest.raises(ValueError, match="sample size"):
            sampler.sample(store, size)
    for state in ({}, {"generator": torch.zeros(5, dtype=torch.uint8)}):
        with pytest.raises(ValueError, match="generator"):
            sampler.load_state_dict(state)
    assert_equal(sampler.state_dict(), before)
    saved = store.state_dict()
    invalid = store.state_dict()
    invalid["items"][-1]["actions"].fill_(99)
    for state, message in (
        ({}, "version"), ({"items": saved["items"]}, "legacy"),
        ({**saved, "version": True}, "version"),
        ({**saved, "spec": {"capacity": 3}}, "spec"),
        ({**saved, "spec": {**saved["spec"], "capacity": 4}}, "incompatible"),
        ({**saved, "items": [saved["items"][0]] * 4}, "capacity"),
        (invalid, "action"),
    ):
        with pytest.raises(ValueError, match=message):
            store.load_state_dict(state)
        assert_equal(store.state_dict(), saved)
    with pytest.raises(ValueError, match="FIFO history"):
        store.validate_history(Counters(collected_sequences=3, real_agent_decisions=6))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_legacy_unversioned_payload_restores_exact_next_batch(cell):
    config = SmokeConfig(seed=42, cell=cell, input_size=3, hidden_size=5, actions=4,
                         sequence_length=2, capacity=3, batch_size=2, learning_starts=2,
                         update_interval=1, learning_rate=0.001)
    learner = build_diagnostic(config)
    learner.collect(5)
    learner.update(learner.sample_batch())
    saved = learner.state_dict()
    replay = saved["sections"]["replay"]
    replay["state"] = {"items": replay["state"]["items"]}
    restored = RecurrentLearner.load_state_dict(saved, build=lambda: build_diagnostic(config))
    assert_snapshot(restored.state_dict(), saved)
    for instance in (learner, restored):
        instance.collect()
    expected, actual = learner.sample_batch(), restored.sample_batch()
    assert_equal(vars(actual), vars(expected))
    assert learner.update(expected) == restored.update(actual)
    assert_equal(restored.state_dict(), learner.state_dict())
