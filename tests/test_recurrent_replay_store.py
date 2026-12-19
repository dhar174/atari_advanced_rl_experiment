"""FIFO, batch ownership and private sampler state for versioned replay."""

from dataclasses import replace

import pytest
import torch

from atari_rl.recurrent_replay import ReplayWindow, build_replay_row
from atari_rl.recurrent_replay_store import RecurrentReplaySpec, RecurrentReplayStore, RecurrentUniformSampler
from test_recurrent_replay_row import TIMEOUT, steps


WINDOW = ReplayWindow(1, 2, 2)


def store(capacity=3, *, cell="LSTM"):
    return RecurrentReplayStore(RecurrentReplaySpec(
        capacity=capacity, window=WINDOW, observation_shape=(1,), observation_dtype="uint8",
        actions=4, cell=cell, layers=2, hidden=5,
    ))


def row(sequence_id, *, count=2, cell="LSTM"):
    records = steps(count, start=100 + sequence_id, end=TIMEOUT, lstm=cell == "LSTM")
    records = [replace(record, actor_id=17 + sequence_id, episode_id=23 + sequence_id,
                       segment_id=31 + sequence_id) for record in records]
    return build_replay_row(records, window=WINDOW, context=0, sequence_id=sequence_id)


def ids(fifo):
    return [fifo[index].sequence_id for index in range(len(fifo))]


def test_fifo_eviction_and_indexed_reads_own_observations_masks_and_carry():
    fifo = store(capacity=2)
    source = row(2)
    fifo.append(row(0))
    fifo.append_many([row(1), source, row(3)])
    assert ids(fifo) == [2, 3]

    source.observations.fill_(200)
    source.learning_mask.zero_()
    source.pre_state[0].fill_(9)
    borrowed = fifo[0]
    assert borrowed.observations[1].item() == 40
    assert borrowed.learning_mask[1:3].all()
    assert borrowed.pre_state[0].eq(0).all()
    borrowed.observations.zero_()
    borrowed.pre_state[1].zero_()
    assert fifo[0].observations[1].item() == 40
    assert fifo[0].pre_state[1].eq(100).all()


def test_rejected_append_batch_or_payload_leaves_fifo_intact():
    fifo = store(capacity=2)
    fifo.append_many([row(0), row(1)])
    invalid = row(3)
    invalid.actions[1] = 4
    with pytest.raises(ValueError, match="action"):
        fifo.append_many([row(2), invalid])
    with pytest.raises(ValueError, match="sequence IDs"):
        fifo.append_many([row(2), row(2)])
    with pytest.raises(ValueError, match="LSTM"):
        fifo.append(row(2, cell="GRU"))
    assert ids(fifo) == [0, 1]

    another = store(capacity=2)
    another.append_many([row(2), row(3)])
    data = another.state_dict()
    data["items"][-1]["row"]["reset"][0] = True
    with pytest.raises(ValueError, match="segment reset"):
        fifo.load_state_dict(data)
    with pytest.raises(ValueError, match="version"):
        fifo.load_state_dict({**another.state_dict(), "version": 1})
    with pytest.raises(ValueError, match="incompatible"):
        fifo.load_state_dict(store(capacity=3).state_dict())
    assert ids(fifo) == [0, 1]
    fifo.append(row(2))
    assert ids(fifo) == [1, 2]


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_private_seed_and_in_process_restore_preserve_draw_order_and_metadata(cell):
    fifo = store(cell=cell)
    fifo.append_many([row(i, count=i % 3 + 1, cell=cell) for i in range(7)])
    assert ids(fifo) == [4, 5, 6]
    sampler = RecurrentUniformSampler(81)
    peer = RecurrentUniformSampler(81)
    global_state = torch.random.get_rng_state()
    batch = sampler.sample(fifo, 3)
    assert batch.VERSION == 2
    assert batch.fifo_positions == peer.sample(fifo, 3).fifo_positions
    assert sorted(batch.fifo_positions) == [0, 1, 2]
    assert batch.observations.shape == (3, WINDOW.transitions + 1, 1)
    assert batch.actions.shape == batch.learning_mask.shape == (3, WINDOW.transitions)
    assert batch.reset.shape == batch.lookahead_valid.shape == (3, WINDOW.transitions + 1)
    carry = batch.pre_state if cell == "LSTM" else (batch.pre_state,)
    assert all(part.shape == (2, 3, 5) for part in carry)
    for index, position in enumerate(batch.fifo_positions):
        source = fifo[position]
        meta = batch.sequences[index]
        assert (meta.sequence_id, meta.actor_id, meta.episode_id, meta.segment_id, meta.start_step_id) == (
            source.sequence_id, source.actor_id, source.episode_id, source.segment_id, source.start_step_id,
        )
        assert meta.behavior == source.behavior
        torch.testing.assert_close(batch.truncated[index], source.truncated)

    fifo_state, rng_state = fifo.state_dict(), sampler.state_dict()
    restored = store(cell=cell)
    restored.load_state_dict(fifo_state)
    restored_sampler = RecurrentUniformSampler(12)
    restored_sampler.load_state_dict(rng_state)
    batch.observations.zero_()
    batch.reset.zero_()
    carry[0].fill_(-1)
    fifo_state["items"][0]["row"]["observations"].zero_()
    rng_state["generator"].zero_()

    expected = sampler.sample(fifo, 2)
    actual = restored_sampler.sample(restored, 2)
    assert actual.fifo_positions == expected.fifo_positions
    assert actual.sequences == expected.sequences
    for name in ("observations", "actions", "rewards", "reset", "learning_mask", "transition_valid", "pre_state"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), global_state)


def test_rejected_sampling_and_rng_restore_leave_private_stream_intact(monkeypatch):
    fifo = store()
    fifo.append_many([row(i) for i in range(3)])
    sampler = RecurrentUniformSampler(19)
    before = sampler.state_dict()["generator"]
    for size in (True, 0, 4):
        with pytest.raises(ValueError, match="sample size"):
            sampler.sample(fifo, size)
    with pytest.raises(ValueError, match="sampler generator"):
        sampler.load_state_dict({"generator": torch.zeros(1, dtype=torch.uint8)})

    def broken_read(_store, _index):
        raise RuntimeError("injected read failure after the draw")

    with monkeypatch.context() as patch:
        patch.setattr(RecurrentReplayStore, "__getitem__", broken_read)
        with pytest.raises(RuntimeError, match="after the draw"):
            sampler.sample(fifo, 2)
    torch.testing.assert_close(sampler.state_dict()["generator"], before)
