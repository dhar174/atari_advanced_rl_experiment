import pytest
import torch

from atari_rl.counters import (
    FrameCounter, counter_window, dense_snapshot, observe_optimizer, sequence_positions,
)


@pytest.mark.parametrize('lanes,ratio', [(1, 1 / 4), (16, 1 / 64)])
def test_four_vector_steps_and_one_update(lanes, ratio):
    base = dense_snapshot(decisions=0, lanes=lanes, frames=0, updates=0, transitions=0)
    final = dense_snapshot(decisions=4 * lanes, lanes=lanes, frames=13 * lanes, updates=1, transitions=32)
    window = counter_window(base, final, 2_000_000_000)
    assert window['counts']['vector_steps'] == 4
    assert window['counts']['emulator_frames'] == 13 * lanes
    assert window['counts']['sampled_valid_learning_positions'] == 32
    assert window['counts']['burn_in_positions'] == 0
    assert window['counts']['evaluation_decisions'] is None
    assert window['rates']['real_agent_decisions_per_second'] == 2 * lanes
    assert window['rates']['vector_steps_per_second'] == 2
    assert window['rates']['optimizer_updates_per_real_decision'] == ratio
    assert window['rates']['sampled_transitions_per_real_decision'] == 32 * ratio


def test_unknown_and_zero_denominators_are_not_fabricated():
    only = dense_snapshot(decisions=0, lanes=1, frames=None, updates=0, transitions=None)
    window = counter_window(only, only, 0)
    assert window['counts']['sampled_transitions'] is None
    assert window['rates']['emulator_frames_per_second'] is None
    assert window['rates']['real_agent_decisions_per_second'] is None
    assert window['rates']['optimizer_updates_per_real_decision'] is None
    assert window['rate_unavailability']['real_agent_decisions_per_second'] == 'zero_elapsed_time'


def test_ale_frames_sum_actual_frames_across_lanes_and_resets():
    reads = [100, 3]
    counter = FrameCounter([lambda i=i: reads[i] for i in range(2)])
    reads[:] = [107, 17]
    assert counter.read() == 21
    reads[:] = [111, 20]
    assert counter.read() == 28
    reads[:] = [0, 21]
    assert counter.read() is None


def test_optimizer_hook_counts_only_completed_calls_and_removes_itself():
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([param], lr=.1)
    with observe_optimizer(opt) as updates:
        param.grad = torch.ones(1)
        opt.step()
        with pytest.raises(ValueError, match='abort'):
            opt.step(lambda: (_ for _ in ()).throw(ValueError('abort')))
        assert updates.completed == 1
    opt.step()
    assert updates.completed == 1


def test_sequence_position_masks_distinguish_learning_and_burn_in():
    learning = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 0]], dtype=torch.bool)
    burn_in = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
    assert sequence_positions(learning, burn_in) == (3, 3)
    with pytest.raises(ValueError, match='overlap'):
        sequence_positions(learning, burn_in | learning)
