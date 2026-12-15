from dataclasses import replace
from pathlib import Path

import pytest
import torch

from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic
from atari_rl.learners.recurrent_learner import RecurrentLearner
from gate1_oracles import assert_updates
from recurrent_smoke import assert_equal


CONFIG = SmokeConfig.read(Path(__file__).parents[1] / "configs/recurrent_smoke.toml")


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("size", [1, 3])
def test_real_recurrent_update_and_ownership(cell, size):
    rng = torch.get_rng_state()
    learner = build_diagnostic(replace(CONFIG, cell=cell, batch_size=size))
    assert torch.equal(rng, torch.get_rng_state())
    assert isinstance(learner.online.memory, torch.nn.LSTM if cell == "lstm" else torch.nn.GRU)
    online = list(learner.online.parameters())
    target = list(learner.target.parameters())
    params = [p for group in learner.optimizer.param_groups for p in group["params"]]
    assert len(params) == len(online) == len({id(p) for p in params})
    assert {id(p) for p in params} == {id(p) for p in online}
    assert not {p.data_ptr() for p in online} & {p.data_ptr() for p in target}
    assert all(not p.requires_grad for p in target)
    assert not learner.target.training
    before = [p.detach().clone() for p in online + target]
    assert learner.collect(3) == 15
    batch = learner.sample_batch()
    assert batch.observations.shape == (size, 5, 4)
    assert learner.online(batch.observations).shape == (size, 5, 3)
    events = []
    learner.metrics = lambda name, values: events.append((name, values))
    assert learner.update(batch) == pytest.approx(1.0)
    assert_updates(online, target, before)
    assert all(p.grad is None for p in target)
    assert len(learner.optimizer.state) == len(online)
    assert learner.counters.sampled_transitions == size * 5
    assert learner.counters.sampled_valid_learning_positions == size * 5
    assert learner.counters.burn_in_positions == 0
    assert learner.counters.optimizer_updates == 1
    assert events == [("update", {"loss": pytest.approx(1.0)})]
    assert type(events[0][1]["loss"]) is float


def test_readiness_schedule_and_sampling_do_not_fake_updates():
    learner = build_diagnostic(replace(CONFIG, update_interval=2))
    with pytest.raises(RuntimeError, match="not ready"):
        learner.sample_batch()
    learner.collect(2)
    assert not learner.can_update()
    learner.collect()
    assert learner.can_update()
    batch = learner.sample_batch()
    assert learner.can_update() and learner.counters.optimizer_updates == 0
    learner.update(batch)
    with pytest.raises(RuntimeError, match="not ready"):
        learner.update(batch)
    learner.collect()
    assert not learner.can_update()
    learner.collect()
    assert learner.can_update()
    learner.update(learner.sample_batch())
    assert learner.counters.optimizer_updates == 2
    assert learner.counters.real_agent_decisions == 25
    assert learner.counters.sampled_transitions == 30


@pytest.mark.parametrize("failure", ["alias", "wrong_optimizer", "missing_parameter", "module"])
def test_invalid_ownership_rejected(failure):
    learner = build_diagnostic(CONFIG)
    if failure == "alias":
        learner.target.value.weight = learner.online.value.weight
    if failure == "module":
        learner.online.dropout = learner.target.dropout = torch.nn.Dropout()
    params = list(learner.online.parameters())
    if failure == "wrong_optimizer":
        params.extend(learner.target.parameters())
    if failure == "missing_parameter":
        params.pop()
    with pytest.raises(ValueError, match="storage|optimizer|module"):
        RecurrentLearner(
            **{k: v for k, v in vars(learner).items() if k not in ("counters", "optimizer")},
            optimizer=torch.optim.Adam(params),
        )


@pytest.mark.parametrize("failure", [
    "mask", "shape", "empty", "action", "loss", "step", "targets", "disconnected", "gradient",
    "overflow", "inactive", "partial",
])
def test_invalid_update_does_not_advance_schedule_or_leave_wrong_modes(failure):
    learner = build_diagnostic(CONFIG)
    learner.collect(3)
    learner.online.eval()
    learner.online.memory.train()
    batch = learner.sample_batch()
    before = learner.state_dict()

    def fail(*args):
        raise RuntimeError("injected failure")

    if failure == "mask":
        batch.burn_in_mask.fill_(True)
    elif failure == "shape":
        batch.actions = batch.actions[:, :-1]
    elif failure == "empty":
        batch.learning_mask.zero_()
    elif failure == "loss":
        learner.loss = lambda *args: torch.tensor(float("nan"))
    elif failure == "action":
        batch.actions[0, 0] = CONFIG.actions
    elif failure == "disconnected":
        learner.loss = lambda *args: torch.tensor(1., requires_grad=True)
    elif failure == "gradient":
        learner.online.value.bias.register_hook(lambda grad: grad * float("nan"))
    elif failure == "overflow":
        learner.online.value.bias.register_hook(lambda grad: torch.full_like(grad, 3.3e35))
    elif failure == "inactive":
        learner.gradient_policy = "active"
        learner.loss = lambda *args: torch.tensor(1., requires_grad=True)
        before = learner.state_dict()
    elif failure == "partial":
        learner.loss = lambda model, *_: model.value.bias.sum()
    elif failure == "step":
        learner.optimizer.step = fail
    else:
        learner.targets = fail
    with pytest.raises((ValueError, RuntimeError), match="overlap|observations|positions|finite|injected|gradient|action"):
        learner.update(batch)
    assert learner.can_update()
    assert not learner.online.training and learner.online.memory.training
    assert not learner.target.training
    assert_equal(learner.state_dict(), before)


@pytest.mark.parametrize("field", ["batch_size", "learning_starts", "update_interval"])
@pytest.mark.parametrize("value", [True, 1.5])
def test_invalid_constructor_counts(field, value):
    learner = build_diagnostic(CONFIG)
    inputs = {k: v for k, v in vars(learner).items() if k != "counters"}
    if field == "batch_size":
        inputs[field] = value
    else:
        setattr(inputs["schedule"], field, value)
    with pytest.raises(ValueError, match=field):
        RecurrentLearner(**inputs)


@pytest.mark.parametrize("setting,value", [
    ("lr", 1e300), ("eps", 0.), ("eps", 1e-100), ("weight_decay", 1e25),
])
def test_unsafe_adam_step_fails_before_mutation(setting, value):
    learner = build_diagnostic(CONFIG)
    learner.collect(3)
    learner.update(learner.sample_batch())
    learner.collect()
    batch = learner.sample_batch()
    before = learner.state_dict()
    group = learner.optimizer.param_groups[0]
    original = group[setting]
    group[setting] = value
    with pytest.raises(ValueError, match="Adam"):
        learner.update(batch)
    group[setting] = original
    assert_equal(learner.state_dict(), before)


def test_cached_target_graph_is_detached():
    learner = build_diagnostic(CONFIG)
    learner.collect(3)
    batch = learner.sample_batch()
    producer = torch.tensor(2.0, requires_grad=True)
    cached = learner.target(batch.observations) * producer
    learner.targets = lambda *_: cached
    learner.update(batch)
    assert producer.grad is None


def test_injected_targets_loss_and_mask_accounting():
    learner = build_diagnostic(CONFIG)
    learner.collect(3)
    original = learner.sampler.sample
    calls = []

    def sample(replay, size):
        batch = original(replay, size)
        batch.learning_mask[:, 0] = False
        batch.burn_in_mask[:, 0] = True
        return batch

    def targets(model, batch):
        assert model is learner.target and not model.training and not torch.is_grad_enabled()
        calls.append("target")
        return model(batch.observations) + 2

    def loss(model, batch, values):
        assert model is learner.online and model.training and torch.is_grad_enabled()
        calls.append("loss")
        return (model(batch.observations) - values).square().mean()

    learner.sampler.sample, learner.targets, learner.loss = sample, targets, loss
    assert learner.update(learner.sample_batch()) == pytest.approx(4.0)
    assert calls == ["target", "loss"]
    assert learner.counters.sampled_valid_learning_positions == 12
    assert learner.counters.burn_in_positions == 3


def test_evaluation_isolation_and_failure():
    learner = build_diagnostic(CONFIG)
    learner.collect(3)
    learner.update(learner.sample_batch())
    before = learner.state_dict()
    assert 0 <= learner.evaluate(2) <= 1
    assert_equal(learner.state_dict(), before)

    def fail(model, sequences):
        assert not model.training and not torch.is_grad_enabled()
        raise RuntimeError("evaluation failed")

    learner.evaluator = fail
    with pytest.raises(RuntimeError, match="evaluation failed"):
        learner.evaluate()
    assert learner.online.training and not learner.target.training
    assert_equal(learner.state_dict(), before)


def test_failed_collection_counts_only_committed_sequences():
    learner = build_diagnostic(CONFIG)
    collect = learner.collector

    def fail_second(model, index):
        if index == 1:
            raise RuntimeError("collection failed")
        return collect(model, index)

    learner.collector = fail_second
    with pytest.raises(RuntimeError, match="collection failed"):
        learner.collect(3)
    assert learner.online.training
    assert len(learner.replay) == learner.counters.collected_sequences == 1
    assert learner.counters.real_agent_decisions == 5


@pytest.mark.parametrize("override", [
    {"cell": "typo"}, {"capacity": 1}, {"learning_rate": float("nan")},
    {"sequence_length": True}, {"update_interval": 0},
])
def test_invalid_config(override):
    with pytest.raises(ValueError):
        replace(CONFIG, **override)
