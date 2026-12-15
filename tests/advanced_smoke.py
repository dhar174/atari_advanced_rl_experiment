"""Bounded native CPU reconstruction. Synthetic regression only, with SB3 blocked."""
from dataclasses import asdict, replace
import json
from math import prod
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.modules["stable_baselines3"] = None
    sys.modules["sb3_contrib"] = None

import torch

from atari_rl.learners import RecurrentLearner
from atari_rl.learners.diagnostic import SmokeConfig
from atari_rl.learners.recurrent_learner import Schedule
from atari_rl.models import AdvancedModelConfig, build_advanced_model, build_model_pair
from atari_rl.replay import Sequence, SequenceSpec, SequenceStore, UniformSampler
from recurrent_smoke import assert_continuation, assert_equal, assert_snapshot


CONFIGS = Path(__file__).parents[1] / "configs"
FULL = AdvancedModelConfig.read(CONFIGS / "advanced_model.toml")


def small(cell="LSTM", learned=True, dueling=True):
    # Keep all visual stages, reduce widths and turn off dropout for exact continuation.
    return replace(
        FULL, encoding="unit_float32",
        vision=replace(FULL.vision, features_dim=16, d_model=16, num_heads=2, ff_dim=32,
                       residual_dropout=0., attention_dropout=0., attention_mlp_dropout=0.),
        memory=replace(FULL.memory, cell=cell, hidden_size=11, layers=2, learnable_init=learned),
        value=replace(FULL.value, hidden_dims=(13,), ensemble_size=2, quantiles=7, dueling=dueling),
    )


def build(config, *, image_replay=True):
    smoke = replace(SmokeConfig.read(CONFIGS / "recurrent_smoke.toml"),
                    input_size=prod(config.chw), actions=config.value.actions,
                    hidden_size=config.memory.hidden_size, cell=config.memory.cell.lower())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(smoke.seed)
        online, target = build_model_pair(config)
    raw_pixels = config.encoding == "raw_uint8"
    spec = SequenceSpec(capacity=smoke.capacity, sequence_length=smoke.sequence_length,
                        observation_shape=config.chw if image_replay else (smoke.input_size,),
                        observation_dtype="uint8" if raw_pixels else "float32", actions=smoke.actions)

    def images(index):
        pixels = torch.arange(smoke.sequence_length * smoke.input_size)
        pixels = ((pixels + 17 * index) % 256).reshape(smoke.sequence_length, *config.chw)
        return pixels.to(torch.uint8) if raw_pixels else pixels.float() / 255

    def collect(model, index):
        obs = images(index)
        q, _ = model(obs.unsqueeze(0))
        actions = q[0].mean((1, 3)).argmax(-1)
        return Sequence(obs if image_replay else obs.flatten(1), actions), len(actions)

    def predict(model, batch):
        obs = batch.observations
        return model(obs if image_replay else obs.unflatten(-1, config.chw))[0]

    def targets(model, batch):
        offsets = torch.linspace(-1., 1., smoke.actions).unsqueeze(-1)
        return predict(model, batch) + offsets

    def loss(model, batch, expected):
        error = predict(model, batch) - expected
        return error[batch.learning_mask].square().mean()

    def evaluate(model, count):
        independent = torch.stack([images(-i - 1) for i in range(count)])
        return model(independent)[0].mean().item()

    return RecurrentLearner(
        model_spec=config.model_spec, config={"model": asdict(config), "smoke": asdict(smoke)},
        online=online, target=target,
        optimizer=torch.optim.Adam((p for p in online.parameters() if p.requires_grad), lr=smoke.learning_rate),
        replay=SequenceStore(spec, allow_legacy=not image_replay),
        sampler=UniformSampler(smoke.seed), batch_size=smoke.batch_size,
        schedule=Schedule(smoke.learning_starts, smoke.update_interval), collector=collect,
        evaluator=evaluate, targets=targets, loss=loss, gradient_policy="dense",
    )


def step(learner, count):
    assert not learner.can_update()
    learner.collect(count)
    assert learner.can_update()
    batch = learner.sample_batch()
    before = learner.state_dict()
    loss = learner.update(batch)
    assert_equal(learner.target.state_dict(), before["target_network_state"])
    evidence = {}
    for name, component in learner.online.named_children():
        params = {k: p for k, p in component.named_parameters() if p.requires_grad}
        gradients = sum(bool(p.grad.abs().sum()) for p in params.values())
        changed = sum(not torch.equal(p, before["online_network_state"][f"{name}.{k}"])
                      for k, p in params.items())
        assert gradients and changed, name
        assert all(p in learner.optimizer.state and torch.isfinite(p.grad).all() for p in params.values())
        evidence[name] = dict(parameters=sum(p.numel() for p in component.parameters()),
                              buffers=sum(b.numel() for b in component.buffers()),
                              tensors=len(params), nonzero_gradients=gradients, changed=changed)
    for index, head in enumerate(learner.online.value_head.heads):
        prefix = f"value_head.heads.{index}"
        assert any(
            p.grad.abs().sum() > 0
            and not torch.equal(p, before["online_network_state"][f"{prefix}.{name}"])
            for name, p in head.named_parameters()
        ), f"no parameter update for ensemble member {index}"
    return dict(batch=vars(batch), loss=loss, score=learner.evaluate(), after=learner.state_dict(),
                evidence=evidence)


def main(mode, cell, path):
    torch.set_num_threads(1)
    config = small(cell, learned=cell == "LSTM", dueling=cell == "LSTM")
    image_replay = True
    if mode == "save":
        if cell == "LSTM":
            with torch.no_grad():
                full = build_advanced_model(FULL).eval()
                q, _ = full(torch.zeros(1, *FULL.chw, dtype=torch.uint8))
                assert q.shape == (1, 1, 10, 4, 200) and torch.isfinite(q).all()
                del full
        learner = build(config)
        # Deliberately differ from the fresh builder's noise, reproducibly.
        torch.random.default_generator.manual_seed(learner.config["smoke"]["seed"])
        learner.online.reset_noise()
        state = step(learner, learner.schedule.learning_starts)["after"]
    elif mode == "restore":
        receipt = torch.load(path, weights_only=True, map_location="cpu")
        state = receipt["state"]
        assert AdvancedModelConfig.from_dict(state["config"]["model"]) == config
        replay = state["sections"]["replay"]["state"]
        if replay.keys() == {"items"}:
            image_replay = False
        else:
            shape = replay["spec"]["observation_shape"]
            if shape not in (config.chw, (prod(config.chw),)):
                raise ValueError("unsupported observation shape for the image replay diagnostic")
            image_replay = shape == config.chw
        learner = RecurrentLearner.load_state_dict(state, build=lambda: build(config, image_replay=image_replay))
        assert_snapshot(learner.state_dict(), state)
    else:
        raise ValueError("expected save or restore")

    continuation = step(learner, learner.schedule.update_interval)
    if mode == "save":
        with Path(path).open("xb") as stream:
            torch.save(dict(state=state, continuation=continuation), stream)
    else:
        assert_continuation(continuation, receipt["continuation"])
    stored_shape = list(continuation["batch"]["observations"].shape)
    batch = continuation["batch"]["observations"]
    if not image_replay:
        batch = batch.unflatten(-1, config.chw)
    with torch.no_grad():
        q, _ = learner.online.eval()(batch)
    assert q.shape == (3, 5, 2, 4, 7)
    print(json.dumps(dict(mode=mode, cell=cell, config=learner.config, input=list(batch.shape),
                          sampled_observations=stored_shape,
                          output=list(q.shape), next_loss=continuation["loss"], score=continuation["score"],
                          counters=vars(learner.counters), components=continuation["evidence"],
                          adam_slots=len(learner.optimizer.state), target_unchanged=True), allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
