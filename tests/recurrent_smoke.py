"""Two-process CPU lifecycle diagnostic and exact state comparison for #27."""
from dataclasses import replace
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.modules["stable_baselines3"] = None
    sys.modules["sb3_contrib"] = None

import torch

from atari_rl.learners import RecurrentLearner
from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic


def assert_equal(actual, expected, path="state"):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            assert_equal(a, b, f"{path}[{i}]")
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    else:
        assert actual == expected, path


def assert_snapshot(actual, expected):
    replay = expected["sections"]["replay"]["state"]
    if replay.keys() == {"items"}:
        sections = dict(actual["sections"])
        native = sections["replay"]["state"]
        assert native["version"] == 1
        sections["replay"] = {**sections["replay"], "state": {"items": native["items"]}}
        actual = {**actual, "sections": sections}
    assert_equal(actual, expected)


def assert_continuation(actual, expected):
    assert_snapshot(actual["after"], expected["after"])
    batch = actual["batch"]
    if expected["after"]["sections"]["replay"]["state"].keys() == {"items"}:
        batch = {name: value for name, value in batch.items() if value is not None}
    assert_equal(batch, expected["batch"], "batch")
    assert_equal({k: v for k, v in actual.items() if k not in ("after", "batch")},
                 {k: v for k, v in expected.items() if k not in ("after", "batch")}, "continuation")


def main(mode, config_path, artifact, cell=None):
    torch.set_num_threads(1)
    config = SmokeConfig.read(config_path)
    if cell is not None:
        config = replace(config, cell=cell)

    def build():
        return build_diagnostic(config)

    if mode == "save":
        learner = build()
        learner.collect(config.learning_starts)
        learner.update(learner.sample_batch())
        learner.collect(config.update_interval)
        learner.update(learner.sample_batch())
        state = learner.state_dict()
    elif mode == "restore":
        receipt = torch.load(artifact, map_location="cpu", weights_only=True)
        state = receipt["state"]
        learner = RecurrentLearner.load_state_dict(state, build=build)
        assert_snapshot(learner.state_dict(), state)
    else:
        raise ValueError("expected save or restore")
    learner.collect(config.update_interval)
    batch = learner.sample_batch()
    loss = learner.update(batch)
    score = learner.evaluate(2)
    continuation = {"batch": vars(batch), "loss": loss, "score": score, "after": learner.state_dict()}
    if mode == "save":
        with Path(artifact).open("xb") as stream:
            torch.save({"state": state, "continuation": continuation}, stream)
    else:
        assert_continuation(continuation, receipt["continuation"])
    print(json.dumps({
        "mode": mode, "saved": state["learner_counters"], "after": vars(learner.counters),
        "cell": config.cell, "next_loss": loss, "score": score,
        "online_tensors": len(state["online_network_state"]),
        "target_tensors": len(state["target_network_state"]),
        "adam_slots": len(state["optimizer_state"]["state"]),
        "replay_size": state["sections"]["replay"]["size"],
    }, allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
