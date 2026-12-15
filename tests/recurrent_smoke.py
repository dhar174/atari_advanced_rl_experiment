"""Two-process CPU lifecycle diagnostic and exact state comparison for #27."""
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


def main(mode, config_path, artifact):
    torch.set_num_threads(1)
    config = SmokeConfig.read(config_path)

    def build():
        return build_diagnostic(config)

    if mode == "save":
        learner = build()
        learner.collect(config.learning_starts)
        learner.update(learner.sample_batch())
        learner.collect(config.update_interval)
        learner.update(learner.sample_batch())
        state = learner.state_dict()
        with Path(artifact).open("xb") as stream:
            torch.save(state, stream)
    elif mode == "restore":
        state = torch.load(artifact, map_location="cpu", weights_only=True)
        learner = RecurrentLearner.load_state_dict(state, build=build)
        assert_equal(learner.state_dict(), state)
    else:
        raise ValueError("expected save or restore")
    learner.collect(config.update_interval)
    loss = learner.update(learner.sample_batch())
    print(json.dumps({
        "mode": mode, "saved": state["learner_counters"], "after": vars(learner.counters),
        "next_loss": loss, "score": learner.evaluate(2),
        "online_tensors": len(state["online_network_state"]),
        "target_tensors": len(state["target_network_state"]),
        "adam_slots": len(state["optimizer_state"]["state"]),
        "replay_size": state["sections"]["replay"]["size"],
    }, allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
