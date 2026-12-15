"""Exercise the native model through the #27 lifecycle and reconstruction hooks."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from advanced_smoke import build, small, step
from atari_rl.learners import RecurrentLearner
from recurrent_smoke import assert_equal


@pytest.fixture
def match_restore_worker_threads():
    # The subprocess worker uses one thread for exact floating-point comparisons.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
def test_fresh_process_image_continuation(tmp_path, cell):
    script = Path(__file__).with_name("advanced_smoke.py")
    checkpoint = tmp_path / "image-state.pt"
    results = []
    for mode in ("save", "restore"):
        run = subprocess.run([sys.executable, str(script), mode, cell, str(checkpoint)],
                             check=True, timeout=120, capture_output=True, text=True)
        info = json.loads(run.stdout)
        assert info.pop("mode") == mode
        assert info["cell"] == cell
        assert info["input"] == [3, 5, 4, 84, 84]
        assert info["sampled_observations"] == [3, 5, 4, 84, 84]
        assert info["output"] == [3, 5, 2, 4, 7]
        assert info["counters"]["optimizer_updates"] == 2
        assert info["target_unchanged"]
        components = info["components"]
        assert set(components) == {"vision_encoder", "memory_core", "value_head"}
        assert info["adam_slots"] == sum(c["tensors"] for c in components.values())
        results.append(info)
    assert results[0] == results[1]


def test_raw_pixel_replay_update_and_restore():
    config = replace(small(), encoding="raw_uint8")
    original = build(config)
    first = step(original, original.schedule.learning_starts)
    assert first["batch"]["observations"].dtype == torch.uint8
    assert first["batch"]["observations"].shape == (3, 5, 4, 84, 84)
    restored = RecurrentLearner.load_state_dict(first["after"], build=lambda: build(config))
    assert_equal(step(restored, 1), step(original, 1))


def test_legacy_flat_image_continuation_then_versioned_restore(tmp_path, match_restore_worker_threads):
    script = Path(__file__).with_name("advanced_smoke.py")
    config = small()
    source = build(config, image_replay=False)
    legacy = step(source, source.schedule.learning_starts)["after"]

    def old_layout(checkpoint):
        sections = dict(checkpoint["sections"])
        replay = sections["replay"]
        sections["replay"] = {**replay, "state": {"items": replay["state"]["items"]}}
        return {**checkpoint, "sections": sections}

    legacy = old_layout(legacy)
    restored = RecurrentLearner.load_state_dict(legacy, build=lambda: build(config, image_replay=False))
    versioned = restored.state_dict()
    assert versioned["sections"]["replay"]["state"]["spec"]["observation_shape"] == (28224,)
    expected = step(restored, 1)
    old_expected = {**expected, "after": old_layout(expected["after"]),
                    "batch": {key: value for key, value in expected["batch"].items() if value is not None}}
    for tag, state, continuation in (("legacy", legacy, old_expected), ("native", versioned, expected)):
        checkpoint = tmp_path / f"{tag}-state.pt"
        torch.save({"state": state, "continuation": continuation}, checkpoint)
        run = subprocess.run([sys.executable, str(script), "restore", "LSTM", str(checkpoint)],
                             check=True, timeout=120, capture_output=True, text=True)
        info = json.loads(run.stdout)
        assert info["sampled_observations"] == [3, 5, 28224]
        assert info["next_loss"] == expected["loss"]


def test_reject_configuration_mismatch_and_missing_noise():
    config = small()
    learner = build(config)
    state = learner.state_dict()
    assert "vision_encoder.0.coord_conv.freq_bands" in state["online_network_state"]
    assert "vision_encoder.0.coord_conv.freq_bands" not in state["optimizer_bindings"][0]
    # Identical parameter shapes, different construction settings.
    state["config"]["model"]["value"]["sigma_init"] = 0.2
    with pytest.raises(ValueError, match="configuration"):
        RecurrentLearner.load_state_dict(state, build=lambda: build(config))
    state = learner.state_dict()
    del state["target_network_state"]["value_head.trunk.0.weight_eps"]
    with pytest.raises(ValueError, match="target"):
        RecurrentLearner.load_state_dict(state, build=lambda: build(config))
