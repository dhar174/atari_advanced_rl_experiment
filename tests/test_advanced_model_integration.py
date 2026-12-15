"""Exercise the native model through the #27 lifecycle and reconstruction hooks."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from advanced_smoke import build, small
from atari_rl.learners import RecurrentLearner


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
