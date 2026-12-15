from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from atari_rl.learners import RecurrentLearner
from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic
from recurrent_smoke import assert_equal


CONFIG_PATH = Path(__file__).parents[1] / "configs/recurrent_smoke.toml"
CONFIG = SmokeConfig.read(CONFIG_PATH)


def build():
    return build_diagnostic(CONFIG)


def trained():
    learner = build()
    learner.collect(CONFIG.learning_starts)
    learner.update(learner.sample_batch())
    return learner


def test_empty_then_initialized_round_trip_and_independent_snapshots():
    empty = build().state_dict()
    assert_equal(RecurrentLearner.load_state_dict(empty, build=build).state_dict(), empty)
    source = trained()
    state = source.state_dict()
    assert any(not torch.equal(value, state["target_network_state"][key])
               for key, value in state["online_network_state"].items())
    assert len(state["optimizer_state"]["state"]) == len(list(source.online.parameters()))
    for slot in state["optimizer_state"]["state"].values():
        assert slot["step"] == 1 and slot["exp_avg"].abs().sum() > 0
    sections = state["sections"]
    for name in ("fixed_prior", "scaler"):
        assert sections[name]["status"] == "inapplicable"
    assert sections["rng"]["coverage"] == "sampler.generator"
    assert sections["environment"]["status"] == "not_captured"
    saved = deepcopy(state)
    restored = RecurrentLearner.load_state_dict(state, build=build)
    assert_equal(restored.state_dict(), saved)
    for learner in (source, restored):
        learner.collect(CONFIG.capacity + 1)
        learner.update(learner.sample_batch())
        assert_equal(state, saved)
    assert_equal(source.state_dict(), restored.state_dict())
    assert len(restored.replay) == CONFIG.capacity


@pytest.mark.parametrize("corrupt,reason", [
    (lambda s: s.pop("state_version"), "state_version"),
    (lambda s: s.update(state_version=99), "state_version"),
    (lambda s: s["model_spec"].update(adapter="assault_sb3_dqn"), "specification"),
    (lambda s: s.pop("target_network_state"), "target_network_state"),
    (lambda s: s["online_network_state"].update({"value.weight": torch.zeros(1)}), "online"),
    (lambda s: s["target_network_state"]["value.bias"].fill_(float("nan")), "target"),
    (lambda s: s["optimizer_state"]["state"][0].pop("exp_avg"), "exp_avg"),
    (lambda s: s["optimizer_state"]["state"][0].update(exp_avg_sq=torch.zeros(1)), "exp_avg_sq"),
    (lambda s: s["optimizer_state"]["param_groups"][0].update(lr=1.0), "Adam"),
    (lambda s: s["learner_counters"].update(optimizer_updates=-1), "counters"),
    (lambda s: s["learner_counters"].update(burn_in_positions=1), "counters"),
    (lambda s: s["learner_counters"].update(real_agent_decisions=0), "counters"),
    (lambda s: s["sections"]["schedules"]["state"].update(last_update_at=0), "schedule"),
    (lambda s: s["sections"]["sampler"].pop("state"), "state"),
    (lambda s: s["sections"]["replay"]["state"]["items"].pop(), "replay size"),
    (lambda s: s["sections"]["replay"]["state"]["items"][0]["actions"].fill_(99), "replay"),
    (lambda s: s["sections"]["scaler"].update(status="present"), "coverage"),
])
def test_corruption_is_rejected_without_mutating_source(corrupt, reason):
    source = trained()
    before = source.state_dict()
    state = source.state_dict()
    corrupt(state)
    with pytest.raises(ValueError, match=reason):
        RecurrentLearner.load_state_dict(state, build=build)
    assert_equal(source.state_dict(), before)


def test_incompatible_reconstruction_config():
    with pytest.raises(ValueError, match="configuration"):
        RecurrentLearner.load_state_dict(trained().state_dict(),
                                         build=lambda: build_diagnostic(replace(CONFIG, cell="gru")))


def test_independent_interpreters_without_sb3(tmp_path):
    script = Path(__file__).with_name("recurrent_smoke.py")
    results = []
    for mode in ("save", "restore"):
        process = subprocess.run(
            [sys.executable, str(script), mode, str(CONFIG_PATH), str(tmp_path / "state.pt")],
            cwd=tmp_path, capture_output=True, text=True, timeout=90,
        )
        assert process.returncode == 0, process.stderr
        result = json.loads(process.stdout)
        assert result.pop("mode") == mode
        assert result["saved"]["optimizer_updates"] == 2
        assert result["after"]["optimizer_updates"] == 3
        assert result["adam_slots"] > 0
        results.append(result)
    assert results[0] == results[1]
