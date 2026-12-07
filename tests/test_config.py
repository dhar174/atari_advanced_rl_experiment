from pathlib import Path
import re
import tomllib
from types import SimpleNamespace

import pytest

from atari_rl.config import load_config


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "assault.toml"


def set_config_value(text, section, key, literal):
    marker = f"[{section}]\n"
    prefix, separator, rest = text.partition(marker)
    assert separator, section
    body, following, tail = rest.partition("\n[")
    body, count = re.subn(rf"(?m)^{re.escape(key)}\s*=.*$", f"{key} = {literal}", body)
    if not count:
        body = f"{key} = {literal}\n{body}"
    return prefix + separator + body + following + tail


@pytest.mark.parametrize("section,key,literal,error", [
    ("environment", "coord_mode", '"linear"', r"environment\.coord_mode.*\[model\]"),
    ("protocol.legacy", "coord_num_freq", "1", r"protocol\.legacy\.coord_num_freq.*\[model\]"),
    ("budget.smoke", "coord_normalize", "false", r"budget\.smoke\.coord_normalize.*\[model\]"),
    ("model", "learning_rate", "0.01", r"model\.learning_rate"),
    ("dqn", "n_step", "3", r"dqn\.n_step"),
    ("dqn", "buffer_size", "128", r"dqn\.buffer_size"),
    ("dqn", "policy_kwargs", "{}", r"dqn\.policy_kwargs"),
    ("environment", "repeat", "4.0", "repeat"),
    ("environment", "frameskip", "true", "frameskip"),
    ("environment", "screen_size", "84.0", "screen_size"),
    ("environment", "frame_stack", "4.0", "frame_stack"),
    ("environment", "full_action_space", "0", "full_action_space"),
    ("environment", "max_ale_frames", "0", "max_ale_frames"),
    ("environment", "max_ale_frames", "27.0", "max_ale_frames"),
    ("environment", "rom_sha256", '"not-a-sha"', "rom_sha256"),
    ("protocol.legacy", "env_id", '""', "env_id"),
    ("protocol.legacy", "sticky_probability", "false", "sticky_probability"),
    ("protocol.legacy", "sticky_probability", "nan", "sticky_probability"),
    ("model", "use_rnn", "0", "use_rnn"),
    ("model", "rnn_type", '"LTSM"', "rnn_type"),
    ("model", "p_dropout", "true", "p_dropout"),
    ("dqn", "n_steps", "0", "n_steps"),
    ("dqn", "n_steps", "2.0", "n_steps"),
    ("dqn", "n_steps", "true", "n_steps"),
    ("dqn", "n_steps", "513", r"n_steps.*buffer_size"),
    ("dqn", "gradient_steps", "0", "gradient_steps"),
    ("dqn", "gradient_steps", "-2", "gradient_steps"),
    ("dqn", "gradient_steps", "1.0", "gradient_steps"),
    ("dqn", "gamma", "nan", "gamma"),
    ("dqn", "gamma", "-0.1", "gamma"),
    ("dqn", "tau", "1.1", "tau"),
    ("dqn", "learning_rate", "inf", "learning_rate"),
    ("dqn", "learning_rate", '"fast"', "learning_rate"),
    ("dqn", "max_grad_norm", "-1", "max_grad_norm"),
    ("dqn", "exploration_initial_eps", "1.5", "exploration_initial_eps"),
    ("dqn", "exploration_final_eps", "-0.2", "exploration_final_eps"),
    ("dqn", "exploration_fraction", "true", "exploration_fraction"),
    ("dqn", "batch_size", "32.0", "batch_size"),
    ("dqn", "target_update_interval", "0", "target_update_interval"),
    ("dqn", "optimize_memory_usage", "1", "optimize_memory_usage"),
    ("dqn", "optimize_memory_usage", "true", r"optimize_memory_usage.*timeout"),
    ("dqn", "replay_buffer_kwargs", "{handle_timeout_termination = false}", "handle_timeout_termination"),
    ("dqn", "replay_buffer_kwargs", "{handle_timeout_termination = 1}", "handle_timeout_termination"),
    ("dqn", "replay_buffer_kwargs", "{n_steps = 4}", r"replay_buffer_kwargs\.n_steps"),
    ("budget.smoke", "buffer_size", "31", r"buffer_size.*batch_size"),
    ("budget.smoke", "buffer_size", "512.0", "buffer_size"),
    ("budget.smoke", "learning_starts", "false", "learning_starts"),
    ("budget.smoke", "learning_starts", "32.0", "learning_starts"),
    ("budget.smoke", "learning_starts", "64", r"learning_starts.*decisions"),
])
def test_invalid_toml_fails_before_run_or_environment(tmp_path, monkeypatch, section, key, literal, error):
    from atari_rl import __main__ as cli, training

    config = tmp_path / "invalid.toml"
    config.write_text(set_config_value(CONFIG.read_text(), section, key, literal))
    output = tmp_path / "run"

    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid config reached run or environment setup")

    monkeypatch.setattr(cli, "Run", unexpected)
    monkeypatch.setattr(training, "make_env", unexpected)
    args = SimpleNamespace(config=config, protocol="legacy", budget="smoke", output=output,
                           seed=42, tensorboard=False, profile_options=None)
    with pytest.raises(ValueError, match=error):
        cli.run_command(args)
    assert not output.exists()


def test_unregistered_env_id_fails_before_run_creation(tmp_path):
    from atari_rl.__main__ import run_command

    env_id = "ALE/DoesNotExist-v5"
    config = tmp_path / "unknown_env.toml"
    config.write_text(set_config_value(CONFIG.read_text(), "protocol.modern", "env_id", f'"{env_id}"'))
    output = tmp_path / "run"
    args = SimpleNamespace(config=config, protocol="modern", budget="smoke", output=output,
                           seed=42, tensorboard=False, profile_options=None)

    with pytest.raises(ValueError, match=rf"env_id.*{env_id}"):
        run_command(args)
    assert not output.exists()


@pytest.mark.parametrize("profile,sticky", [("legacy", 0), ("modern", 0.25)])
@pytest.mark.parametrize("budget", ["smoke", "reference"])
def test_pinned_defaults_resolve_for_both_profiles_and_budgets(profile, sticky, budget):
    settings = tomllib.loads(CONFIG.read_text())
    config = load_config(CONFIG, profile, budget)
    assert config["protocol"] == {**settings["environment"], **settings["protocol"][profile]}
    assert config["protocol"]["sticky_probability"] == sticky
    assert config["budget"] == settings["budget"][budget]
    assert config["model"] == settings["model"]
    assert config["dqn"] == settings["dqn"]
    assert config["coordinate_encoding"]["position_channels"] == 16


def test_valid_nondefaults_resolve_at_their_configured_values(tmp_path):
    text = CONFIG.read_text()
    for section, key, literal in [
        ("protocol.modern", "max_ale_frames", "27"), ("environment", "noop_max", "0"),
        ("model", "coord_mode", '"linear"'), ("model", "coord_num_freq", "1"),
        ("model", "coord_normalize", "false"), ("dqn", "n_steps", "3"),
        ("dqn", "gradient_steps", "-1"), ("dqn", "tau", "0.5"),
        ("dqn", "exploration_initial_eps", "0"), ("dqn", "exploration_final_eps", "1"),
        ("dqn", "replay_buffer_kwargs", "{handle_timeout_termination = true}"),
    ]:
        text = set_config_value(text, section, key, literal)
    path = tmp_path / "nondefaults.toml"
    path.write_text(text)
    config = load_config(path, "modern", "smoke")
    assert config["protocol"]["max_ale_frames"] == 27 and config["protocol"]["noop_max"] == 0
    assert config["coordinate_encoding"] == {"mode": "linear", "num_freq": 1, "normalize": False, "position_channels": 2}
    dqn = config["dqn"]
    assert (dqn["n_steps"], dqn["gradient_steps"], dqn["tau"]) == (3, -1, 0.5)
    assert (dqn["exploration_initial_eps"], dqn["exploration_final_eps"]) == (0, 1)
    assert dqn["replay_buffer_kwargs"] == {"handle_timeout_termination": True}
