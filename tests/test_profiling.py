from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.dqn import dqn
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from atari_rl.artifacts import Run, digest
from atari_rl.__main__ import main
from atari_rl.config import load_config, seeds_for
from atari_rl.profiling import ProfileOptions, StageProfiler, instrument_dqn, stage_timer
from atari_rl.resources import MemoryBackend, ResourceTelemetry
from atari_rl.training import LossLogger, build_model, seed_process, train_reference


CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"


class Clock:
    def __init__(self):
        self.time = 0

    def __call__(self):
        return self.time

    def advance(self, ns):
        self.time += ns


def test_stage_totals_percentiles_and_unattributed_wall_time():
    clock = Clock()
    profile = StageProfiler(ProfileOptions(), clock=clock)
    profile.advance("steady_state")
    for ns in (10, 20, 30, 40):
        with profile.stage("replay_sample"):
            clock.advance(ns)
            with profile.stage("replay_to_tensor"):
                clock.advance(3)
        clock.advance(2)
    profile.finish()
    phase = profile.phases["steady_state"]
    assert phase["wall_ns"] == 120 and phase["unattributed_ns"] == 8
    stages = phase["stages"]
    assert stages["replay_sample"] == dict(
        status="measured", calls=4, total_ns=112, exclusive_ns=100, mean_ns=28,
        p50_ns=23, p95_ns=43,
    )
    assert stages["replay_to_tensor"]["exclusive_ns"] == 12
    assert stages["host_to_device"]["status"] == "not_applicable"
    assert stages["target_update"]["status"] == "not_called"


def test_closing_device_timer_does_not_mask_workload_error():
    profile = StageProfiler(ProfileOptions())
    profile.advance("steady_state")
    calls = 0

    def gpu_timer():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("closing device sync failed")
        return profile.clock()

    profile.device_clock = gpu_timer
    with pytest.raises(ValueError, match="original workload error") as caught:
        with profile.stage("backward", device_work=True):
            raise ValueError("original workload error")
    assert any("closing device sync failed" in note for note in caught.value.__notes__)
    profile.finish()
    assert profile.phases["steady_state"]["stages"]["backward"]["status"] == "not_called"


def test_stage_timer_synchronizes_before_clock_read_on_cuda():
    events = []
    clock = iter((10, 25))
    timer = stage_timer("cuda:1", clock=lambda: (events.append("clock"), next(clock))[1],
                        synchronize=lambda device: events.append(str(device)))
    begin = timer()
    events.append("work")
    assert timer() - begin == 15
    assert events == ["cuda:1", "clock", "work", "cuda:1", "clock"]


@pytest.mark.parametrize("args, message", [
    (["--profile-rollouts", "3"], "require --profile"),
    (["--profile-operators"], "require --profile"),
    (["--profile", "--profile-rollouts", "0"], "positive integer"),
    (["--profile", "--profile-warmup-rollouts", "-1"], "nonnegative integer"),
    (["--profile-min-headroom-percent", "5"], "require --profile"),
    (["--profile", "--profile-min-headroom-percent", "nan"], "finite percentage"),
])
def test_cli_rejects_invalid_profile_window(monkeypatch, capsys, args, message):
    monkeypatch.setattr(sys, "argv", [
        "atari_rl", "run", "--config", str(CONFIG), "--protocol", "legacy",
        "--budget", "smoke", "--output", "unused-output", *args,
    ])
    with pytest.raises(SystemExit) as exit_code:
        main()
    assert exit_code.value.code == 2 and message in capsys.readouterr().err


class Images(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(3)

    def __init__(self):
        self.actions = []
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.full(self.observation_space.shape, self.steps % 256, np.uint8), {}

    def step(self, action):
        self.actions.append(action)
        self.steps += 1
        return np.full(self.observation_space.shape, self.steps % 256, np.uint8), 1., True, False, {}


def toy_config():
    config = load_config(CONFIG, "legacy", "smoke")
    config["model"].update(d_model=12, features_dim=9, ff_dim=17, num_heads=4)
    config["budget"].update(buffer_size=16, learning_starts=2, decisions=8)
    config["dqn"].update(batch_size=2, train_freq=2, gradient_steps=2, target_update_interval=2,
                         exploration_initial_eps=0., exploration_final_eps=0.)
    return config


def run_toy(profile=None):
    config = toy_config()
    seed_process(seeds_for(42), "train")
    env = Images()
    env.action_space.seed(43)
    env.observation_space.seed(44)
    model = build_model(env, config)
    model.get_env().seed(45)
    model.set_logger(LossLogger(None, []))
    sampled = []
    sample = model.replay_buffer.sample

    def observe_sample(*a, **kw):
        result = sample(*a, **kw)
        sampled.append(result.observations.clone())
        return result

    model.replay_buffer.sample = observe_sample
    try:
        if profile is None:
            model.learn(total_timesteps=8)
        else:
            with instrument_dqn(model, profile):
                model.learn(total_timesteps=8)
            profile.finish()
        return (
            list(env.actions), model.replay_buffer.observations.copy(), sampled,
            deepcopy(model.policy.state_dict()), deepcopy(model.policy.optimizer.state_dict()),
            model.logger.last_loss, torch.random.get_rng_state(), random.getstate(), np.random.get_state(),
        )
    finally:
        model.get_env().close()


def assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            assert_exact(a, b)
    else:
        assert left == right


def test_instrumented_sb3_matches_stock_and_captures_last_two_updates():
    profile = StageProfiler(ProfileOptions(warmup_rollouts=1, rollouts=7))
    assert_exact(run_toy(), run_toy(profile))
    phases = profile.phases
    assert phases["collection_warmup"]["counts"]["real_agent_decisions"] == 2
    assert phases["profiling_warmup"]["counts"]["optimizer_updates"] == 2
    steady = phases["steady_state"]
    assert steady["counts"] == dict(real_agent_decisions=4, vector_steps=4, optimizer_updates=4,
                                    sampled_transitions=8)
    assert steady["rollouts"] == 2
    assert steady["stages"]["actor_encoder"]["calls"] == 4
    assert steady["stages"]["learner_encoder_target"]["calls"] == 4
    assert steady["stages"]["replay_to_tensor"]["calls"] == 20
    assert steady["stages"]["target_update"]["calls"] == 4  # Two Polyak calls per due sync.
    assert steady["stages"]["td_loss"]["calls"] == 4
    assert steady["stages"]["backward"]["calls"] == 4
    assert steady["stages"]["optimizer_step"]["calls"] == 4
    assert steady["stages"]["logging"]["calls"] > 0


def test_memory_profile_preserves_stock_behavior_and_bounds_stage_sampling():
    backend = MemoryBackend(read=lambda _: None)
    resources = ResourceTelemetry(5, backend=backend)
    profile = StageProfiler(ProfileOptions(warmup_rollouts=1, rollouts=2), resources=resources)
    assert_exact(run_toy(), run_toy(profile))
    stages = resources.report()["phases"]["steady_state"]["stages"]
    assert stages["backward"]["before"]["samples"] == 2
    assert stages["backward"]["after"]["samples"] == 2
    assert stages["optimizer_step"]["before"]["samples"] == 2
    assert profile.phases["steady_state"]["stages"]["memory_probe"]["calls"] > 0


def test_instrumentation_restores_even_if_training_raises():
    model = build_model(Images(), toy_config())
    original_step = model.env.step
    original_backward = torch.Tensor.backward
    original_polyak = dqn.polyak_update
    try:
        with pytest.raises(RuntimeError, match="intentional"):
            with instrument_dqn(model, StageProfiler(ProfileOptions())):
                assert model.env.step != original_step
                raise RuntimeError("intentional")
        assert model.env.step == original_step
        assert torch.Tensor.backward is original_backward
        assert dqn.polyak_update is original_polyak
        assert "collect_rollouts" not in model.__dict__
    finally:
        model.env.close()


def test_partial_learner_cycle_does_not_count_as_full_window():
    model = build_model(Images(), toy_config())
    model.set_logger(LossLogger(None, []))
    model.learning_starts = 0
    profile = StageProfiler(ProfileOptions(warmup_rollouts=0, rollouts=1))

    def fails(**_):
        raise RuntimeError("incomplete learner")

    model.train = fails
    try:
        with pytest.raises(RuntimeError, match="incomplete learner"):
            with instrument_dqn(model, profile):
                model.learn(total_timesteps=2)
        profile.finish()
        assert profile.phases["steady_state"]["rollouts"] == 0
        assert profile.phases["steady_state"]["counts"]["real_agent_decisions"] == 2
    finally:
        model.env.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_reference_profile_is_opt_in_and_linked(tmp_path, monkeypatch, enabled):
    config = toy_config()
    env = Images()
    monkeypatch.setattr("atari_rl.training.make_env", lambda *_a, **_kw: (
        env, config["protocol"], type("ALE", (), {"getFrameNumber": lambda _: env.steps * 4})(),
    ))
    if not enabled:
        def unexpected(*_a, **_kw):
            pytest.fail("the unprofiled runner installed profiler wrappers")
        monkeypatch.setattr("atari_rl.training.instrument_dqn", unexpected)
    path = tmp_path / "run"
    with Run(path, {"config": config, "source": {"git_sha": "test"}, "runtime": {"device": "cpu"}}) as run:
        train_reference(run, config, seeds_for(42),
                        profile=ProfileOptions(warmup_rollouts=1, rollouts=1) if enabled else None)
        run.phase("evaluation", status="completed")
        run.complete()
    manifest = json.loads((path / "manifest.json").read_text())
    counters = manifest["training"]["counters"]
    assert counters["counter_schema_version"] == 1 and counters["environment_count"] == 1
    whole = counters["windows"]["whole_training"]
    assert whole["counts"] == dict(real_agent_decisions=8, vector_steps=8, emulator_frames=32,
                                   optimizer_updates=6, sampled_transitions=12,
                                   sampled_valid_learning_positions=12, burn_in_positions=0,
                                   evaluation_decisions=None)
    assert whole["wall_ns"] > 0
    if enabled:
        receipt = json.loads((path / "profile.json").read_text())
        assert receipt["run_id"] == manifest["run_id"]
        assert receipt["counters"] == counters
        steady = counters["windows"]["steady_state"]
        assert steady["counts"]["emulator_frames"] == 8
        assert steady["counts"]["optimizer_updates"] == 2
        assert steady["rates"]["sampled_transitions_per_real_decision"] == 2
        assert receipt["status"] == "completed" and receipt["coverage"] == "complete"
        assert receipt["source"] == manifest["source"]
        resources = receipt["resources"]
        assert resources["replay"]["initial"]["sampleable_transitions"] == 0
        assert resources["replay"]["final"]["sampleable_transitions"] == 8
        assert resources["sample_batch"]["max_transitions"] == 2
        assert resources["optimizer"]["initial"]["bytes"] == 0 < resources["optimizer"]["final"]["bytes"]
        assert resources["phases"]["setup"]["stages"]["model_construction"]["after"]["samples"] == 1
        assert manifest["training"]["profile"] == dict(path="profile.json", status="completed",
                                                        sha256=digest(path / "profile.json"))
        assert receipt["phases"]["finalization"]["stages"]["checkpoint_io"]["calls"] == 1
    else:
        assert "profile" not in manifest["training"] and not (path / "profile.json").exists()
        assert "steady_state" not in counters["windows"]


@pytest.mark.parametrize('lanes', [1, 16])
def test_real_sb3_changed_lane_count_changes_reported_ratio(tmp_path, monkeypatch, lanes):
    config = toy_config()
    config['budget'].update(learning_starts=0, decisions=lanes * 4)
    config['dqn'].update(train_freq=4, gradient_steps=1, target_update_interval=16)
    env = DummyVecEnv([Images for _ in range(lanes)])
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    with Run(tmp_path / 'run', {'config': config}) as run:
        train_reference(run, config, seeds_for(42))
        counters = run.data['training']['counters']
        run.phase('evaluation', status='completed')
        run.complete()
    whole = counters['windows']['whole_training']
    assert counters['environment_count'] == lanes
    assert whole['counts']['real_agent_decisions'] == lanes * 4
    assert whole['counts']['vector_steps'] == 4
    assert whole['counts']['emulator_frames'] is None
    assert whole['counts']['optimizer_updates'] == 1
    assert whole['rates']['optimizer_updates_per_real_decision'] == 1 / (4 * lanes)


def test_stock_n_step_replay_and_adaptive_cadence_are_reported(tmp_path, monkeypatch):
    config = toy_config()
    config['budget'].update(learning_starts=0, decisions=4)
    config['dqn'].update(n_steps=2, gradient_steps=-1)
    env = Images()
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    with Run(tmp_path / 'run', {'config': config}) as run:
        train_reference(run, config, seeds_for(42))
        counters = run.data['training']['counters']
        run.phase('evaluation', status='completed')
        run.complete()
    whole = counters['windows']['whole_training']
    assert whole['counts']['optimizer_updates'] == 4
    assert whole['counts']['sampled_transitions'] == whole['counts']['sampled_valid_learning_positions'] == 8
    assert counters['learner']['configured_gradient_steps'] == -1
    assert counters['learner']['gradient_steps_mode'] == 'match_collected_transitions'
    assert counters['learner']['gradient_steps_per_rollout'] == 2


@pytest.mark.parametrize('profiled', [False, True])
def test_failed_update_reports_observed_samples_without_claiming_update(tmp_path, monkeypatch, profiled):
    config = toy_config()
    config['budget']['learning_starts'] = 0
    env = Images()
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    model = build_model(env, config)
    monkeypatch.setattr('atari_rl.training.build_model', lambda *_: model)

    def fail_backward(*_args, **_kwargs):
        raise RuntimeError('test backward failed after sampling')

    monkeypatch.setattr(torch.Tensor, 'backward', fail_backward)
    path = tmp_path / 'failed-run'
    with pytest.raises(RuntimeError, match='test backward failed after sampling'):
        with Run(path, {'config': config}) as run:
            train_reference(run, config, seeds_for(42), profile=ProfileOptions(warmup_rollouts=0) if profiled else None)
    manifest = json.loads((path / 'manifest.json').read_text())
    counters = manifest['training']['counters']['windows']
    whole = counters['whole_training']
    assert whole['status'] == 'partial'
    assert whole['counts']['real_agent_decisions'] == 2
    assert whole['counts']['optimizer_updates'] == 0
    assert whole['counts']['sampled_transitions'] == (2 if profiled else None)
    if profiled:
        assert counters['steady_state']['status'] == 'partial'


@pytest.mark.parametrize('operation,key,expected', [
    ('environment_step', 'real_agent_decisions', 1),
    ('replay_sample', 'sampled_transitions', 2),
    ('optimizer_step', 'optimizer_updates', 1),
])
def test_closing_instrumentation_error_keeps_completed_operation(
    tmp_path, monkeypatch, operation, key, expected,
):
    config = toy_config()
    config['budget']['learning_starts'] = 0
    env = Images()
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    actual_stage = StageProfiler.stage

    @contextmanager
    def stage(self, name, **kwargs):
        with actual_stage(self, name, **kwargs):
            yield
        if name == operation:
            raise RuntimeError('test closing instrumentation failure')

    monkeypatch.setattr(StageProfiler, 'stage', stage)
    path = tmp_path / 'failed-run'
    with pytest.raises(RuntimeError, match='test closing instrumentation failure'):
        with Run(path, {'config': config}) as run:
            train_reference(run, config, seeds_for(42), profile=ProfileOptions(warmup_rollouts=0))
    manifest = json.loads((path / 'manifest.json').read_text())
    windows = manifest['training']['counters']['windows']
    for name in ('whole_training', 'steady_state'):
        assert windows[name]['status'] == 'partial'
        assert windows[name]['counts'][key] == expected


def test_failed_setup_writes_partial_profile_without_masking_error(tmp_path, monkeypatch):
    config = toy_config()

    def fail(*_args, **_kwargs):
        raise RuntimeError("original setup failure")

    monkeypatch.setattr("atari_rl.training.make_env", fail)
    path = tmp_path / "failure"
    with pytest.raises(RuntimeError, match="original setup failure"):
        with Run(path, {"config": config}) as run:
            train_reference(run, config, seeds_for(42), profile=ProfileOptions())
    manifest = json.loads((path / "manifest.json").read_text())
    receipt = json.loads((path / "profile.json").read_text())
    assert manifest["status"] == manifest["training"]["profile"]["status"] == receipt["status"] == "failed"
    assert receipt["coverage"] == "empty" and receipt["phases"]["setup"]["wall_ns"] >= 0


@pytest.mark.parametrize('warmup,expected_status', [(1, 'completed'), (99, 'not_measured')])
def test_operator_profile_measures_only_first_eligible_cycle(tmp_path, monkeypatch, warmup, expected_status):
    config = toy_config()
    config['dqn']['gradient_steps'] = 1
    env = Images()
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    path = tmp_path / 'operators'
    with Run(path, {'config': config, 'source': {'git_sha': 'test'}}) as run:
        train_reference(run, config, seeds_for(42), profile=ProfileOptions(warmup_rollouts=warmup, operators=True))
        run.phase('evaluation', status='completed')
        run.complete()
    profile = json.loads((path / 'profile.json').read_text())
    output = path / profile['operators']['path']
    assert output.stat().st_size <= 2 * 1024 ** 2
    assert profile['operators']['sha256'] == digest(output)
    data = json.loads(output.read_text())
    assert data['source'] == {'git_sha': 'test'} and data['run_id'] == 'operators'
    assert data['interval']['status'] == profile['operators']['status'] == expected_status
    if expected_status == 'not_measured':
        assert data['trace'] is None and not profile['timing']['operator_instrumented']
        return
    assert profile['timing']['operator_instrumented']
    assert data['interval']['phase'] == 'steady_state'
    assert data['interval']['start_counts'] == dict(real_agent_decisions=4, vector_steps=4,
                                                   optimizer_updates=1, sampled_transitions=2)
    assert data['interval']['end_counts'] == dict(real_agent_decisions=6, vector_steps=6,
                                                 optimizer_updates=2, sampled_transitions=4)
    trace = data['trace']
    assert len(trace['events']) <= 1000
    stages = {row['stage'] for row in trace['attention']}
    assert {'atari.stage.learner_encoder_online', 'atari.stage.learner_encoder_target'} <= stages
    assert all(row['call']['need_weights'] is False for row in trace['attention'])
    assert profile['phases']['steady_state']['rollouts'] == 2


def test_failed_operator_publication_still_marks_execution_instrumented(tmp_path, monkeypatch):
    from atari_rl.operators import OperatorRecorder

    config = toy_config()
    config['dqn']['gradient_steps'] = 1
    env = Images()
    monkeypatch.setattr('atari_rl.training.make_env', lambda *_a, **_kw: (env, config['protocol'], None))
    close = OperatorRecorder.__exit__

    def fail_after_stop(self, *args):
        close(self, *args)
        self.profiler = None
        raise RuntimeError('test lost the collected operator trace')

    monkeypatch.setattr(OperatorRecorder, '__exit__', fail_after_stop)
    path = tmp_path / 'failed-operators'
    with pytest.raises(RuntimeError, match='test lost the collected operator trace'):
        with Run(path, {'config': config}) as run:
            train_reference(run, config, seeds_for(42), profile=ProfileOptions(warmup_rollouts=0, operators=True))
    profile = json.loads((path / 'profile.json').read_text())
    data = json.loads((path / 'operators.json').read_text())
    assert data['trace'] is None and data['interval']['status'] == 'failed'
    assert profile['timing']['operator_instrumented']


@pytest.mark.parametrize("learner_fails", [True, False])
def test_training_cleanup_preserves_first_error_and_attempts_both_closes(tmp_path, monkeypatch, learner_fails):
    from atari_rl import training

    config = toy_config()
    closes = []
    env = Images()
    learner_error = FloatingPointError("learner failed")
    logger_error = OSError("training logger close failed")

    def fail_learn(*_args, **_kwargs):
        raise learner_error

    def close_logger(_logger):
        closes.append("logger")
        raise logger_error

    def close_env():
        closes.append("environment")
        raise PermissionError("training environment close failed")

    monkeypatch.setattr(training, "make_env", lambda *_a, **_kw: (env, config["protocol"], None))
    monkeypatch.setattr(env, "close", close_env)
    monkeypatch.setattr(LossLogger, "close", close_logger)
    if learner_fails:
        monkeypatch.setattr(training.DQN, "learn", fail_learn)

    primary = learner_error if learner_fails else logger_error
    path = tmp_path / "failed-run"
    with pytest.raises(type(primary)) as caught:
        with Run(path, {"config": config}) as run:
            train_reference(run, config, seeds_for(42))
    assert caught.value is primary
    assert closes == ["logger", "environment"]
    notes = primary.__notes__
    assert any("environment close failed" in note for note in notes)
    if learner_fails:
        assert any("logger close failed" in note for note in notes)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["status"] == manifest["training"]["status"] == "failed"
    assert manifest["reason"] == {"type": type(primary).__name__, "message": str(primary), "notes": notes}
