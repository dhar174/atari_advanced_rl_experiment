"""Bounded learner, callback and baseline checks with pinned SB3 services."""
from contextlib import ExitStack
import csv
from dataclasses import replace
from importlib.metadata import version
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import pytest
from sb3_contrib import QRDQN
from stable_baselines3 import DQN
from stable_baselines3.common.logger import DISABLED, INFO, KVWriter, Logger, configure
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.adapters.sb3_logging import SB3LogSink
from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic
from atari_rl.learners.events import ObservedRun, ObserverError
from atari_rl.replay import Sequence, SequenceSpec, SequenceStore
from recurrent_smoke import assert_equal


SMOKE_PATH = Path(__file__).parents[1] / "configs/recurrent_smoke.toml"
SMOKE = SmokeConfig.read(SMOKE_PATH)


class SignalEnv(gym.Env):
    observation_space = gym.spaces.Box(-4., 4., (4,), dtype=np.float32)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, limit):
        self.limit = limit
        self.total_steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tick = 0
        self.bias = self.np_random.uniform(-.25, .25, size=(4,)).astype(np.float32)
        return self.bias.copy(), {}

    def step(self, action):
        self.tick += 1
        self.total_steps += 1
        obs = self.bias + self.tick / 16
        return obs, (int(action) + 1) / 4, self.tick == self.limit, False, {}


class StepRecorder(KVWriter):
    def __init__(self):
        self.steps = []

    def write(self, key_values, key_excluded, step=0):
        self.steps.append(step)

    def close(self):
        pass


def _action(model, obs):
    return model(torch.from_numpy(obs).unsqueeze(1))[:, -1].argmax(-1).numpy()


def _integrated_learner(training, evaluation):
    cfg = replace(SMOKE, sequence_length=3, capacity=4, batch_size=2, learning_starts=2)
    learner = build_diagnostic(cfg)
    learner.replay = SequenceStore(SequenceSpec(
        capacity=cfg.capacity, sequence_length=cfg.sequence_length, observation_shape=(cfg.input_size,),
        observation_dtype="float32", actions=cfg.actions, successor_observation=True, transition_metadata=True,
    ))

    def collect(model, index):
        obs = training.reset(seed=cfg.seed + index).observations
        observations = [obs[0]]
        actions, rewards, terminated, truncated = [], [], [], []
        for _ in range(cfg.sequence_length):
            action = _action(model, obs)
            result = training.step(action)
            assert not result.dones.any(), "synthetic collection only assembles in-episode rows"
            actions.append(action[0])
            rewards.append(result.rewards[0])
            terminated.append(bool(result.terminated[0]))
            truncated.append(bool(result.truncated[0]))
            obs = result.observations
            observations.append(obs[0])
        row = Sequence(torch.from_numpy(np.stack(observations)), torch.tensor(actions, dtype=torch.long),
                       rewards=torch.tensor(rewards, dtype=torch.float32),
                       terminated=torch.tensor(terminated), truncated=torch.tensor(truncated))
        return row, len(actions)

    def evaluate(model, count):
        score = 0.
        for index in range(count):
            obs = evaluation.reset(seed=cfg.seed + 100 + index).observations
            for _ in range(3):
                result = evaluation.step(_action(model, obs))
                score += float(result.rewards[0])
                obs = result.observations
            assert result.terminated[0]
        return score / count

    def targets(model, batch):
        return model(batch.observations[:, :-1]) + 1.0

    def loss(model, batch, target):
        error = model(batch.observations[:, :-1]) - target
        selected = error.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        return selected[batch.learning_mask].square().mean()

    learner.collector, learner.evaluator = collect, evaluate
    learner.targets, learner.loss = targets, loss
    return learner


def test_observed_native_run_uses_real_vecenv_logger_and_checkpoint(tmp_path):
    train_env, eval_env = SignalEnv(6), SignalEnv(3)
    with ExitStack() as resources:
        train_vec = DummyVecEnv([lambda: train_env])
        resources.callback(train_vec.close)
        eval_vec = DummyVecEnv([lambda: eval_env])
        resources.callback(eval_vec.close)
        logger = configure(str(tmp_path / "log"), format_strings=["csv"])
        resources.callback(logger.close)
        steps = StepRecorder()
        logger.output_formats.append(steps)
        learner = _integrated_learner(SB3VecEnvAdapter(train_vec), SB3VecEnvAdapter(eval_vec))
        before = learner.state_dict()
        events = []
        checkpoint = tmp_path / "checkpoint.pt"

        def write_checkpoint():
            torch.save(learner.state_dict(), checkpoint)
            return checkpoint

        with ObservedRun(learner, (events.append, SB3LogSink(logger))) as run:
            assert run.collect(2) == 6 and run.can_update()
            start = perf_counter()
            batch = run.sample_batch()
            sample_seconds = perf_counter() - start
            assert batch.observations.shape == (2, 4, 4)
            assert batch.rewards.shape == (2, 3)
            assert not batch.terminated.any() and not batch.truncated.any()
            loss = run.update(batch)
            grad_norm = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in learner.online.parameters()))
            run.report("gradients", {"norm": grad_norm})
            run.report("profile", {"sample_seconds": sample_seconds})
            before_eval = learner.state_dict()
            score = run.evaluate(1)
            assert_equal(learner.state_dict(), before_eval)
            assert run.checkpoint(write_checkpoint) == checkpoint

        after = learner.state_dict()
        assert_equal(torch.load(checkpoint, weights_only=True), after)
        assert_equal(before["target_network_state"], after["target_network_state"])
        assert any(not torch.equal(value, after["online_network_state"][name])
                   for name, value in before["online_network_state"].items())
        assert loss == pytest.approx(1.0) and grad_norm > 0 and score > 0
        assert train_env.total_steps == 6 and eval_env.total_steps == 3

    order = ["run_start", "collection", "update", "gradients", "profile", "evaluation", "checkpoint", "run_end"]
    assert [event.kind for event in events] == order
    assert events[0].counters["real_agent_decisions"] == 0
    assert events[1].replay_sequences == 2 and events[1].counters["optimizer_updates"] == 0
    assert events[2].counters["optimizer_updates"] == 1
    assert events[2].counters["sampled_valid_learning_positions"] == 6
    assert events[-1].outcome == "completed"
    with pytest.raises(TypeError):
        events[0].counters["real_agent_decisions"] = 999
    with pytest.raises(TypeError):
        events[2].scalars["loss"] = 999
    assert steps.steps == [0] + [6] * 7
    with (tmp_path / "log" / "progress.csv").open(newline="") as stream:
        logged = list(csv.DictReader(stream))
    assert [row["run/event"] for row in logged] == order
    assert logged[2]["update/loss"] == str(loss)
    assert logged[2]["replay/sequences"] == "2"
    assert logged[3]["gradients/norm"] == str(grad_norm)
    assert logged[4]["profile/sample_seconds"] == str(sample_seconds)
    assert logged[5]["evaluation/score"] == str(score)
    assert logged[-1]["run/outcome"] == "completed"
    assert "counters/emulator_frames" not in logged[0]
    assert "counters/evaluation_decisions" not in logged[0]


def test_partial_collection_preserves_workload_error_and_terminal_counters():
    learner = build_diagnostic(SMOKE)
    events = []
    collect = learner.collector
    primary = OSError("collection fault")

    def fail_second(model, index):
        if index:
            raise primary
        return collect(model, index)

    def broken_end(event):
        if event.kind == "run_end":
            raise RuntimeError("observer end fault")

    def second_broken_end(event):
        if event.kind == "run_end":
            raise ValueError("second observer end fault")

    learner.collector = fail_second
    with pytest.raises(OSError) as caught:
        with ObservedRun(learner, (broken_end, second_broken_end, events.append)) as run:
            run.collect(2)
    assert caught.value is primary
    assert any("publish run_end" in note for note in primary.__notes__)
    assert any("RuntimeError: observer end fault" in note for note in primary.__notes__)
    assert any("ValueError: second observer end fault" in note for note in primary.__notes__)
    assert [event.kind for event in events] == ["run_start", "run_end"]
    assert events[-1].outcome == "failed" and events[-1].replay_sequences == 1
    assert events[-1].counters["real_agent_decisions"] == SMOKE.sequence_length


def test_observer_failure_exposes_event_and_keeps_completed_update():
    learner = build_diagnostic(SMOKE)
    events = []

    def fail_after_update(event):
        if event.kind == "update":
            raise OSError("logging unavailable")

    with pytest.raises(ObserverError, match="update") as caught:
        with ObservedRun(learner, (events.append, fail_after_update)) as run:
            run.collect(SMOKE.learning_starts)
            run.update(run.sample_batch())
    assert isinstance(caught.value.__cause__, OSError)
    assert [event.kind for event in events] == ["run_start", "collection", "update", "run_end"]
    assert events[-1].outcome == "failed"
    assert learner.counters.optimizer_updates == 1 and not learner.can_update()


def test_checkpoint_failure_emits_no_completed_checkpoint():
    events = []

    def fail_write():
        raise OSError("checkpoint write failed")

    with pytest.raises(OSError, match="checkpoint write failed"):
        with ObservedRun(build_diagnostic(SMOKE), (events.append,)) as run:
            run.checkpoint(fail_write)
    assert [event.kind for event in events] == ["run_start", "run_end"]
    assert events[-1].outcome == "failed"


def test_failed_logger_write_cannot_leak_metrics_into_run_end():
    failure = OSError("collection log failed")
    rows = []

    class FailOnce(StepRecorder):
        def write(self, key_values, key_excluded, step=0):
            if key_values["run/event"] == "collection":
                raise failure
            rows.append(dict(key_values))

    learner = build_diagnostic(SMOKE)
    logger = Logger(None, [FailOnce()])
    try:
        with pytest.raises(ObserverError, match="collection") as caught:
            with ObservedRun(learner, (SB3LogSink(logger),)) as run:
                run.collect()
        assert caught.value.__cause__ is failure
        assert learner.counters.collected_sequences == 1
        assert [row["run/event"] for row in rows] == ["run_start", "run_end"]
        assert rows[-1]["run/outcome"] == "failed"
        assert rows[-1]["counters/real_agent_decisions"] == SMOKE.sequence_length
        assert "collection/decisions" not in rows[-1]
        assert not logger.name_to_value and not logger.name_to_count and not logger.name_to_excluded
    finally:
        logger.close()


def test_disabled_logging_drops_pending_samples():
    logger = Logger(None, [StepRecorder()])
    try:
        logger.set_level(DISABLED)
        with ObservedRun(build_diagnostic(SMOKE), (SB3LogSink(logger),)) as run:
            run.collect()
            assert not logger.name_to_value
            logger.set_level(INFO)
        assert logger.output_formats[0].steps == [SMOKE.sequence_length]
    finally:
        logger.close()


def test_run_end_observer_failure_does_not_disappear():
    events = []
    failures = [OSError("first end write failed"), ValueError("second end write failed")]

    def fail_end(event):
        if event.kind == "run_end":
            raise failures[0]

    def fail_second_end(event):
        if event.kind == "run_end":
            raise failures[1]

    run = ObservedRun(build_diagnostic(SMOKE), (fail_end, fail_second_end, events.append))
    with pytest.raises(ObserverError, match="run_end") as caught:
        with run:
            pass
    assert caught.value.__cause__ is failures[0]
    assert any("second end write failed" in note for note in caught.value.__notes__)
    assert [event.kind for event in events] == ["run_start", "run_end"]
    with pytest.raises(RuntimeError, match="active run"):
        run.collect()


def test_observed_learner_runs_in_fresh_process_without_sb3():
    script = """
import sys
sys.modules["stable_baselines3"] = None
sys.modules["sb3_contrib"] = None
from atari_rl.learners.diagnostic import SmokeConfig, build_diagnostic
from atari_rl.learners.events import ObservedRun

config = SmokeConfig.read(sys.argv[1])
events = []
with ObservedRun(build_diagnostic(config), (events.append,)) as run:
    run.collect(config.learning_starts)
    run.update(run.sample_batch())
assert [event.kind for event in events] == ["run_start", "collection", "update", "run_end"]
assert events[-1].counters["optimizer_updates"] == 1
"""
    subprocess.run([sys.executable, "-c", script, str(SMOKE_PATH)], check=True, timeout=45)


@pytest.mark.parametrize("algorithm", [DQN, QRDQN], ids=["DQN", "QRDQN"])
def test_stock_baselines_learn_independently(algorithm):
    assert version("stable-baselines3") == version("sb3-contrib") == "2.7.1"
    env = DummyVecEnv([lambda: SignalEnv(5)])
    try:
        kwargs = {"net_arch": [8]}
        if algorithm is QRDQN:
            kwargs["n_quantiles"] = 8
        model = algorithm("MlpPolicy", env, policy_kwargs=kwargs, seed=42, device="cpu",
                          buffer_size=16, learning_starts=2, batch_size=2,
                          train_freq=1, gradient_steps=1, learning_rate=1e-3)
        before = {key: value.clone() for key, value in model.get_parameters()["policy"].items()}
        model.learn(total_timesteps=8)
        action, _ = model.predict(env.reset(), deterministic=True)
        assert model.num_timesteps == 8 and action.shape == (1,)
        assert env.action_space.contains(int(action[0]))
        assert any(not torch.equal(value, model.get_parameters()["policy"][name])
                   for name, value in before.items())
    finally:
        env.close()
