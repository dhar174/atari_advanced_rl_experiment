"""Native learner replay integration and separate-process CPU recovery for #37."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

from atari_rl.actors import BehaviorChoice, RecurrentActorSession, select_behavior
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.learners import RecurrentLearner
from atari_rl.learners.recurrent_learner import Schedule
from atari_rl.models.config import MemoryConfig
from atari_rl.models.memory import MemoryCore
from atari_rl.models.state import snapshot_state
from atari_rl.recurrent_replay import ReplayWindow
from atari_rl.recurrent_replay_store import RecurrentReplaySpec, RecurrentReplayStore, RecurrentUniformSampler
from recurrent_smoke import assert_equal
from test_native_env_boundaries import ScriptedEnv, wrap


WINDOW = ReplayWindow(burn_in=1, learning=2, horizon=2)


class Model(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.memory = MemoryCore(1, MemoryConfig(cell=cell, hidden_size=5, layers=2, learnable_init=False))
        self.policy = nn.Linear(5, 2)
        self.diagnostic = nn.Linear(1, 1)

    def forward(self, observations, state):
        values, post = self.memory(observations.float().unsqueeze(1) / 255, state)
        return self.policy(values[:, 0]), post

    def diagnostic_values(self, batch):
        # This fixture exercises loss plumbing without defining chronological targets.
        observations = batch.observations[:, :-1][batch.learning_mask]
        return self.diagnostic(observations.float() / 255)


def build(cell, *, window=WINDOW, capacity=3, state_dtype="float32"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(87)
        online = Model(cell)
    return RecurrentLearner(
        model_spec={"model": "replay-contract-fixture", "version": 1},
        config={"cell": cell, "replay": asdict(window)}, online=online, target=deepcopy(online),
        optimizer=torch.optim.Adam(online.parameters(), lr=0.01), batch_size=3, schedule=Schedule(1, 1),
        replay=RecurrentReplayStore(RecurrentReplaySpec(
            capacity=capacity, window=window, observation_shape=(1,), observation_dtype="uint8",
            actions=2, cell=cell, layers=2, hidden=5, state_dtype=state_dtype,
        )),
        sampler=RecurrentUniformSampler(31), evaluator=lambda model, count: float(count),
        targets=lambda target, batch: target.diagnostic_values(batch) + batch.rewards[batch.learning_mask].unsqueeze(1),
        loss=lambda model, batch, targets: (model.diagnostic_values(batch) - targets).square().mean(),
    )


def attach(learner, *, actor_ids=(0, 1)):
    vector = DummyVecEnv([
        lambda: wrap(ScriptedEnv((80, False, False, 3), (81, False, True, 3))),
        lambda: wrap(ScriptedEnv()),
    ])
    try:
        session = RecurrentActorSession(
            SB3VecEnvAdapter(vector, require_native_boundaries=True), actor_ids,
            initial_state=learner.online.memory.initial_state, forward=learner.online,
        )
        session.reset(seed=9)
        choices = (BehaviorChoice("warmup_random", policy_version=2), BehaviorChoice("greedy", policy_version=2))
        rng = np.random.default_rng(13)
        learner.attach_actor_collection(session, lambda scores: select_behavior(scores, choices, rng=rng))
    except BaseException:
        vector.close()
        raise
    return vector, session


def collect_checkpoint_fixture(learner):
    vector, _ = attach(learner)
    try:
        assert learner.collect() == 2
        assert learner.counters.real_agent_decisions == 2
        assert learner.counters.collected_sequences == len(learner.replay) == 0
        assert learner.collect(3) == 6
        assert learner.counters.collected_sequences == 2
        assert learner.collect() == 2  # Both lanes publish a row in this tick.
        assert learner.counters.collected_sequences == 4
        learner.update(learner.sample_batch())
        with pytest.raises(RuntimeError, match="drain"):
            learner.state_dict()
        assert learner.drain_collection() == 2
        assert learner.drain_collection() == 0
        assert learner.counters.real_agent_decisions == 10
        assert learner.counters.collected_sequences == 6
        assert [learner.replay[i].sequence_id for i in range(3)] == [3, 4, 5]
    finally:
        vector.close()


def continuation(learner):
    before = vars(learner.counters).copy()
    batch = learner.sample_batch()
    for key, expected in (("sampled_transitions", 8), ("sampled_valid_learning_positions", 4),
                          ("burn_in_positions", 3)):
        assert getattr(learner.counters, key) - before[key] == expected
    assert batch.actions.numel() == 12
    loss = learner.update(batch)
    return {"batch": asdict(batch), "loss": loss, "after": learner.state_dict()}


def main(phase, cell, artifact):
    torch.set_num_threads(1)
    if phase == "save":
        learner = build(cell)
        collect_checkpoint_fixture(learner)
        state = learner.state_dict()
        next_update = continuation(learner)
        with Path(artifact).open("xb") as stream:
            torch.save({"state": state, "continuation": next_update}, stream)
    elif phase == "restore":
        receipt = torch.load(artifact, map_location="cpu", weights_only=True)
        state = receipt["state"]
        learner = RecurrentLearner.load_state_dict(state, build=lambda: build(cell))
        assert_equal(learner.state_dict(), state)
        next_update = continuation(learner)
        assert_equal(next_update, receipt["continuation"])
        # Simulator state is outside the checkpoint. Start a separately identified session.
        vector, _ = attach(learner, actor_ids=(2, 3))
        try:
            assert learner.collect() == 2
            assert learner.drain_collection() == 2
            assert learner.replay[-1].sequence_id == 7
            assert learner.replay[-1].actor_id == 3
            assert learner.counters.real_agent_decisions == 12
            learner.state_dict()
        finally:
            vector.close()
    else:
        raise ValueError("expected save or restore")
    sections = state["sections"]
    assert sections["environment"] == {"status": "not_captured"}
    assert sections["rng"] == {"status": "present", "coverage": "sampler.generator"}
    print(json.dumps({
        "phase": phase, "cell": cell, "python": sys.version.split()[0], "torch": torch.__version__,
        "environment": sections["environment"]["status"], "fifo": sections["replay"]["size"],
        "saved": state["learner_counters"], "after": next_update["after"]["learner_counters"],
        "next_ids": [entry["sequence_id"] for entry in next_update["batch"]["sequences"]],
        "next_loss": next_update["loss"],
    }, allow_nan=False))


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_fresh_process_replay_and_sampler_recovery(tmp_path, cell):
    artifact = tmp_path / "native-replay.pt"
    results = []
    for phase in ("save", "restore"):
        run = subprocess.run([sys.executable, "-B", __file__, phase, cell, str(artifact)],
                             timeout=40, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        result = json.loads(run.stdout)
        assert result.pop("phase") == phase
        results.append(result)
    assert results[0] == results[1]


@pytest.mark.parametrize(
    ("autocast_scope", "state_dtype"),
    [("collection", "float32"), ("collection", "bfloat16"),
     ("forward", "float32"), ("forward", "bfloat16"), ("off", "float32")],
)
def test_native_replay_accepts_actor_carry_across_autocast_and_lane_reset(autocast_scope, state_dtype):
    def build_learner():
        return build("LSTM", window=ReplayWindow(burn_in=0, learning=1, horizon=1),
                     capacity=6, state_dtype=state_dtype)

    learner = build_learner()
    model = learner.online
    model.memory.h0.fill_(0.25)
    model.memory.c0.fill_(0.5)
    initial = model.memory.initial_state(2)
    pre_states, post_states = [], []

    def autocast_if(scope):
        return torch.autocast("cpu", dtype=torch.bfloat16) if autocast_scope == scope else nullcontext()

    def forward(observations, state):
        pre_states.append(snapshot_state(state))
        with autocast_if("forward"):
            features = model.diagnostic(observations.float() / 255).unsqueeze(1)
            values, carry = model.memory(features, state)
            scores = model.policy(values[:, 0])
        post_states.append(snapshot_state(carry))
        return scores, carry

    lanes = [ScriptedEnv((80, False, False, 3), (81, True, False, 0)), ScriptedEnv()]
    vector = DummyVecEnv([lambda lane=lane: wrap(lane) for lane in lanes])
    try:
        actor_options = {"autocast_dtype": torch.bfloat16} if autocast_scope == "forward" else {}
        session = RecurrentActorSession(
            SB3VecEnvAdapter(vector, require_native_boundaries=True), (0, 1),
            initial_state=model.memory.initial_state, forward=forward, **actor_options,
        )
        session.reset()
        choices = (BehaviorChoice("greedy"),) * 2
        rng = np.random.default_rng(13)
        learner.attach_actor_collection(session, lambda scores: select_behavior(scores, choices, rng=rng))
        with autocast_if("collection"):
            assert learner.collect(3) == 6
    finally:
        vector.close()

    live_dtype = torch.float32 if autocast_scope == "off" else torch.bfloat16
    assert all(part.dtype == torch.float32 for part in pre_states[0])
    assert all(part.dtype == live_dtype for state in post_states for part in state)
    for continuing, reset_template, before in zip(post_states[1], initial, pre_states[2], strict=True):
        torch.testing.assert_close(before[:, :1], reset_template[:, :1].to(live_dtype), rtol=0, atol=0)
        assert not torch.equal(before[:, :1], continuing[:, :1])
        torch.testing.assert_close(before[:, 1:], continuing[:, 1:], rtol=0, atol=0)

    storage_dtype = getattr(torch, state_dtype)
    assert learner.counters.collected_sequences == learner.counters.real_agent_decisions == len(learner.replay) == 6
    for index in range(len(learner.replay)):
        row = learner.replay[index]
        lane, step = row.actor_id, row.start_step_id
        assert row.reset[0].item() == (step == 0 or (step, lane) == (2, 0))
        assert row.terminated[0].item() == ((step, lane) == (1, 0))
        for part, expected in zip(row.pre_state, pre_states[step], strict=True):
            torch.testing.assert_close(part, expected[:, lane:lane + 1].to(storage_dtype), rtol=0, atol=0)

    state = learner.state_dict()
    restored = RecurrentLearner.load_state_dict(state, build=build_learner)
    assert_equal(restored.state_dict(), state)
    batch = learner.sample_batch()
    assert all(part.dtype == storage_dtype for part in batch.pre_state)
    assert_equal(asdict(restored.sample_batch()), asdict(batch))


def test_rejected_publication_preserves_counters_fifo_and_pending_context(monkeypatch):
    learner = build("GRU")
    vector, session = attach(learner)
    try:
        assert learner.collect() == 2  # Both lanes are pending.
        failure = RuntimeError("synthetic FIFO write failure")

        def reject(_rows):
            raise failure

        with monkeypatch.context() as patch:
            patch.setattr(learner.replay, "append_many", reject)
            with pytest.raises(RuntimeError) as failure_at_tick:
                learner.collect()  # Lane zero times out and tries to publish.
            assert failure_at_tick.value is failure
            with pytest.raises(RuntimeError, match="reset"):
                learner.collect()
            with pytest.raises(RuntimeError) as failure_at_drain:
                learner.drain_collection()
            assert failure_at_drain.value is failure
        assert learner.counters.real_agent_decisions == 2
        assert learner.counters.collected_sequences == len(learner.replay) == 0
        assert learner.drain_collection() == 2
        assert [learner.replay[i].sequence_id for i in range(2)] == [0, 1]
        assert all(not learner.replay[i].truncated.any() for i in range(2))
        session.reset()
        assert learner.collect() == 2
        assert learner.drain_collection() == 2
        assert learner.counters.real_agent_decisions == learner.counters.collected_sequences == 4
        learner.state_dict()
    finally:
        vector.close()


def test_restore_rejects_counters_inconsistent_with_padded_fifo_history():
    learner = build("GRU")
    collect_checkpoint_fixture(learner)
    before = learner.state_dict()
    corrupt = deepcopy(before)
    corrupt["learner_counters"]["real_agent_decisions"] += 1
    with pytest.raises(ValueError, match="decision counters"):
        RecurrentLearner.load_state_dict(corrupt, build=lambda: build("GRU"))
    assert_equal(learner.state_dict(), before)


if __name__ == "__main__":
    main(*sys.argv[1:])
