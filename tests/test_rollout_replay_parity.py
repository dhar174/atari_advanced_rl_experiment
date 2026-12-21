"""R07 frozen online parity on CPU with synthetic environments."""

from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from atari_rl.actors import BehaviorChoice, RecurrentActorSession, select_behavior
from atari_rl.adapters.sb3_env import SB3VecEnvAdapter
from atari_rl.learners.readout import readout_replay, unroll_recurrent
from atari_rl.models import build_advanced_model
from atari_rl.models.state import merge_lanes, snapshot_state, state_parts
from atari_rl.recurrent_replay import BehaviorProvenance, ReplayWindow
from atari_rl.recurrent_replay_store import RecurrentReplaySpec, RecurrentReplayStore, RecurrentUniformSampler
from atari_rl.replay_windows import ReplayWindowAssembler
from advanced_smoke import small
from test_native_env_boundaries import ScriptedEnv, wrap


ACTORS = (41, 7)  # Vector lane order deliberately differs from sorted ID order.
WINDOW = ReplayWindow(burn_in=1, learning=2, horizon=2)
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}
EXACT = {"rtol": 0, "atol": 0}


class ScriptedLane(ScriptedEnv):
    def __init__(self, lane, shape, actions):
        scripts = (
            ((31, False, False, 3), (32, False, False, 3), (33, False, False, 3),
             (201, True, False, 3), (71, False, False, 3), (72, False, False, 3), (73, False, False, 3)),
            ((51, False, False, 3), (212, False, True, 3), (81, False, False, 3),
             (82, False, False, 3), (83, False, False, 3), (84, False, False, 3), (85, False, False, 3)),
        )
        super().__init__(*scripts[lane])
        self.observation_space = gym.spaces.Box(0, 255, shape, dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(actions)
        self.pattern = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
        self.first = (11, 21)[lane]

    def pixels(self, token):
        return ((self.pattern + token) % 256).astype(np.uint8)

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        return self.pixels(self.first + 100 * (self.resets - 1)), info

    def step(self, action):
        token, reward, terminated, truncated, info = super().step(action)
        return self.pixels(token.item()), reward, terminated, truncated, info


class SumModel(torch.nn.Module):
    """Integer-valued carry and scores make the stitched history hand-checkable."""

    def initial_state(self, batch_size):
        return torch.full((1, batch_size, 1), 3.0)

    def forward(self, observations, state):
        post = state + observations[:, 0].unsqueeze(0)
        return torch.cat((post[0], -post[0]), dim=-1).unsqueeze(1), post


def collect_history(model, *, shape, actions, cell, layers, hidden, feature=lambda: None, head=None):
    store = RecurrentReplayStore(RecurrentReplaySpec(
        capacity=24, window=WINDOW, observation_shape=shape, observation_dtype="uint8",
        actions=actions, cell=cell, layers=layers, hidden=hidden,
    ))
    assembler = ReplayWindowAssembler(WINDOW, ACTORS)
    lanes = [ScriptedLane(index, shape, actions) for index in range(len(ACTORS))]
    vector = DummyVecEnv([lambda lane=lane: wrap(lane) for lane in lanes])
    records, outputs = {}, {}
    rng = np.random.default_rng(13)

    def forward(observations, state):
        prediction, post = model(observations.unsqueeze(1), state)
        return prediction[:, 0], post

    def publish(tick):
        latest = feature()
        for lane, step in enumerate(tick):
            key = step.actor_id, step.step_id
            records[key] = step
            outputs[key] = (scores[lane].clone(), latest[lane, 0].clone() if latest is not None else None)
        assembler.append_tick(tick, publish=store.append_many)

    def choose(predictions):
        nonlocal scores
        scores = predictions
        lane_zero = BehaviorChoice("warmup_random", policy_version=6) if index < 3 else greedy
        return select_behavior(predictions, (lane_zero, greedy), rng=rng)

    scores = None
    greedy = BehaviorChoice("greedy", head=head, policy_version=6)
    try:
        actor = RecurrentActorSession(SB3VecEnvAdapter(vector, require_native_boundaries=True), ACTORS,
                                      initial_state=model.initial_state, forward=forward, starting_episode=8)
        actor.reset(seed=42)
        for index in range(7):
            actor.collect(choose, publish)
        assembler.drain(publish=store.append_many)
        for actor_id, lane in zip(ACTORS, lanes, strict=True):
            assert lane.actions == [records[actor_id, step].action for step in range(7)]
    finally:
        vector.close()
    return store, records, outputs


def close(actual, expected, context, field, tolerance):
    torch.testing.assert_close(actual, expected, **tolerance, msg=lambda detail: f"{context} {field}: {detail}")


def close_state(actual, expected, context, field, tolerance):
    actual_parts, expected_parts = state_parts(actual), state_parts(expected)
    assert len(actual_parts) == len(expected_parts), f"{context} {field} carry structure"
    for part, got, want in zip(("h", "c"), actual_parts, expected_parts):
        close(got, want, context, f"{field}.{part}", tolerance)


def capture_trace(feature=lambda: None):
    entries = {}

    def trace(time, lanes, pre, post):
        latest = feature()
        for index, lane in enumerate(lanes.tolist()):
            key = lane, time
            assert key not in entries, f"duplicate replay visit {key}"
            slot = slice(index, index + 1)
            entries[key] = (snapshot_state(pre, slot), snapshot_state(post, slot),
                            latest[index, 0].clone() if latest is not None else None)

    return entries, trace


def check_sample(model, batch, records, outputs, feature):
    visited, trace = capture_trace(feature)
    # Replay the frozen online stream from its own actor's carry.
    result = readout_replay(model, batch, seed=batch.pre_state, trace=trace)
    transitions = [mask.nonzero().flatten().tolist() for mask in batch.transition_valid]
    assert visited.keys() == {tuple(index) for index in batch.observation_valid.nonzero().tolist()}
    for lane, offset in sorted(visited, key=lambda item: (item[1], item[0])):
        sequence, acted = batch.sequences[lane], transitions[lane]
        step_id = sequence.start_step_id + offset - acted[0]
        context = (f"actor={sequence.actor_id} episode={sequence.episode_id} segment={sequence.segment_id} "
                   f"step={step_id} offset={offset}")
        pre, post, replay_feature = visited[lane, offset]
        prediction = result.outputs[lane, offset]
        if offset in acted:
            step = records[sequence.actor_id, step_id]
            assert (step.episode_id, step.segment_id) == (sequence.episode_id, sequence.segment_id), context
            assert batch.reset[lane, offset].item() == step.observation_reset, context
            assert batch.actions[lane, offset].item() == step.action, context
            assert batch.terminated[lane, offset].item() == step.terminated, context
            assert batch.truncated[lane, offset].item() == step.truncated, context
            behavior = sequence.behavior[acted.index(offset)]
            assert behavior == BehaviorProvenance(**step.behavior), context
            assert torch.equal(batch.observations[lane, offset], torch.from_numpy(step.observation)), context
            actor_prediction, actor_feature = outputs[sequence.actor_id, step_id]
            close_state(pre, step.pre_state, context, "pre", TOLERANCE)
            close_state(post, step.post_state, context, "post", TOLERANCE)
            close(prediction, actor_prediction, context, "quantiles", TOLERANCE)
            close(replay_feature, actor_feature, context, "recurrent output", TOLERANCE)
            if behavior.source == "greedy":
                assert prediction[behavior.head].mean(-1).argmax().item() == step.action, context
        else:
            # A row's final lookahead has no action in this row. Read it from the actor's
            # preceding carry independently, leaving the live actor history untouched.
            assert offset == acted[-1] + 1, context
            last = records[sequence.actor_id, step_id - 1]
            successor = last.terminal_observation if last.boundary.autoreset else last.next_observation
            if last.boundary.autoreset:
                assert not np.array_equal(successor, last.next_observation), context
            expected_obs = torch.from_numpy(successor)
            assert torch.equal(batch.observations[lane, offset], expected_obs), context
            assert not batch.reset[lane, offset], context
            expected, end = model(expected_obs[None, None], last.post_state)
            close_state(pre, last.post_state, context, "successor pre", TOLERANCE)
            close_state(post, end, context, "successor post", TOLERANCE)
            close(prediction, expected[0, 0], context, "successor quantiles", TOLERANCE)
            close(replay_feature, feature()[0, 0], context, "successor recurrent output", TOLERANCE)
            close(result.final_outputs[lane], expected[0, 0], context, "final quantiles", TOLERANCE)
            close_state(snapshot_state(result.final_state, slice(lane, lane + 1)), end, context,
                        "final carry", TOLERANCE)


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
@pytest.mark.parametrize("learned", [False, True], ids=["fixed-start", "learned-start"])
@torch.no_grad()
def test_native_actor_sampled_replay_parity(cell, learned):
    # Reduced CPU configuration from the model smoke suite, with all real model stages intact.
    config = replace(small(cell, learned), encoding="raw_uint8")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        model = build_advanced_model(config).eval().requires_grad_(False)
    if learned:
        model.memory_core.h0.fill_(0.2)
        if cell == "LSTM":
            model.memory_core.c0.fill_(-0.3)
    latest_feature = None

    def record_feature(_module, _inputs, result):
        nonlocal latest_feature
        latest_feature = result[0].detach().clone()

    handle = model.memory_core.register_forward_hook(record_feature)
    try:
        feature = lambda: latest_feature
        store, records, outputs = collect_history(model, shape=config.chw, actions=config.value.actions,
                                                  cell=cell, layers=2, hidden=config.memory.hidden_size,
                                                  feature=feature, head=1)
        sampler = RecurrentUniformSampler(31)
        batch = sampler.sample(store, len(store))
        assert {sequence.actor_id for sequence in batch.sequences} == set(ACTORS)
        assert len(set(batch.observation_valid.sum(dim=1).tolist())) > 1
        assert (~batch.observation_valid[:, -1]).any()
        assert {(step.terminated, step.truncated) for step in records.values() if step.boundary.episode_reset} == {
            (True, False), (False, True),
        }
        assert batch.terminated.any() and batch.truncated.any()
        assert any(batch.burn_in[lane].any() and not batch.reset[lane].any()
                   and sequence.behavior[0].source == "warmup_random"
                   for lane, sequence in enumerate(batch.sequences))
        assert {step.behavior["source"] for step in records.values() if step.step_id == 0} == {
            "warmup_random", "greedy",
        }
        check_sample(model, batch, records, outputs, feature)
        check_sample(model, sampler.sample(store, 1), records, outputs, feature)
    finally:
        handle.remove()


@torch.no_grad()
def test_exact_parity_across_terminal_and_timeout_resets_inside_readout():
    model = SumModel().eval()
    store, records, outputs = collect_history(model, shape=(1,), actions=2, cell="GRU", layers=1, hidden=1)
    observations = torch.full((2, 4, 1), 255, dtype=torch.uint8)
    valid = torch.zeros((2, 4), dtype=torch.bool)
    reset = torch.zeros_like(valid)
    burn_in = torch.zeros_like(valid)
    seeds = []
    acted_steps = ((3, None, 4, 5), (1, None, None, 2))

    # The FIFO stores separate segments. For the traversal interface, stitch an old
    # row's last action and final observation to the next row's reset prefix.
    for lane, (actor_id, end_flag, new_start, prefix_length) in enumerate(zip(
        ACTORS, ("terminated", "truncated"), (2, 3), (2, 1), strict=True,
    )):
        old = next(row for row in store if row.actor_id == actor_id and getattr(row, end_flag).any())
        new = next(row for row in store if row.actor_id == actor_id and row.episode_id == old.episode_id + 1)
        old_end = getattr(old, end_flag).nonzero().item()
        new_begin = new.reset.nonzero().item()
        observations[lane, :2] = old.observations[old_end:old_end + 2]
        observations[lane, new_start:] = new.observations[new_begin:new_begin + prefix_length]
        valid[lane, :2] = old.observation_valid[old_end:old_end + 2]
        valid[lane, new_start:] = new.observation_valid[new_begin:new_begin + prefix_length]
        reset[lane, new_start:] = new.reset[new_begin:new_begin + prefix_length]
        burn_in[lane, 0] = True
        seeds.append(records[actor_id, acted_steps[lane][0]].pre_state)

    assert observations.squeeze(-1).tolist() == [[33, 201, 111, 71], [51, 212, 255, 121]]
    # Terminal and timeout final observations are read in the old episode. There is
    # no acted transition from either final observation to the following reset.
    # Old carry starts at 3+11+31+32=77 for actor 41 and 3+21=24 for actor 7.
    expected_pre = torch.tensor([[77., 110., 3., 114.], [24., 75., 0., 3.]])
    expected_post = torch.tensor([[110., 311., 114., 185.], [75., 287., 0., 124.]])
    expected_scores = torch.stack((expected_post, -expected_post), dim=-1)
    seed = merge_lanes(seeds)

    def compare(values, resets, carry):
        visited, trace = capture_trace()
        result = unroll_recurrent(model, values, observation_valid=valid, reset=resets,
                                  burn_in=burn_in, seed=carry, trace=trace)
        assert visited.keys() == {tuple(index) for index in valid.nonzero().tolist()}
        for lane, offset in sorted(visited, key=lambda item: (item[1], item[0])):
            actor_id = ACTORS[lane]
            step_id = acted_steps[lane][offset]
            context = f"actor={actor_id} offset={offset}"
            pre, post, _ = visited[lane, offset]
            close(pre, expected_pre[lane, offset].reshape(1, 1, 1), context, "exact pre", EXACT)
            close(post, expected_post[lane, offset].reshape(1, 1, 1), context, "exact post", EXACT)
            close(result.outputs[lane, offset], expected_scores[lane, offset], context, "exact scores", EXACT)
            if step_id is not None:
                step = records[actor_id, step_id]
                context += f" episode={step.episode_id} segment={step.segment_id} step={step_id}"
                close_state(pre, step.pre_state, context, "actor pre", EXACT)
                close_state(post, step.post_state, context, "actor post", EXACT)
                close(result.outputs[lane, offset], outputs[actor_id, step_id][0], context, "actor scores", EXACT)
        close(result.outputs[~valid], expected_scores[~valid], "masked observation", "scores", EXACT)
        close(result.final_outputs, expected_scores[:, -1], "final observations", "scores", EXACT)
        close_state(result.final_state, expected_post[:, -1].reshape(1, 2, 1), "final observations", "carry", EXACT)

    compare(observations, reset, seed)
    with pytest.raises(AssertionError, match="actor=41 offset=0 exact pre"):
        compare(observations, reset, seed.flip(dims=(1,)))
    missing_reset = reset.clone()
    missing_reset[0, 2] = False
    with pytest.raises(AssertionError, match="actor=41 offset=2 exact pre"):
        compare(observations, missing_reset, seed)
    substituted = observations.clone()
    substituted[1, 1] = observations[1, 3]
    with pytest.raises(AssertionError, match="actor=7 offset=1 exact post"):
        compare(substituted, reset, seed)
