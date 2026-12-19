"""Gate 1 actor pre-state ownership and per-lane transition alignment."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atari_rl.actors.collector import ActorLane, collect_step


LANES = (ActorLane(7, 11, 3), ActorLane(2, 12, 9))


def increment(observations, state):
    """A known observation-dependent update, including deliberately in-place state."""
    delta = observations.reshape(len(observations), -1)[:, 0].reshape(1, -1, 1)
    if isinstance(state, tuple):
        hidden, cell = state
        cell.add_(2 * delta)
    else:
        hidden = state
    hidden.add_(delta)
    return hidden[0, :, 0], state


def choose(outputs):
    actions = outputs.to(dtype=torch.long).cpu().numpy() % 4
    return actions, tuple({"head": int(action), "source": ["oracle"]} for action in actions)


def initial_hidden():
    # Unequal layer, lane, and hidden dimensions expose an accidental axis swap.
    return torch.tensor([[[5.0], [20.0]], [[30.0], [40.0]], [[-10.0], [-20.0]]],
                        requires_grad=True)


@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
def test_gate1_pre_state_precedes_first_observation_and_is_owned(cell):
    observations = np.array([[2], [6]], dtype=np.uint8)
    hidden = initial_hidden()
    memory = initial_hidden() * -2
    state = (hidden, memory) if cell == "LSTM" else hidden
    originals = tuple(part.detach().clone() for part in state) if isinstance(state, tuple) else (
        hidden.detach().clone(),
    )
    calls = []
    saved = deque(maxlen=2)
    step_info = {"trace": [7]}
    behavior = []

    def forward(pixels, live):
        calls.append("forward")
        assert not torch.is_grad_enabled()
        return increment(pixels, live)

    def select(outputs):
        calls.append("select")
        actions, details = choose(outputs)
        behavior.extend(details)
        return actions, details

    def environment(actions):
        calls.append("step")
        assert actions.tolist() == [3, 2]
        observations[:] = [[70], [21]]
        return SimpleNamespace(
            observations=observations, rewards=np.array([1.0, -2.0]),
            dones=np.array([False, False]),
            terminated=np.array([False, False]), truncated=np.array([False, False]),
            terminal_observations=(None, None), infos=(step_info, {}),
            autoreset_infos=(None, None),
        )

    def store(records):
        calls.append("store")
        saved.extend(records)

    next_observations, live = collect_step(
        observations=observations, state=state, lanes=LANES, forward=forward,
        select_actions=select, step_environment=environment, append_steps=store,
    )
    assert calls == ["forward", "select", "step", "store"]

    # Exercise source-buffer reuse and caller mutation after collection.
    observations[:] = 0
    next_observations[:] = 0
    step_info["trace"].append(-1)
    behavior[0]["source"].append("mutated")
    with torch.no_grad():
        for tensor in ((hidden, memory, *live) if cell == "LSTM" else (hidden, live)):
            tensor.fill_(-99)

    assert [(r.actor_id, r.episode_id, r.step_id, r.action, r.reward) for r in saved] == [
        (7, 11, 3, 3, 1.0), (2, 12, 9, 2, -2.0),
    ]
    assert [int(r.observation[0]) for r in saved] == [2, 6]
    assert [int(r.next_observation[0]) for r in saved] == [70, 21]
    assert saved[0].info == {"trace": [7]}
    assert [r.behavior for r in saved] == [
        {"head": 3, "source": ["oracle"]}, {"head": 2, "source": ["oracle"]},
    ]
    for i, record in enumerate(saved):
        pre = record.pre_state if cell == "LSTM" else (record.pre_state,)
        post = record.post_state if cell == "LSTM" else (record.post_state,)
        for component, (before, after) in enumerate(zip(pre, post, strict=True)):
            expected = originals[component][:, i:i + 1]
            torch.testing.assert_close(before, expected, rtol=0, atol=0)
            torch.testing.assert_close(after, expected + (component + 1) * int(record.observation[0]),
                                       rtol=0, atol=0)
            assert before.shape == after.shape == (3, 1, 1)
            assert not before.requires_grad and not after.requires_grad
            assert before.grad_fn is after.grad_fn is None

        pixels = torch.from_numpy(record.observation[None].copy())
        from_pre = tuple(part.clone() for part in pre) if cell == "LSTM" else pre[0].clone()
        from_post = tuple(part.clone() for part in post) if cell == "LSTM" else post[0].clone()
        _, replayed = increment(pixels, from_pre)
        torch.testing.assert_close(replayed, record.post_state, rtol=0, atol=0)
        # Negative control: seeding from the post-state applies this observation twice.
        _, wrong = increment(pixels, from_post)
        wrong_hidden = wrong[0] if cell == "LSTM" else wrong
        assert not torch.equal(wrong_hidden, post[0])


def test_real_sb3_vecenv_preserves_terminating_and_continuing_lanes():
    from stable_baselines3.common.vec_env import DummyVecEnv
    from test_sb3_vec_env_adapter import SentinelEnv

    from atari_rl.adapters.sb3_env import SB3VecEnvAdapter

    env = DummyVecEnv([lambda: SentinelEnv(0, truncated=True), lambda: SentinelEnv(1)])
    try:
        bridge = SB3VecEnvAdapter(env)
        reset = bridge.reset(seed=14)
        saved = deque(maxlen=2)
        new_obs, _ = collect_step(
            observations=reset.observations, state=initial_hidden(), lanes=LANES,
            forward=increment,
            select_actions=lambda outputs: (np.array([0, 2]), ({}, {})),
            step_environment=bridge.step, append_steps=saved.extend,
        )
        ended, continuing = saved
        assert ended.truncated and not ended.terminated
        assert ended.autoreset_info["reset_count"] == 2
        assert int(ended.terminal_observation[0, 0, 0]) == 80
        assert int(ended.next_observation[0, 0, 0]) == 20
        assert int(new_obs[0, 0, 0, 0]) == 20
        assert not continuing.terminated and not continuing.truncated
        assert continuing.terminal_observation is None and continuing.autoreset_info is None
        assert int(continuing.next_observation[0, 0, 0]) == 81
        assert [r.info["lane"] for r in saved] == [0, 1]
        assert [r.reward for r in saved] == [0.0, 2.0]
    finally:
        env.close()


def test_rejects_missing_action_before_advancing_environment():
    def forbidden(*args):
        pytest.fail("invalid action batch must not step the environment or publish records")

    with pytest.raises(ValueError, match="action"):
        collect_step(
            observations=np.array([[2], [6]], dtype=np.uint8), state=initial_hidden(), lanes=LANES,
            forward=increment, select_actions=lambda _: (np.array([0]), ({}, {})),
            step_environment=forbidden, append_steps=forbidden,
        )


def test_environment_failure_escapes_without_replay_publication():
    error = RuntimeError("environment may have advanced")

    def environment(_):
        raise error

    def forbidden(_):
        pytest.fail("failed environment call must not publish records")

    with pytest.raises(RuntimeError) as caught:
        collect_step(
            observations=np.array([[2], [6]], dtype=np.uint8), state=initial_hidden(), lanes=LANES,
            forward=increment, select_actions=choose,
            step_environment=environment, append_steps=forbidden,
        )
    assert caught.value is error
