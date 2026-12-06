import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from atari_rl.evaluation import collect_episodes


class Toy(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (1,), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, truncate):
        self.resets = 0
        self.truncate = truncate

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.t = 0
        return np.array([200], dtype=np.uint8), {}

    def step(self, action):
        self.t += 1
        done = self.t == 2
        return np.array([self.t], dtype=np.uint8), 2.5, done and not self.truncate, done and self.truncate, {}


class Policy:
    def __init__(self):
        self.calls = []

    def predict(self, obs, *, state, episode_start, deterministic):
        self.calls.append((int(obs[0][0]), state, bool(episode_start[0]), deterministic))
        return np.array([0]), (state or 0) + 1


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_boundaries_and_policy_state(truncate, vector):
    toy = Toy(truncate)
    env = DummyVecEnv([lambda: toy]) if vector else toy
    p = Policy()
    scores = collect_episodes(env, p, episodes=2, seed=3, deterministic=True)
    assert [r["return"] for r in scores] == [5, 5]
    assert all(r["length"] == 2 and r["truncated"] == truncate for r in scores)
    assert all(r["terminated"] == (not truncate) for r in scores)
    assert all(r["final_observation_sha256"] == scores[0]["final_observation_sha256"] for r in scores)
    assert scores[0]["final_observation_sha256"] == __import__("hashlib").sha256(bytes([2])).hexdigest()
    assert toy.resets == (3 if vector else 2)
    assert p.calls == [(200, None, True, True), (1, 1, False, True)] * 2
    other = Policy()
    result = collect_episodes(env, other, episodes=2, seed=3, deterministic=True)
    assert result == scores and other.calls == p.calls
    env.close()


def test_stochastic_policy_mode():
    p = Policy()
    collect_episodes(Toy(False), p, episodes=1, seed=3, deterministic=False)
    assert not any(call[-1] for call in p.calls)


class CheckpointImages(gym.Env):
    def __init__(self, *, actions=2, dtype=np.uint8):
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=dtype)
        self.action_space = gym.spaces.Discrete(actions)
        self.resets = self.steps = 0
        self.closed = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        return self.observation_space.low.copy(), {}

    def step(self, action):
        self.steps += 1
        return self.observation_space.low.copy(), 1.0, True, False, {}

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def trained_checkpoint(tmp_path_factory):
    from atari_rl import training
    from atari_rl.artifacts import Run
    from atari_rl.config import load_config, seeds_for

    config = load_config("configs/assault.toml", "legacy", "smoke")
    config["model"].update(features_dim=16, d_model=16, num_heads=2, ff_dim=16)
    config["budget"].update(decisions=4, learning_starts=3, buffer_size=8)
    config["dqn"]["batch_size"] = 1
    effective = dict(config["protocol"], actions=["NOOP", "FIRE"])
    run_dir = tmp_path_factory.mktemp("checkpoint-identity") / "training"

    with pytest.MonkeyPatch.context() as patch, Run(run_dir, {"config": config, "seeds": seeds_for(42)}) as run:
        patch.setattr(training, "make_env", lambda *args, **kwargs: (CheckpointImages(), effective, None))
        training.train_reference(run, config, seeds_for(42))
        run.phase("evaluation", status="completed")
        run.complete()
    return run_dir


@pytest.mark.parametrize(
    "case,error",
    [
        ("matching", None),
        ("steps", "checkpoint training decisions"),
        ("updates", "checkpoint optimizer updates"),
        ("noninteger-updates", "manifest optimizer updates"),
        ("observation-space", "Observation spaces do not match"),
        ("action-space", "Action spaces do not match"),
        ("evaluation-action-order", "ordered action meanings"),
        ("checkpoint-action-order", "checkpoint ordered action meanings"),
        ("legacy", None),
        ("legacy-action-order", "ordered action meanings"),
        ("legacy-missing-fields", None),
    ],
)
def test_checkpoint_identity_before_evaluation(tmp_path, monkeypatch, trained_checkpoint, case, error):
    import json
    import shutil

    from stable_baselines3 import DQN

    from atari_rl import evaluation
    from atari_rl.artifacts import digest

    manifest = json.loads((trained_checkpoint / "manifest.json").read_text())
    training = manifest["training"]
    source = trained_checkpoint / "checkpoint.zip"
    checkpoint = tmp_path / source.name
    if case.startswith("legacy"):
        model = DQN.load(source, device="cpu", custom_objects={"buffer_size": 1})
        vars(model).pop("atari_action_meanings", None)
        model.save(checkpoint)
        training["checkpoint"]["sha256"] = digest(checkpoint)
    else:
        shutil.copyfile(source, checkpoint)
    assert digest(checkpoint) == training["checkpoint"]["sha256"]

    effective = dict(training["protocol"])
    if case == "steps":
        training["decisions"] += 1
    elif case == "updates":
        training["optimizer_updates"] += 1
    elif case == "noninteger-updates":
        training["optimizer_updates"] = float(training["optimizer_updates"])
    elif case in {"evaluation-action-order", "checkpoint-action-order", "legacy-action-order"}:
        effective["actions"] = list(reversed(effective["actions"]))
        if case == "checkpoint-action-order":
            training["protocol"]["actions"] = effective["actions"]
    elif case == "legacy-missing-fields":
        for key in ("decisions", "optimizer_updates", "protocol"):
            del training[key]

    env = CheckpointImages(
        actions=3 if case == "action-space" else 2,
        dtype=np.float32 if case == "observation-space" else np.uint8,
    )
    constructed = []

    def make_eval_env(*args, **kwargs):
        constructed.append(env)
        return env, effective, None

    monkeypatch.setattr(evaluation, "make_env", make_eval_env)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "evaluation.json"

    if error is not None:
        with pytest.raises(ValueError, match=error):
            evaluation.evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
        receipt = json.loads(output.read_text())
        assert receipt["status"] == "failed" and "episodes" not in receipt
        assert env.resets == env.steps == 0
        assert env.closed == bool(constructed)
    else:
        receipt = evaluation.evaluate_checkpoint(tmp_path, output, episodes=1, mode="deterministic")
        assert receipt["status"] == "completed" and env.steps == 1
        assert env.closed
        if case == "legacy-missing-fields":
            assert receipt["checkpoint_identity"] == {
                "decisions": None, "optimizer_updates": None, "action_meanings_source": "unverified",
            }
        else:
            assert receipt["checkpoint_identity"] == {
                "decisions": 4, "optimizer_updates": 1,
                "action_meanings_source": "training_manifest" if case == "legacy" else "checkpoint",
            }


@pytest.mark.parametrize("fail_receipt", [False, True])
def test_evaluation_preserves_interruption_when_cleanup_fails(tmp_path, monkeypatch, trained_checkpoint, fail_receipt):
    import json

    from atari_rl import evaluation

    original = KeyboardInterrupt("evaluation cancelled")
    env = CheckpointImages()

    def fail_rollout(*_args, **_kwargs):
        raise original

    def fail_close():
        env.closed = True
        raise OSError("evaluation environment close failed")

    def fail_write(*_args, **_kwargs):
        raise PermissionError("evaluation receipt write denied")

    monkeypatch.setattr(env, "close", fail_close)
    manifest = json.loads((trained_checkpoint / "manifest.json").read_text())
    protocol = manifest["training"]["protocol"]
    monkeypatch.setattr(evaluation, "make_env", lambda *_a, **_kw: (env, protocol, None))
    monkeypatch.setattr(evaluation, "collect_episodes", fail_rollout)
    if fail_receipt:
        monkeypatch.setattr(evaluation, "atomic_json", fail_write)

    output = tmp_path / "evaluation.json"
    with pytest.raises(KeyboardInterrupt) as caught:
        evaluation.evaluate_checkpoint(trained_checkpoint, output, episodes=1, mode="deterministic")
    assert caught.value is original and env.closed
    assert any("environment close failed" in note for note in original.__notes__)
    if fail_receipt:
        assert any("receipt write denied" in note for note in original.__notes__)
        assert not output.exists()
    else:
        receipt = json.loads(output.read_text())
        assert receipt["status"] == "interrupted"
        assert receipt["reason"] == {
            "type": "KeyboardInterrupt", "message": "evaluation cancelled", "notes": original.__notes__,
        }
