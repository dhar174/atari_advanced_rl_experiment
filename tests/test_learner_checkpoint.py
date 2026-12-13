import errno
import json
import shutil

import pytest
import torch

from atari_rl import evaluation, learner_checkpoint, training
from atari_rl.artifacts import Run, atomic_json, digest
from atari_rl.config import seeds_for

from test_profiling import Images, assert_exact, toy_config


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    config = toy_config()
    config["dqn"]["target_update_interval"] = 1_000
    effective = dict(config["protocol"], actions=["NOOP", "FIRE", "UP"])
    seeds = seeds_for(42)
    run_dir = tmp_path_factory.mktemp("learner-checkpoints") / "train"
    build_model = training.build_model
    models = []

    def capture_model(env, config):
        model = build_model(env, config)
        models.append(model)
        return model

    with pytest.MonkeyPatch.context() as patch, Run(run_dir, {"config": config, "seeds": seeds}) as run:
        patch.setattr(training, "make_env", lambda *_args, **_kwargs: (Images(), effective, None))
        patch.setattr(training, "build_model", capture_model)
        training.train_reference(run, config, seeds, save_learner_state=True)
        run.phase("evaluation", status="completed")
        run.complete()
    return run_dir, models[0]


def test_opted_in_training_publishes_reconstructable_learner_checkpoint(trained_run, monkeypatch):
    run_dir, original = trained_run
    manifest = json.loads((run_dir / "manifest.json").read_text())
    ref = manifest["training"]["learner_checkpoint"]
    assert manifest["training"]["checkpoint"]["path"] == "checkpoint.zip"
    assert ref["path"] == "learner-state.pt"
    assert ref["sha256"] == digest(run_dir / ref["path"])
    assert ref["checkpoint_version"] == 1
    assert ref["run_id"] == manifest["run_id"]

    effective = manifest["training"]["protocol"]
    monkeypatch.setattr(learner_checkpoint, "make_env", lambda *_args, **_kwargs: (Images(), effective, None))
    restored = learner_checkpoint.load_learner_checkpoint(run_dir)
    model = restored.model
    try:
        assert restored.checkpoint_id == ref["checkpoint_id"]
        assert restored.run_id == ref["run_id"]
        assert restored.config == manifest["config"]
        assert model is not original
        assert original.policy.optimizer.state
        online = original.q_net.state_dict()
        target = original.q_net_target.state_dict()
        assert any(not torch.equal(value, target[key]) for key, value in online.items())
        assert_exact(model.q_net.state_dict(), online)
        assert_exact(model.q_net_target.state_dict(), target)
        assert_exact(model.policy.optimizer.state_dict(), original.policy.optimizer.state_dict())
        assert model.num_timesteps == original.num_timesteps == 8
        assert model._n_updates == original._n_updates == 6
        assert model._n_calls == original._n_calls == 8
        assert model._episode_num == original._episode_num == 8
        assert restored.sections == {
            "online_network": "restored",
            "target_network": "restored",
            "optimizer": "restored",
            "learner_counters": "restored",
            "scaler": "not_applicable",
            "fixed_prior": "not_applicable",
            "replay": "not_captured",
            "sampler": "not_captured",
            "rng": "not_captured",
            "schedules": "not_captured",
        }
        assert restored.scaler_state is None
        assert restored.fixed_prior_state is None
        assert model.replay_buffer.size() == 0
    finally:
        model.get_env().close()


def test_default_training_only_publishes_sb3_checkpoint(tmp_path, monkeypatch):
    config, seeds = toy_config(), seeds_for(42)
    monkeypatch.setattr(training, "make_env", lambda *_args, **_kwargs: (Images(), config["protocol"], None))

    def unexpected_save(*_args, **_kwargs):
        pytest.fail("default training tried to save learner state")

    monkeypatch.setattr(training, "save_learner_checkpoint", unexpected_save)
    run_dir = tmp_path / "default"
    with Run(run_dir, {"config": config, "seeds": seeds}) as run:
        training.train_reference(run, config, seeds)
        run.phase("evaluation", status="completed")
        run.complete()

    manifest = json.loads((run_dir / "manifest.json").read_text())
    checkpoint = manifest["training"]["checkpoint"]
    assert checkpoint["path"] == "checkpoint.zip"
    assert checkpoint["sha256"] == digest(run_dir / checkpoint["path"])
    assert "learner_checkpoint" not in manifest["training"]
    assert not (run_dir / "learner-state.pt").exists()


def test_failed_learner_state_save_leaves_sb3_checkpoint_evaluable(tmp_path, monkeypatch):
    config, seeds = toy_config(), seeds_for(42)
    effective = dict(config["protocol"], actions=["NOOP", "FIRE", "UP"])
    for module in (training, evaluation):
        monkeypatch.setattr(module, "make_env", lambda *_args, **_kwargs: (Images(), effective, None))
    run_dir = tmp_path / "failed-save"
    error = OSError(errno.ENOSPC, "test learner-state write failed")

    def fail_save(*_args, **_kwargs):
        published = json.loads((run_dir / "manifest.json").read_text())["training"]
        assert published["status"] == "completed"
        assert published["checkpoint"]["sha256"] == digest(run_dir / "checkpoint.zip")
        raise error

    monkeypatch.setattr(training, "save_learner_checkpoint", fail_save)
    with pytest.raises(OSError) as caught:
        with Run(run_dir, {"config": config, "seeds": seeds}) as run:
            training.train_reference(run, config, seeds, save_learner_state=True)
    assert caught.value is error

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["training"]["status"] == "completed"
    assert manifest["training"]["learner_checkpoint_error"] == {"type": "OSError", "message": str(error)}
    assert "learner_checkpoint" not in manifest["training"]
    assert not (run_dir / "learner-state.pt").exists()
    output = tmp_path / "evaluation.json"
    evaluation.evaluate_checkpoint(run_dir, output, episodes=1, mode="deterministic")
    receipt = json.loads(output.read_text())
    assert receipt["status"] == "completed"
    assert receipt["checkpoint"] == manifest["training"]["checkpoint"]


@pytest.fixture
def copied_checkpoint(trained_run, tmp_path):
    run_dir, _ = trained_run
    manifest = json.loads((run_dir / "manifest.json").read_text())
    name = manifest["training"]["learner_checkpoint"]["path"]
    path = tmp_path / name
    shutil.copyfile(run_dir / name, path)
    return manifest, path


def save_modified_payload(path, manifest, payload):
    torch.save(payload, path)
    manifest["training"]["learner_checkpoint"]["sha256"] = digest(path)
    atomic_json(path.parent / "manifest.json", manifest)


def test_supplied_scaler_and_fixed_prior_payloads_round_trip(trained_run, tmp_path, monkeypatch):
    run_dir, model = trained_run
    manifest = json.loads((run_dir / "manifest.json").read_text())
    effective = manifest["training"]["protocol"]
    scaler = torch.amp.GradScaler("cpu", init_scale=2048.0, growth_interval=8)
    weight = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler.scale(weight.square()).backward()
    scaler.step(optimizer)
    scaler.update()
    prior = torch.nn.Linear(3, 2).requires_grad_(False)
    manifest["training"]["learner_checkpoint"] = learner_checkpoint.save_learner_checkpoint(
        model, tmp_path / "learner-state.pt", run_id=manifest["run_id"], config=manifest["config"],
        protocol=effective, seeds=manifest["seeds"], scaler_state=scaler.state_dict(),
        fixed_prior_state=prior.state_dict(),
    )
    atomic_json(tmp_path / "manifest.json", manifest)
    monkeypatch.setattr(learner_checkpoint, "make_env", lambda *_args, **_kwargs: (Images(), effective, None))

    restored = learner_checkpoint.load_learner_checkpoint(tmp_path)
    try:
        assert restored.sections["scaler"] == restored.sections["fixed_prior"] == "available"
        restored_scaler = torch.amp.GradScaler("cpu")
        restored_scaler.load_state_dict(restored.scaler_state)
        assert restored_scaler.state_dict() == scaler.state_dict()
        restored_prior = torch.nn.Linear(3, 2).requires_grad_(False)
        restored_prior.load_state_dict(restored.fixed_prior_state, strict=True)
        assert_exact(restored_prior.state_dict(), prior.state_dict())
    finally:
        restored.model.get_env().close()


@pytest.mark.parametrize(
    "field,replacement,error",
    [
        ("checkpoint_version", None, "missing checkpoint_version"),
        ("checkpoint_version", 99, "unsupported learner checkpoint checkpoint_version"),
        ("checkpoint_version", True, "unsupported learner checkpoint checkpoint_version"),
        ("checkpoint_id", "different-checkpoint", "checkpoint ID"),
        ("run_id", "different-run", "originating run ID"),
        ("online_network_state", None, "online_network_state"),
        ("target_network_state", None, "target_network_state"),
        ("optimizer_state", None, "optimizer_state"),
        ("learner_counters", None, "learner_counters"),
    ],
)
def test_rejects_invalid_checkpoint_metadata_and_required_sections(
    copied_checkpoint, monkeypatch, field, replacement, error,
):
    manifest, path = copied_checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if replacement is None:
        del payload[field]
    else:
        payload[field] = replacement
    save_modified_payload(path, manifest, payload)
    def unexpected_environment(*_args, **_kwargs):
        pytest.fail("invalid checkpoint built an environment")

    monkeypatch.setattr(learner_checkpoint, "make_env", unexpected_environment)
    with pytest.raises(ValueError, match=error):
        learner_checkpoint.load_learner_checkpoint(path.parent)


@pytest.mark.parametrize(
    "field,replacement,error",
    [
        ("sha256", "0" * 64, "digest mismatch"),
        ("path", "../learner-state.pt", "inside the run directory"),
        ("run_id", "different-run", "originating run ID"),
    ],
)
def test_rejects_invalid_manifest_reference(copied_checkpoint, field, replacement, error):
    manifest, path = copied_checkpoint
    manifest["training"]["learner_checkpoint"][field] = replacement
    atomic_json(path.parent / "manifest.json", manifest)
    with pytest.raises(ValueError, match=error):
        learner_checkpoint.load_learner_checkpoint(path.parent)


def test_rejects_non_state_archive_even_with_matching_digest(copied_checkpoint):
    manifest, path = copied_checkpoint
    path.write_bytes(b"invalid checkpoint contents")
    manifest["training"]["learner_checkpoint"]["sha256"] = digest(path)
    atomic_json(path.parent / "manifest.json", manifest)
    with pytest.raises(ValueError, match="state-dictionary ZIP"):
        learner_checkpoint.load_learner_checkpoint(path.parent)


@pytest.mark.parametrize(
    "section,key,value,error",
    [
        ("model_spec", "version", 999, "incompatible learner checkpoint model specification"),
        ("config", "budget_name", "different-budget", "model configuration does not match"),
        ("learner_counters", "optimizer_updates", 7, "counters do not match"),
        ("sections", "scaler", {"status": "present"}, "scaler state"),
        ("sections", "fixed_prior", {"status": "present"}, "fixed_prior state"),
        ("sections", "replay", {"status": "present"}, "replay to be declared not_captured"),
    ],
)
def test_rejects_incompatible_model_and_incomplete_declared_state(
    copied_checkpoint, section, key, value, error,
):
    manifest, path = copied_checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload[section][key] = value
    save_modified_payload(path, manifest, payload)
    with pytest.raises(ValueError, match=error):
        learner_checkpoint.load_learner_checkpoint(path.parent)


@pytest.mark.parametrize(
    "state_name,error",
    [
        ("target_network_state", "target_network state tensor"),
        ("optimizer_state", "incompatible exp_avg"),
    ],
)
def test_failed_state_restore_closes_fresh_environment(copied_checkpoint, monkeypatch, state_name, error):
    manifest, path = copied_checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if state_name == "target_network_state":
        state = payload[state_name]
        key = next(iter(state))
        state[key] = state[key].double()
    else:
        adam_state = next(iter(payload[state_name]["state"].values()))
        adam_state["exp_avg"] = torch.zeros(1)
    save_modified_payload(path, manifest, payload)
    env = Images()
    closed = []
    monkeypatch.setattr(env, "close", lambda: closed.append(True))
    effective = manifest["training"]["protocol"]
    monkeypatch.setattr(learner_checkpoint, "make_env", lambda *_args, **_kwargs: (env, effective, None))
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=error):
        learner_checkpoint.load_learner_checkpoint(path.parent)
    assert closed == [True]
    assert env.steps == 0
    assert torch.equal(torch.random.get_rng_state(), rng)
