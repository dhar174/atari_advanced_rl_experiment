
"""Training recovery boundaries, checkpoint publication, and explicit resume."""

import json
from pathlib import Path
import shutil
import signal
import struct
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from stable_baselines3 import DQN

from atari_rl import checkpoint_store, learner_checkpoint, replay_checkpoint, training
from atari_rl.__main__ import main
from atari_rl.artifacts import Run, digest
from atari_rl.checkpoint_store import CheckpointPolicy, CheckpointStore, checkpoint_source
from atari_rl.config import seeds_for
from atari_rl.profiling import ProfileOptions
from test_continuation_checkpoint import make_images
from test_profiling import assert_exact, toy_config


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(training, "make_env", make_images)
    monkeypatch.setattr(learner_checkpoint, "make_env", make_images)
    config = toy_config()
    config["budget"]["buffer_size"] = 4
    return config, seeds_for(42)


def initial(config, seeds):
    return dict(config=config, seeds=seeds, root_seed=42)


def finish(run):
    run.phase("evaluation", status="completed")
    run.complete()


def test_periodic_checkpoints_and_resume_count_current_process_work(cpu, tmp_path):
    config, seeds = cpu
    parent = tmp_path / "parent"
    with Run(parent, initial(config, seeds)) as run:
        training.train_reference(
            run, config, seeds, profile=ProfileOptions(warmup_rollouts=0),
            checkpoint_policy=CheckpointPolicy("decisions", 2, keep=2),
        )
        finish(run)
    checkpoints = parent / "checkpoints"
    assert {p.name for p in checkpoints.iterdir()} == {"latest.json", "checkpoint-000003", "checkpoint-000004"}
    latest, _, ref = checkpoint_source(checkpoints / "latest.json")
    assert latest.name == "checkpoint-000004"
    assert ref["resume_capabilities"] == dict(weights_restart=True, learner_resume=True, exact_simulator_resume=False)
    manifest = read(parent / "manifest.json")
    profile = read(parent / "profile.json")
    assert manifest["training"]["profile"]["sha256"] == digest(parent / "profile.json")
    assert profile["recovery_checkpoint_io"]["published"] == 4
    events = (parent / "checkpoint-events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(event)["counters"]["decisions"] for event in events] == [2, 4, 6, 8]
    assert profile["phases"]["steady_state"]["stages"]["checkpoint_io"]["status"] == "measured"

    checkpoint = checkpoints / "checkpoint-000003"
    original = digest(checkpoint / "manifest.json")
    resumed = tmp_path / "resumed"
    with Run(resumed, initial(config, seeds) | {"resume": {}}) as run:
        training.train_reference(
            run, config, seeds, profile=ProfileOptions(warmup_rollouts=0),
            resume_source=(checkpoint, "learner_resume", config["protocol"]),
            save_learner_state=True, save_replay_state=True, save_continuation_state=True,
        )
        finish(run)
    assert digest(checkpoint / "manifest.json") == original
    result = read(resumed / "manifest.json")
    assert result["resume"]["achieved_mode"] == "learner_resume"
    assert result["resume"]["environment_reset"] is True
    assert result["resume"]["inherited_decisions"] == 6
    counts = result["training"]["counters"]["windows"]["whole_training"]["counts"]
    assert (counts["real_agent_decisions"], counts["optimizer_updates"], counts["sampled_transitions"]) == (2, 2, 4)
    assert result["training"]["decisions"] == 8
    assert result["training"]["optimizer_updates"] == 6
    assert result["training"]["replay_samples_drawn"] == 12
    restored = learner_checkpoint.load_learner_checkpoint(resumed, replay_mode="preserve", restore_rng=True)
    restored.model.get_env().close()
    assert restored.model._total_timesteps == 8
    failed = tmp_path / "exhausted"
    with pytest.raises(ValueError, match="unexhausted original horizon"):
        with Run(failed, initial(config, seeds) | {"resume": {}}) as run:
            training.train_reference(run, config, seeds, resume_source=(latest, "learner_resume", config["protocol"]))
    assert read(failed / "manifest.json")["training"]["status"] == "failed"


def test_cli_rejects_exact_simulator_resume(cpu, tmp_path, monkeypatch):
    config, seeds = cpu
    parent = tmp_path / "terminal"
    with Run(parent, initial(config, seeds)) as run:
        training.train_reference(run, config, seeds, save_learner_state=True)
        finish(run)
    output = tmp_path / "unsupported"
    monkeypatch.setattr(sys, "argv", [
        "atari_rl", "resume", "--from", str(parent), "--mode", "exact_simulator_resume", "--output", str(output),
    ])
    with pytest.raises(ValueError, match="simulator snapshots are unsupported"):
        main()
    doc = read(output / "manifest.json")
    assert doc["status"] == "failed" and doc["start_kind"] is None
    assert doc["resume"]["requested_mode"] == "exact_simulator_resume"
    assert doc["resume"]["achieved_mode"] is None and not doc["resume"]["environment_reset"]


@pytest.mark.parametrize("fault", ["write", "verify", "rename", "latest", "retention"])
def test_failed_publication_never_loses_previous_checkpoint(cpu, tmp_path, monkeypatch, fault):
    config, seeds = cpu
    env, protocol, _ = make_images(config["protocol"], training=True, env_seed=0, action_seed=1, observation_seed=2)
    model = training.build_model(env, config)
    model._total_timesteps = 8
    run_path = tmp_path / "publication"
    counts = dict(decisions=0, vector_steps=0, optimizer_updates=0, ale_frames=None, replay_samples_drawn=0)
    try:
        with Run(run_path, initial(config, seeds)) as run:
            store = CheckpointStore(run, CheckpointPolicy("decisions", 1, keep=1))
            store.save(counts, "periodic", 0, model, config, protocol, seeds)
            old, _, old_ref = checkpoint_source(store.root / "latest.json")
            model.num_timesteps = model._n_calls = 1
            model._update_current_progress_remaining(1, 8)
            model.exploration_rate = model.exploration_schedule(model._current_progress_remaining)
            counts.update(decisions=1, vector_steps=1)

            def fail(*args, **kwargs):
                raise OSError(f"injected {fault} failure")

            with monkeypatch.context() as patch:
                if fault == "write":
                    patch.setattr(checkpoint_store, "save_learner_checkpoint", fail)
                elif fault == "verify":
                    patch.setattr(checkpoint_store, "verify_learner_checkpoint", fail)
                elif fault == "rename":
                    patch.setattr(Path, "rename", fail)
                elif fault == "latest":
                    atomic_json = checkpoint_store.atomic_json

                    def fail_pointer(path, data, **kwargs):
                        if path.name == "latest.json":
                            fail()
                        return atomic_json(path, data, **kwargs)

                    patch.setattr(checkpoint_store, "atomic_json", fail_pointer)
                else:
                    patch.setattr(store, "_retain", fail)
                store.save(counts, "periodic", 1, model, config, protocol, seeds)

            assert store.stats["failures"] == 1
            assert "injected" in store.stats["last_failure"]["reason"]["message"]
            assert not list(store.root.glob(".staging-*"))
            latest, _, ref = checkpoint_source(store.root / "latest.json")
            if fault == "retention":
                assert latest != old and ref != old_ref
            else:
                assert latest == old and ref == old_ref
            for point in {old, latest}:
                learner_checkpoint.verify_learner_checkpoint(point, require_replay=True)
            run.phase("training", status="completed")
            finish(run)
    finally:
        model.get_env().close()


@pytest.mark.parametrize(("damage", "diagnostic"), [
    ("crc", "Bad CRC-32"),
    ("shape", "incompatible shape or dtype"),
    ("dtype", "incompatible shape or dtype"),
])
def test_corrupt_staged_replay_keeps_latest_and_previous_checkpoint(cpu, tmp_path, monkeypatch, damage, diagnostic):
    config, seeds = cpu
    env, protocol, _ = make_images(config["protocol"], training=True, env_seed=0, action_seed=1, observation_seed=2)
    model = training.build_model(env, config)
    model._total_timesteps = 8
    observations = np.zeros((1, *model.observation_space.shape), dtype=np.uint8)

    def add_row(step):
        model.replay_buffer.add(observations, observations, np.array([0]), np.array([0.0]), np.array([False]), [{}])
        model.num_timesteps = model._n_calls = step
        model._update_current_progress_remaining(step, model._total_timesteps)
        model.exploration_rate = model.exploration_schedule(model._current_progress_remaining)
        return dict(decisions=step, vector_steps=step, optimizer_updates=0, ale_frames=None, replay_samples_drawn=0)

    def damage_before_digest(path):
        # The manifest will contain a valid digest of the damaged archive.
        if damage == "crc":
            with ZipFile(path) as archive:
                member = archive.getinfo("observations.npy")
            with path.open("r+b") as stream:
                stream.seek(member.header_offset + 26)
                name_length, extra_length = struct.unpack("<HH", stream.read(4))
                offset = member.header_offset + 30 + name_length + extra_length + member.compress_size - 1
                stream.seek(offset)
                byte = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([byte[0] ^ 1]))
        else:
            with np.load(path, allow_pickle=False) as archive:
                contents = dict(archive)
            values = contents["observations"]
            contents["observations"] = values[..., :-1] if damage == "shape" else values.astype(np.int8)
            with path.open("wb") as stream:
                np.savez(stream, allow_pickle=False, **contents)
        return digest(path)

    try:
        with Run(tmp_path / "publication", initial(config, seeds)) as run:
            store = CheckpointStore(run, CheckpointPolicy("decisions", 1, keep=1))
            store.save(add_row(1), "periodic", 1, model, config, protocol, seeds)
            pointer = store.root / "latest.json"
            pointer_before = pointer.read_bytes()
            previous, _, _ = checkpoint_source(pointer)
            previous_files = {path.name: digest(path) for path in previous.iterdir()}

            monkeypatch.setattr(replay_checkpoint, "digest", damage_before_digest)
            store.save(add_row(2), "periodic", 2, model, config, protocol, seeds)

            assert pointer.read_bytes() == pointer_before
            assert {path.name for path in store.root.iterdir()} == {"latest.json", previous.name}
            assert {path.name: digest(path) for path in previous.iterdir()} == previous_files
            assert store.stats["published"] == store.stats["failures"] == 1
            assert diagnostic in store.stats["last_failure"]["reason"]["message"]

            restored = learner_checkpoint.load_learner_checkpoint(previous, replay_mode="preserve")
            try:
                assert restored.model.num_timesteps == restored.model.replay_buffer.size() == 1
                assert_exact(restored.model.replay_buffer.observations[:1], observations[None])
            finally:
                restored.model.get_env().close()
            run.phase("training", status="completed")
            finish(run)
    finally:
        model.get_env().close()


@pytest.mark.parametrize("safe", [True, False])
def test_controlled_sigint_and_mid_update_interruption(cpu, tmp_path, monkeypatch, safe):
    config, seeds = cpu
    train = DQN.train
    calls = 0

    def interrupt(model, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2 and not safe:
            raise KeyboardInterrupt("injected incomplete update")
        result = train(model, *args, **kwargs)
        if calls == 2:
            signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(DQN, "train", interrupt)
    path = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        with Run(path, initial(config, seeds)) as run:
            training.train_reference(run, config, seeds, checkpoint_policy=CheckpointPolicy(
                "decisions", 4, on_interrupt=True,
            ))
    manifest = read(path / "manifest.json")
    assert manifest["status"] == manifest["training"]["status"] == "interrupted"
    assert manifest["evaluation"]["status"] == "pending"
    assert not (path / "checkpoint.zip").exists()
    point, snapshot, _ = checkpoint_source(path / "checkpoints" / "latest.json")
    assert snapshot["training"]["decisions"] == (6 if safe else 4)
    assert snapshot["recovery"]["trigger"] == ("interrupt" if safe else "periodic")
    learner_checkpoint.verify_learner_checkpoint(point, require_replay=True)
    if not safe:
        assert manifest["training"]["interruption_checkpoint"] == "skipped_no_completed_boundary"


def test_missing_or_truncated_replay_rejects_resume_but_allows_weights_restart(cpu, tmp_path):
    config, seeds = cpu
    parent = tmp_path / "short"
    with Run(parent, initial(config, seeds)) as run:
        training.train_reference(run, config, seeds, checkpoint_policy=CheckpointPolicy("optimizer_updates", 2))
        finish(run)
    source = parent / "checkpoints" / "checkpoint-000001"
    copy = tmp_path / "broken"
    shutil.copytree(source, copy)
    companion = copy / "replay-state.npz"
    for damage in (b"truncated", None):
        if damage is None:
            companion.unlink()
        else:
            companion.write_bytes(damage)
        with pytest.raises(ValueError, match="replay checkpoint"):
            learner_checkpoint.load_learner_checkpoint(copy, replay_mode="preserve", restore_rng=True)
    warm = learner_checkpoint.load_learner_checkpoint(copy, weights_restart=True)
    try:
        assert warm.model.num_timesteps == warm.model._n_updates == warm.model.replay_buffer.size() == 0
        assert warm.model.policy.optimizer.state_dict()["state"] == {}
        assert_exact(warm.model.q_net.state_dict(), warm.model.q_net_target.state_dict())
    finally:
        warm.model.get_env().close()
