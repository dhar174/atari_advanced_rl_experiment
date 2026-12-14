import hashlib
import json

import pytest

from atari_rl.artifacts import Run, checkpoint_for


def test_run_lifecycle_and_existing_output(tmp_path):
    path = tmp_path / "run"
    with Run(path, {"config": {}}) as run:
        assert json.loads((path / "manifest.json").read_text())["status"] == "running"
        run.phase("training", status="completed", decisions=64)
        run.phase("evaluation", status="completed")
        run.complete()
    result = json.loads((path / "manifest.json").read_text())
    assert result["status"] == "completed"
    assert result["start_kind"] == "fresh"
    assert result["training"]["decisions"] == 64
    assert result["ended_at"]
    with pytest.raises(FileExistsError):
        with Run(path, {}):
            pass


@pytest.mark.parametrize("error,status", [(KeyboardInterrupt(), "interrupted"), (FloatingPointError("nonfinite"), "failed")])
def test_failure_receipts(tmp_path, error, status):
    path = tmp_path / "run"
    with pytest.raises(type(error)):
        with Run(path, {}) as run:
            run.phase("training", status="completed", decisions=64)
            run.phase("evaluation", status="running")
            raise error
    result = json.loads((path / "manifest.json").read_text())
    assert result["status"] == status
    assert result["training"]["status"] == "completed"
    assert result["evaluation"]["status"] == status
    assert result["reason"]["type"] == type(error).__name__


def test_setup_failure(tmp_path):
    path = tmp_path / "run"
    with pytest.raises(RuntimeError, match="setup"):
        with Run(path, {}):
            raise RuntimeError("setup")
    assert json.loads((path / "manifest.json").read_text())["status"] == "failed"


def test_changed_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "checkpoint.zip"
    checkpoint.write_bytes(b"saved")
    info = dict(path="checkpoint.zip", sha256=hashlib.sha256(b"saved").hexdigest())
    assert checkpoint_for(tmp_path, info) == checkpoint
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        checkpoint_for(tmp_path, info)


@pytest.mark.parametrize(
    "returncode,status,child_receipt,save_learner_state,save_replay_state,save_continuation_state",
    [
        (0, "completed", True, False, False, False), (0, "completed", True, True, False, False),
        (0, "completed", True, True, True, False), (0, "completed", True, True, True, True),
        (130, "interrupted", True, False, False, False), (130, "interrupted", False, False, False, False),
        (1, "failed", True, False, False, False),
    ],
)
def test_cli_records_evaluator_process_outcome(tmp_path, monkeypatch, returncode, status, child_receipt,
                                               save_learner_state, save_replay_state, save_continuation_state):
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from atari_rl import __main__ as cli
    from atari_rl.artifacts import digest

    run_path = tmp_path / "run"
    checkpoint = {"path": "checkpoint.zip", "sha256": hashlib.sha256(b"trained").hexdigest()}

    def train(run, *_args, **kwargs):
        assert kwargs["save_learner_state"] is save_learner_state
        assert kwargs["save_replay_state"] is save_replay_state
        assert kwargs["save_continuation_state"] is save_continuation_state
        (run.path / checkpoint["path"]).write_bytes(b"trained")
        run.phase("training", status="completed", decisions=64, checkpoint=checkpoint)

    def launch(command, *, check):
        assert command[1:4] == ["-m", "atari_rl", "evaluate"]
        output = command[command.index("--output") + 1]
        script = (
            "import sys; from pathlib import Path; "
            "Path(sys.argv[1]).write_text(sys.argv[2]) if sys.argv[2] else None; "
            "sys.exit(int(sys.argv[3]))"
        )
        receipt = json.dumps({"status": status, "checkpoint": checkpoint}) if child_receipt else ""
        return subprocess.run([sys.executable, "-c", script, output, receipt, str(returncode)], check=check)

    monkeypatch.setattr(cli, "train_reference", train)
    monkeypatch.setattr(cli, "subprocess", SimpleNamespace(run=launch, CalledProcessError=subprocess.CalledProcessError))
    config = Path(__file__).resolve().parents[1] / "configs" / "assault.toml"
    monkeypatch.setattr(sys, "argv", [
        "atari_rl", "run", "--config", str(config), "--protocol", "legacy",
        "--budget", "smoke", "--output", str(run_path),
        *(["--save-learner-state"] if save_learner_state else []),
        *(["--save-replay-state"] if save_replay_state else []),
        *(["--save-continuation-state"] if save_continuation_state else []),
    ])
    if returncode == 1:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            cli.main()
        assert caught.value.returncode == 1
    else:
        assert cli.main() == returncode

    manifest = json.loads((run_path / "manifest.json").read_text())
    assert manifest["status"] == manifest["evaluation"]["status"] == status
    assert manifest["training"]["status"] == "completed"
    assert manifest["training"]["checkpoint"] == checkpoint
    assert digest(run_path / checkpoint["path"]) == checkpoint["sha256"]
    output = run_path / manifest["evaluation"]["path"]
    assert output.exists() == child_receipt
    if returncode == 0:
        assert manifest["evaluation"]["sha256"] == digest(output)
    if returncode == 130:
        assert "130" in manifest["reason"]["message"]


@pytest.mark.parametrize("flag", ["--save-replay-state", "--save-continuation-state"])
def test_cli_requires_learner_state_for_optional_checkpoint_sections(tmp_path, monkeypatch, capsys, flag):
    import sys

    from atari_rl import __main__ as cli

    output = tmp_path / "unused"
    monkeypatch.setattr(sys, "argv", [
        "atari_rl", "run", "--config", "unused.toml", "--protocol", "legacy",
        "--budget", "smoke", "--output", str(output), flag,
    ])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert f"{flag} requires --save-learner-state" in capsys.readouterr().err
    assert not output.exists()


def test_run_exit_keeps_primary_error_if_manifest_write_fails(tmp_path, monkeypatch):
    original = FloatingPointError("nonfinite loss")

    def fail_flush():
        raise PermissionError("manifest write denied")

    with pytest.raises(FloatingPointError) as caught:
        with Run(tmp_path / "run", {}) as run:
            run.phase("training", status="running")
            monkeypatch.setattr(run, "flush", fail_flush)
            raise original
    assert caught.value is original
    assert any("manifest write denied" in note for note in original.__notes__)
