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
