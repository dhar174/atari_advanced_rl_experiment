"""Versioned run receipts and checkpoint integrity."""
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def preserve_primary_error(action: str, primary: BaseException | None):
    """Attach a cleanup failure to the active error, or raise it on its own."""
    try:
        yield
    except BaseException as error:
        if primary is None:
            raise
        primary.add_note(f"could not {action}: {type(error).__name__}: {error}")


@contextmanager
def cleanup_on_exit(action: str, cleanup: Callable[[], None]):
    """Run cleanup on every exit while preserving an error from the body."""
    try:
        yield
    except BaseException as error:
        with preserve_primary_error(action, error):
            cleanup()
        raise
    else:
        cleanup()


def error_reason(error: BaseException) -> dict:
    reason = {"type": type(error).__name__, "message": str(error)}
    if notes := getattr(error, "__notes__", ()):
        reason["notes"] = list(notes)
    return reason


def atomic_json(path: Path, value: dict, *, replace: bool = True) -> None:
    contents = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with cleanup_on_exit("remove temporary receipt", lambda: Path(name).unlink(missing_ok=True)):
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(contents)
            out.flush()
            os.fsync(out.fileno())
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)


class StartKind(StrEnum):
    FRESH = "fresh"
    WARM_RESTART = "warm_restart"
    EXACT_RESUME = "exact_resume"
    LEARNER_RESUME = "learner_resume"


class Run:
    """Own the run's status, without confusing evaluation failure with training failure."""

    def __init__(self, path: Path, initial: dict, *, start_kind=StartKind.FRESH):
        self.path = path
        self.data = {
            **initial, "schema_version": 1, "run_id": path.name, "status": "running",
            "start_kind": start_kind, "started_at": now(), "ended_at": None, "reason": None,
            "training": {"status": "pending"}, "evaluation": {"status": "pending"},
        }

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        self.flush()
        return self

    def flush(self):
        atomic_json(self.path / "manifest.json", self.data)

    def phase(self, name: str, **values):
        self.data[name].update(values)
        self.flush()

    def complete(self):
        if any(self.data[name]["status"] != "completed" for name in ("training", "evaluation")):
            raise RuntimeError("cannot finish without both completed phases")
        self.data["status"] = "completed"

    def __exit__(self, _kind, error, _traceback):
        if error is None and self.data["status"] != "completed":
            missing = RuntimeError("run exited without both completed phases")
            self.__exit__(type(missing), missing, None)
            raise missing
        if error is not None:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            self.data["status"] = status
            self.data["reason"] = error_reason(error)
            for name in ("training", "evaluation"):
                if self.data[name]["status"] == "running":
                    self.data[name]["status"] = status
        self.data["ended_at"] = now()
        with preserve_primary_error("write final run manifest", error):
            self.flush()


def checkpoint_for(run_dir: Path, checkpoint: dict) -> Path:
    ref = Path(checkpoint["path"])
    if ref.is_absolute() or len(ref.parts) != 1 or ref.suffix != ".zip":
        raise ValueError("checkpoint path must be a zip file inside the run directory")
    path = run_dir / ref
    if path.resolve().parent != run_dir.resolve() or digest(path) != checkpoint["sha256"]:
        raise ValueError("checkpoint digest mismatch or path outside the run")
    return path


def module_identity() -> dict:
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def source_identity(config_path: Path | None) -> dict:
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
        "notebook_sha256": digest(root / "AtariCNN_EX.ipynb"),
        "config_path": str(config_path) if config_path is not None else None,
        "config_sha256": digest(config_path) if config_path is not None else None,
        "lock_sha256": digest(root / "uv.lock"),
        "modules": module_identity(),
    }


def runtime_identity() -> dict:
    import torch

    model_name = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), None
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": model_name or platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "precision": "float32", "compile": False,
        "packages": {d.metadata["Name"]: d.version for d in
                     sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower())
                     if d.metadata["Name"] is not None},
    }
