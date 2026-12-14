
"""Publish and select immutable recovery checkpoints on a local filesystem."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from time import perf_counter_ns

from .artifacts import atomic_json, cleanup_on_exit, digest, error_reason, preserve_primary_error
from .learner_checkpoint import (
    LEARNER_CHECKPOINT_NAME, save_learner_checkpoint, verify_learner_checkpoint,
)


_NAME = re.compile(r"checkpoint-[0-9]{6,}")
_EVENTS_NAME = "checkpoint-events.jsonl"


@dataclass(frozen=True)
class CheckpointPolicy:
    unit: str | None = None
    every: int | None = None
    keep: int = 3
    on_interrupt: bool = False
    failure: str = "continue"

    def __post_init__(self):
        if self.unit not in (None, "decisions", "optimizer_updates"):
            raise ValueError("checkpoint cadence must use decisions or optimizer_updates")
        if (self.unit is None) != (self.every is None) or (
            self.every is not None and (type(self.every) is not int or self.every < 1)
        ):
            raise ValueError("checkpoint interval must be a positive integer")
        if type(self.keep) is not int or self.keep < 1:
            raise ValueError("checkpoint retention must be at least one")
        if self.failure not in ("continue", "abort"):
            raise ValueError("checkpoint failure policy must be continue or abort")
        if self.unit is None and not self.on_interrupt:
            raise ValueError("checkpointing requires a cadence or interruption saving")


def sync_directory(path):
    """Durability barrier for the supported POSIX filesystem."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_object(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read checkpoint receipt {path}: {error}") from error
    if not isinstance(result, dict):
        raise ValueError(f"checkpoint receipt must be a JSON object: {path}")
    return result


def checkpoint_source(path):
    """Resolve a pointer without a silent fallback, or accept an explicit directory."""
    path = Path(path).absolute()
    pointer = None
    if path.name == "latest.json":
        pointer = _read_object(path)
        name = pointer.get("directory")
        if type(name) is not str or not _NAME.fullmatch(name):
            raise ValueError("invalid latest checkpoint directory")
        path = path.parent / name
        if path.is_symlink():
            raise ValueError("latest checkpoint directory cannot be a symlink")
        try:
            manifest_digest = digest(path / "manifest.json")
        except OSError as error:
            raise ValueError(f"latest checkpoint is unavailable at {path}; select an older checkpoint directory explicitly") from error
        if manifest_digest != pointer.get("manifest_sha256"):
            raise ValueError("latest checkpoint manifest digest mismatch; select an older checkpoint directory explicitly")
    manifest = _read_object(path / "manifest.json")
    training = manifest.get("training")
    ref = training.get("learner_checkpoint") if isinstance(training, dict) else None
    if not isinstance(ref, dict):
        raise ValueError("source has no learner checkpoint reference")
    if pointer is not None and (
        pointer.get("schema_version") != 1
        or pointer.get("checkpoint_id") != ref.get("checkpoint_id")
        or pointer.get("run_id") != manifest.get("run_id")
    ):
        raise ValueError("latest checkpoint pointer identity mismatch")
    return path.resolve(), manifest, ref


class CheckpointStore:
    """Write one coherent boundary at a time and retain a verified recovery point."""

    def __init__(self, run, policy):
        self.run = run
        self.policy = policy
        self.root = run.path / "checkpoints"
        self.next_threshold = policy.every
        self.sequence = 0
        self.last_decisions = None
        self.stats = dict(policy=asdict(policy), attempts=0, published=0, failures=0, io_ns=0, events=_EVENTS_NAME)
        run.phase("training", recovery_checkpoints=self.stats)

    def due(self, counts):
        threshold = self.next_threshold
        if threshold is None or counts[self.policy.unit] < threshold:
            return None
        value = counts[self.policy.unit]
        self.next_threshold = (value // self.policy.every + 1) * self.policy.every
        return threshold

    def _publish(self, directory, counts, trigger, threshold, model, config, protocol, seeds):
        self.root.mkdir(exist_ok=True)
        sync_directory(self.root.parent)
        stage = Path(tempfile.mkdtemp(dir=self.root, prefix=".staging-"))
        with cleanup_on_exit("remove checkpoint staging directory",
                             lambda: shutil.rmtree(stage) if stage.exists() else None):
            reference = save_learner_checkpoint(
                model, stage / LEARNER_CHECKPOINT_NAME,
                run_id=self.run.data["run_id"], config=config, protocol=protocol, seeds=seeds,
                save_replay_state=True, save_continuation_state=True,
                training_counts=dict(emulator_frames=counts["ale_frames"],
                                     sampled_transitions=counts["replay_samples_drawn"]),
            )
            snapshot = {key: self.run.data[key] for key in (
                "schema_version", "run_id", "source", "runtime", "root_seed", "seeds", "config",
            ) if key in self.run.data}
            snapshot["training"] = dict(counts, protocol=protocol, learner_checkpoint=reference)
            snapshot["recovery"] = dict(sequence=self.sequence, trigger=trigger, threshold=threshold,
                                        unit=self.policy.unit)
            atomic_json(stage / "manifest.json", snapshot, replace=False)
            verify_learner_checkpoint(stage, require_replay=True)
            pointer = {
                "schema_version": 1, "directory": directory.name, "run_id": snapshot["run_id"],
                "checkpoint_id": reference["checkpoint_id"],
                "manifest_sha256": digest(stage / "manifest.json"),
            }
            sync_directory(stage)
            stage.rename(directory)
            sync_directory(self.root)
            atomic_json(self.root / "latest.json", pointer)
            self.last_decisions = counts["decisions"]
            self.stats["latest"] = pointer
            self.stats["published"] += 1
            sync_directory(self.root)

    def _retain(self, latest):
        # The newly published point is already verified. Check other candidates
        # before counting them toward retention, and never remove the latest.
        kept = 1
        directories = sorted(
            (p for p in self.root.iterdir() if _NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink()),
            key=lambda p: int(p.name.removeprefix("checkpoint-")), reverse=True,
        )
        removed = invalid = 0
        for path in directories:
            if path == latest:
                continue
            if kept < self.policy.keep:
                try:
                    verify_learner_checkpoint(path, require_replay=True)
                except (OSError, ValueError):
                    # Preserve corrupt candidates for diagnosis. They occupy no retention slot.
                    invalid += 1
                else:
                    kept += 1
                continue
            shutil.rmtree(path)
            removed += 1
        sync_directory(self.root)
        return dict(kept_valid=kept, removed=removed, invalid_encountered=invalid)

    def save(self, counts, trigger, threshold, model, config, protocol, seeds):
        if self.last_decisions == counts["decisions"]:
            return
        self.sequence += 1
        directory = self.root / f"checkpoint-{self.sequence:06}"
        self.stats["attempts"] += 1
        event = dict(sequence=self.sequence, trigger=trigger, threshold=threshold, counters=counts)
        start = perf_counter_ns()
        stage = "publication"
        try:
            self._publish(directory, counts, trigger, threshold, model, config, protocol, seeds)
            stage = "retention"
            event["retention"] = self._retain(directory)
            event["status"] = "completed"
        except BaseException as error:
            self.stats["failures"] += 1
            self.stats["last_failure"] = dict(event, stage=stage, reason=error_reason(error))
            event.update(status="failed", stage=stage, reason=error_reason(error))
            if not isinstance(error, Exception) or self.policy.failure == "abort":
                self._record(event, start, primary=error)
                raise
        self._record(event, start)

    def _record(self, event, start, primary=None):
        event["io_ns"] = perf_counter_ns() - start
        self.stats["io_ns"] += event["io_ns"]
        self.stats["last_event"] = event
        with preserve_primary_error("record recovery checkpoint event", primary):
            try:
                with (self.run.path / _EVENTS_NAME).open("a", encoding="utf-8") as journal:
                    journal.write(json.dumps(event, allow_nan=False) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
            except OSError as error:
                self.stats["journal_error"] = error_reason(error)
            self.run.phase("training", recovery_checkpoints=self.stats.copy())
