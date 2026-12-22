#!/usr/bin/env python3
"""Verify atari_rl Gate 0 run receipts, learner/replay checkpoints, recovery store, and resume lineage."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from math import prod
from pathlib import Path
from zipfile import BadZipFile, ZipFile

CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-[0-9]{6,}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COUNTER_NAMES = (
    "real_agent_decisions",
    "vector_steps",
    "emulator_frames",
    "optimizer_updates",
    "sampled_transitions",
    "sampled_valid_learning_positions",
    "burn_in_positions",
    "evaluation_decisions",
)
REPLAY_ARRAYS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
REPLAY_LAYOUT = "sb3_uniform_one_step"
REPLAY_SAMPLER_SPEC = {
    "status": "present",
    "algorithm": "uniform_with_replacement",
    "rng": "numpy_global",
}
ATARI_CHW = (4, 84, 84)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def check_local_artifact(run_dir: Path, ref: dict, *, suffix: str, label: str) -> Path:
    if not isinstance(ref, dict):
        raise ValueError(f"{label}: reference must be a JSON object")
    name = ref.get("path")
    expected = ref.get("sha256")
    if not isinstance(name, str) or not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        raise ValueError(f"{label}: invalid path or sha256 digest")
    rel = Path(name)
    if rel.is_absolute() or len(rel.parts) != 1 or rel.suffix != suffix:
        raise ValueError(f"{label}: path {name!r} must be a single {suffix} filename inside {run_dir}")
    target = run_dir / rel
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"{label}: missing or symlinked file {target}")
    if target.resolve().parent != run_dir.resolve():
        raise ValueError(f"{label}: path escapes run directory")
    actual = sha256_file(target)
    if actual != expected:
        raise ValueError(f"{label}: sha256 mismatch ({actual} != {expected})")
    return target


def verify_counter_contract(counters: dict, label: str, *, allow_partial: bool = False) -> None:
    if not isinstance(counters, dict):
        raise ValueError(f"{label}: counters must be an object")
    if counters.get("counter_schema_version") != 1:
        raise ValueError(f"{label}: expected counter_schema_version == 1")
    windows = counters.get("windows")
    if not isinstance(windows, dict) or not windows:
        raise ValueError(f"{label}: counters.windows must be a non-empty object")
    for name, win in windows.items():
        if not isinstance(win, dict):
            raise ValueError(f"{label}: window {name!r} must be an object")
        status = win.get("status")
        if status not in ({"completed", "partial"} if allow_partial else {"completed"}):
            raise ValueError(f"{label}: window {name!r} has unexpected status {status!r}")
        for section in ("start_counts", "end_counts", "counts"):
            mapping = win.get(section)
            if not isinstance(mapping, dict) or set(mapping.keys()) != set(COUNTER_NAMES):
                raise ValueError(f"{label}: window {name!r}.{section} missing canonical counter names")
        rates = win.get("rates")
        reasons = win.get("rate_unavailability")
        if not isinstance(rates, dict) or not isinstance(reasons, dict):
            raise ValueError(f"{label}: window {name!r} missing rates or rate_unavailability")
        for key, value in rates.items():
            if value is None:
                if key not in reasons:
                    raise ValueError(f"{label}: window {name!r} null rate {key!r} lacks unavailability reason")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{label}: window {name!r} non-finite rate {key!r}={value!r}")


def verify_replay_npz(path: Path, ref: dict, *, checkpoint_id: str, run_id: str) -> dict:
    import numpy as np

    if ref.get("replay_version") != 1 or type(ref.get("replay_version")) is not int:
        raise ValueError(f"replay: unsupported replay_version {ref.get('replay_version')!r}")
    with path.open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError("replay-state.npz must begin with ZIP magic PK\\x03\\x04")
        stream.seek(0)
        try:
            with np.load(stream, allow_pickle=False) as archive:
                if sorted(archive.files) != sorted(("metadata", *REPLAY_ARRAYS)):
                    raise ValueError(f"replay-state.npz unexpected members: {sorted(archive.files)}")
                encoded = archive["metadata"]
                if encoded.dtype != np.uint8 or encoded.ndim != 1 or encoded.size > 4096:
                    raise ValueError("replay-state.npz invalid metadata encoding")
                meta = json.loads(encoded.tobytes())
                if not isinstance(meta, dict):
                    raise ValueError("replay-state.npz metadata must decode to JSON object")
                expected = {
                    "replay_version": 1,
                    "layout": REPLAY_LAYOUT,
                    "checkpoint_id": checkpoint_id,
                    "run_id": run_id,
                }
                for key, val in expected.items():
                    actual = meta.get(key)
                    if type(actual) is not type(val) or actual != val:
                        raise ValueError(f"replay metadata mismatch for {key}: {actual!r} != {val!r}")
                cap = meta.get("capacity_transitions")
                pos = meta.get("pos")
                full = meta.get("full")
                if type(cap) is not int or cap < 1 or type(pos) is not int or not 0 <= pos < cap or type(full) is not bool:
                    raise ValueError("replay metadata has invalid capacity/pos/full")
                rows = cap if full else pos
                if type(meta.get("occupied_slots")) is not int or meta["occupied_slots"] != rows:
                    raise ValueError("replay metadata occupied_slots disagrees with ring state")
                # Stream-check member headers and CRC without materializing full arrays.
                for name in REPLAY_ARRAYS:
                    if name in ("observations", "next_observations"):
                        exp_shape, exp_dtype = (rows, 1, *ATARI_CHW), np.dtype(np.uint8)
                    elif name == "actions":
                        exp_shape, exp_dtype = (rows, 1, 1), np.dtype(np.int64)
                    else:
                        exp_shape, exp_dtype = (rows, 1), np.dtype(np.float32)
                    with archive.zip.open(f"{name}.npy") as member:
                        magic = np.lib.format.read_magic(member)
                        if magic == (1, 0):
                            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                        elif magic == (2, 0):
                            shape, _, dtype = np.lib.format.read_array_header_2_0(member)
                        else:
                            raise ValueError(f"replay member {name} unsupported NumPy format {magic}")
                        if shape != exp_shape or dtype != exp_dtype:
                            raise ValueError(f"replay member {name} shape/dtype {shape}/{dtype} != {exp_shape}/{exp_dtype}")
                        remaining = prod(shape) * dtype.itemsize
                        while chunk := member.read(1024 * 1024):
                            remaining -= len(chunk)
                            if remaining < 0:
                                break
                        if remaining != 0:
                            raise ValueError(f"replay member {name} payload length mismatch")
                return {
                    "capacity_transitions": cap,
                    "occupied_slots": rows,
                    "pos": pos,
                    "full": full,
                }
        except (BadZipFile, EOFError, KeyError, ValueError) as exc:
            raise ValueError(f"invalid replay-state.npz: {exc}") from exc


def verify_learner_pt(run_dir: Path, ref: dict, *, run_id: str, require_replay: bool = False) -> dict:
    import torch

    version = ref.get("checkpoint_version")
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError(f"learner_checkpoint: unsupported checkpoint_version {version!r}")
    checkpoint_id = ref.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("learner_checkpoint: missing checkpoint_id")
    if ref.get("run_id") != run_id:
        raise ValueError(f"learner_checkpoint: run_id {ref.get('run_id')!r} != manifest {run_id!r}")
    pt_path = check_local_artifact(run_dir, ref, suffix=".pt", label="learner_checkpoint")
    with pt_path.open("rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError("learner-state.pt must be a Torch state-dict ZIP archive")
        with ZipFile(stream) as zf:
            names = zf.namelist()
            if not any(n.endswith("/data.pkl") for n in names) or any(n.endswith("/constants.pkl") for n in names):
                raise ValueError("learner-state.pt must contain */data.pkl and no */constants.pkl")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("learner-state.pt payload must be a dict")
    for key, val in (("checkpoint_version", version), ("checkpoint_id", checkpoint_id), ("run_id", run_id)):
        if payload.get(key) != val:
            raise ValueError(f"learner-state.pt {key} mismatch ({payload.get(key)!r} != {val!r})")
    for key in ("model_spec", "config", "protocol", "environment_seeds", "online_network_state",
                "target_network_state", "optimizer_state", "learner_counters", "sections"):
        if key not in payload:
            raise ValueError(f"learner-state.pt missing required key {key!r}")
    sections = payload["sections"]
    if not isinstance(sections, dict):
        raise ValueError("learner-state.pt sections must be a dict")
    has_continuation = version == 3
    has_replay = version == 2 or (has_continuation and "replay" in ref)
    if require_replay and not has_replay:
        raise ValueError("replay artifact required but absent in learner checkpoint reference")
    expected_caps = {
        "weights_restart": True,
        "learner_resume": version == 3 and has_replay,
        "exact_simulator_resume": False,
    }
    if "resume_capabilities" in ref and ref["resume_capabilities"] != expected_caps:
        raise ValueError(f"resume_capabilities mismatch: {ref['resume_capabilities']!r} != {expected_caps!r}")
    for opt in ("scaler", "fixed_prior"):
        status = sections.get(opt, {}).get("status")
        if status not in ("present", "not_applicable"):
            raise ValueError(f"learner-state.pt invalid optional section {opt}: {status!r}")
    for deferred in ("replay", "sampler", "rng", "schedules"):
        if (has_replay and deferred in ("replay", "sampler")) or (has_continuation and deferred in ("rng", "schedules")):
            continue
        if sections.get(deferred) != {"status": "not_captured"}:
            raise ValueError(f"version {version} requires sections.{deferred} == {{'status': 'not_captured'}}")
    if has_continuation:
        rng = sections.get("rng", {})
        sched = sections.get("schedules", {})
        if rng.get("status") != "present" or set(rng.get("state", {}).keys()) != {
            "python", "numpy_global", "torch_cpu", "action_space"
        }:
            raise ValueError("version 3 learner-state.pt missing expected RNG streams")
        if sched.get("status") != "present" or not {
            "total_timesteps", "progress_remaining", "exploration_rate", "target_updates",
            "emulator_frames", "sampled_transitions",
        }.issubset(sched.get("state", {}).keys()):
            raise ValueError("version 3 learner-state.pt missing expected schedule state")
    result = {"checkpoint_version": version, "checkpoint_id": checkpoint_id, "resume_capabilities": expected_caps}
    if has_replay:
        if sections.get("sampler") != REPLAY_SAMPLER_SPEC:
            raise ValueError("saved replay requires pinned uniform sampler contract")
        replay_ref = ref.get("replay")
        if not isinstance(replay_ref, dict) or replay_ref != sections.get("replay", {}).get("artifact"):
            raise ValueError("manifest replay reference disagrees with learner-state.pt")
        replay_path = check_local_artifact(run_dir, replay_ref, suffix=".npz", label="replay_checkpoint")
        result["replay"] = verify_replay_npz(replay_path, replay_ref, checkpoint_id=checkpoint_id, run_id=run_id)
    elif "replay" in ref:
        raise ValueError("version 1 learner checkpoint must not declare replay")
    return result


def verify_recovery_store(run_dir: Path, manifest: dict) -> dict:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        raise ValueError(f"recovery store missing: {ckpt_root}")
    latest_path = ckpt_root / "latest.json"
    pointer = read_json(latest_path)
    if pointer.get("schema_version") != 1:
        raise ValueError("checkpoints/latest.json expected schema_version == 1")
    dirname = pointer.get("directory")
    if type(dirname) is not str or not CHECKPOINT_DIR_RE.fullmatch(dirname):
        raise ValueError(f"checkpoints/latest.json invalid directory {dirname!r}")
    bundle_dir = ckpt_root / dirname
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        raise ValueError(f"latest recovery directory missing or symlink: {bundle_dir}")
    bundle_manifest_path = bundle_dir / "manifest.json"
    if sha256_file(bundle_manifest_path) != pointer.get("manifest_sha256"):
        raise ValueError("checkpoints/latest.json manifest_sha256 mismatch")
    bman = read_json(bundle_manifest_path)
    bref = bman.get("training", {}).get("learner_checkpoint")
    if not isinstance(bref, dict):
        raise ValueError("latest recovery bundle missing training.learner_checkpoint")
    if pointer.get("run_id") != bman.get("run_id") or pointer.get("checkpoint_id") != bref.get("checkpoint_id"):
        raise ValueError("checkpoints/latest.json identity mismatch with bundle manifest")
    if bman.get("run_id") != manifest.get("run_id"):
        raise ValueError("latest recovery bundle run_id disagrees with parent run manifest")
    bundle_info = verify_learner_pt(bundle_dir, bref, run_id=bman["run_id"], require_replay=True)

    events_path = run_dir / "checkpoint-events.jsonl"
    events = []
    if events_path.is_file():
        for idx, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or obj.get("status") not in ("completed", "failed"):
                raise ValueError(f"checkpoint-events.jsonl line {idx} invalid event object")
            events.append(obj)
    return {
        "latest_directory": dirname,
        "checkpoint_id": bref["checkpoint_id"],
        "checkpoint_version": bundle_info["checkpoint_version"],
        "events_count": len(events),
        "completed_events": sum(1 for e in events if e["status"] == "completed"),
        "failed_events": sum(1 for e in events if e["status"] == "failed"),
    }


def verify_run(run_dir: Path, *, allow_incomplete: bool = False, check_recovery: bool = False,
               check_learner: bool = True, resume_parent: Path | None = None) -> dict:
    run_dir = run_dir.resolve()
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"manifest schema_version {manifest.get('schema_version')!r} != 1")
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("manifest missing run_id")
    status = manifest.get("status")
    if not allow_incomplete and status != "completed":
        raise ValueError(f"run status is {status!r}; expected 'completed'")
    training = manifest.get("training", {})
    evaluation = manifest.get("evaluation", {})
    summary: dict = {
        "run_dir": str(run_dir),
        "run_id": run_id,
        "status": status,
        "start_kind": manifest.get("start_kind"),
        "protocol": manifest.get("config", {}).get("protocol_name"),
        "root_seed": manifest.get("root_seed"),
    }
    if not allow_incomplete:
        if training.get("status") != "completed":
            raise ValueError(f"training.status is {training.get('status')!r}; expected 'completed'")
        if evaluation.get("status") != "completed":
            raise ValueError(f"evaluation.status is {evaluation.get('status')!r}; expected 'completed'")
        check_local_artifact(run_dir, training.get("checkpoint", {}), suffix=".zip", label="training.checkpoint")
        if "counters" in training:
            verify_counter_contract(training["counters"], "training.counters")
        eval_ref = {"path": evaluation.get("path"), "sha256": evaluation.get("sha256")}
        eval_path = check_local_artifact(run_dir, eval_ref, suffix=".json", label="evaluation receipt")
        ev = read_json(eval_path)
        if ev.get("schema_version") != 1 or ev.get("status") != "completed":
            raise ValueError("evaluation receipt must have schema_version == 1 and status == 'completed'")
        if ev.get("checkpoint") != training.get("checkpoint"):
            raise ValueError("evaluation.json checkpoint differs from manifest training.checkpoint")
        if ev.get("reward") != "unclipped_extrinsic" or ev.get("recurrent") is not False:
            raise ValueError("unexpected evaluation reward or recurrence flags")
        episodes = ev.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("evaluation receipt has no completed episodes")
        for ep in episodes:
            if ep.get("end_reason") not in ("game_over", "time_limit"):
                raise ValueError(f"unexpected episode end_reason {ep.get('end_reason')!r}")
        if "counters" in ev:
            verify_counter_contract(ev["counters"], "evaluation.counters")
        summary["episodes"] = episodes
        summary["training_decisions"] = training.get("decisions")
        summary["training_updates"] = training.get("optimizer_updates")
        summary["training_ale_frames"] = training.get("ale_frames")

    if check_learner and "learner_checkpoint" in training:
        summary["learner_checkpoint"] = verify_learner_pt(run_dir, training["learner_checkpoint"], run_id=run_id)
    if check_recovery or (run_dir / "checkpoints" / "latest.json").exists():
        if check_recovery or (run_dir / "checkpoints").is_dir():
            summary["recovery"] = verify_recovery_store(run_dir, manifest)

    if resume_parent is not None:
        resume = manifest.get("resume")
        if not isinstance(resume, dict):
            raise ValueError("manifest missing resume metadata")
        pman = read_json(resume_parent.resolve() / "manifest.json")
        if resume.get("parent_run_id") != pman.get("run_id"):
            raise ValueError(f"resume.parent_run_id {resume.get('parent_run_id')!r} != {pman.get('run_id')!r}")
        if resume.get("requested_mode") != resume.get("achieved_mode"):
            raise ValueError("resume requested_mode != achieved_mode")
        if resume.get("environment_reset") is not True:
            raise ValueError("resume environment_reset must be True for Assault protocols")
        expected_kind = {"learner_resume": "learner_resume", "weights_restart": "warm_restart"}.get(resume["achieved_mode"])
        if manifest.get("start_kind") != expected_kind:
            raise ValueError(f"start_kind {manifest.get('start_kind')!r} != expected {expected_kind!r}")
        summary["resume"] = {
            "parent_run_id": resume["parent_run_id"],
            "mode": resume["achieved_mode"],
            "checkpoint_version": resume.get("checkpoint_version"),
            "inherited_decisions": resume.get("inherited_decisions"),
            "inherited_updates": resume.get("inherited_updates"),
        }
    return summary


def compare_determinism(run_a: dict, run_b: dict) -> None:
    for field in ("protocol", "root_seed", "training_decisions", "training_updates", "training_ale_frames"):
        if run_a.get(field) != run_b.get(field):
            raise ValueError(f"determinism mismatch on {field}: {run_a.get(field)!r} != {run_b.get(field)!r}")
    if run_a.get("episodes") != run_b.get("episodes"):
        raise ValueError("determinism mismatch on evaluation episodes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True, help="Run directory to verify (repeatable)")
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow interrupted/incomplete runs (e.g. SIGINT recovery)")
    parser.add_argument("--check-recovery", action="store_true", help="Require and verify checkpoints/latest.json and recovery bundle")
    parser.add_argument("--no-learner-load", action="store_true", help="Skip torch/numpy inspection of learner-state.pt and replay-state.npz")
    parser.add_argument("--compare-determinism", action="store_true", help="Require two --run-dir entries to match exactly")
    parser.add_argument("--resume-parent", type=Path, help="Verify resume lineage against this parent run directory")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = parser.parse_args(argv)

    try:
        results = [
            verify_run(
                path,
                allow_incomplete=args.allow_incomplete,
                check_recovery=args.check_recovery,
                check_learner=not args.no_learner_load,
                resume_parent=args.resume_parent,
            )
            for path in args.run_dir
        ]
        if args.compare_determinism:
            if len(results) != 2:
                raise ValueError("--compare-determinism requires exactly two --run-dir arguments")
            compare_determinism(results[0], results[1])
    except Exception as exc:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, "runs": results}, indent=2))
    else:
        for res in results:
            extra = []
            if "learner_checkpoint" in res:
                extra.append(f"learner=v{res['learner_checkpoint']['checkpoint_version']}")
            if "recovery" in res:
                extra.append(f"recovery={res['recovery']['latest_directory']}")
            if "resume" in res:
                extra.append(f"resume={res['resume']['mode']}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            print(f"PASS: {res['run_id']} [{res['protocol']}, seed={res['root_seed']}, status={res['status']}]{suffix}")
        if args.compare_determinism:
            print("PASS: determinism comparison matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
