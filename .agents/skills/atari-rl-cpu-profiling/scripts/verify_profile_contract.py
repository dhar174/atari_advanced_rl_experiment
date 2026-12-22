#!/usr/bin/env python3
"""Verify atari_rl profile.json, operators.json, attention.json, and TensorBoard counter contracts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_OPERATOR_BYTES = 2 * 1024 ** 2
MAX_ATTENTION_BYTES = 64 * 1024 ** 2
MAX_ATTENTION_SAMPLES = 8

STAGES = (
    "environment_step", "actor_preprocess", "actor_encoder", "actor_memory", "actor_value_head",
    "replay_sample", "replay_to_tensor", "host_to_device", "learner_update",
    "learner_encoder_online", "learner_encoder_target", "learner_recurrence_online",
    "learner_recurrence_target", "learner_value_head_online", "learner_value_head_target",
    "quantile_target_build", "quantile_loss", "td_loss", "backward", "optimizer_step",
    "target_update", "logging", "checkpoint_io", "memory_probe",
)
INACTIVE_FEEDFORWARD = frozenset({
    "actor_memory", "learner_recurrence_online", "learner_recurrence_target",
    "quantile_target_build", "quantile_loss",
})
DISPATCH_LABELS = frozenset({
    "native_mha", "sdpa_math", "sdpa_cpu_flash", "sdpa_flash_operator",
    "sdpa_efficient_operator", "sdpa_cudnn_operator", "sdpa_overrideable_operator",
    "multiple_observed_paths", "sdpa_backend_unobserved", "observed_matmul_softmax", "unobserved",
})
COUNTER_NAMES = (
    "real_agent_decisions", "vector_steps", "emulator_frames", "optimizer_updates",
    "sampled_transitions", "sampled_valid_learning_positions", "burn_in_positions", "evaluation_decisions",
)
REUSE_NAMES = ("optimizer_updates", "sampled_transitions", "sampled_valid_learning_positions")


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


def check_local_json(base_dir: Path, ref: dict, label: str, *, max_bytes: int | None = None) -> tuple[Path, dict]:
    if not isinstance(ref, dict):
        raise ValueError(f"{label}: reference must be a JSON object")
    name, expected = ref.get("path"), ref.get("sha256")
    if not isinstance(name, str) or not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        raise ValueError(f"{label}: invalid path or sha256")
    rel = Path(name)
    if rel.is_absolute() or len(rel.parts) != 1 or rel.suffix != ".json":
        raise ValueError(f"{label}: path {name!r} must be a single .json filename")
    path = base_dir / rel
    if path.is_symlink() or not path.is_file() or path.resolve().parent != base_dir.resolve():
        raise ValueError(f"{label}: missing, symlinked, or escaping file {path}")
    if max_bytes is not None and path.stat().st_size > max_bytes:
        raise ValueError(f"{label}: file exceeds {max_bytes} byte ceiling")
    if sha256_file(path) != expected:
        raise ValueError(f"{label}: sha256 mismatch for {path}")
    return path, read_json(path)


def verify_counter_window(window: dict, label: str) -> None:
    wall_ns = window.get("wall_ns")
    if type(wall_ns) is not int or wall_ns < 0:
        raise ValueError(f"{label}: invalid wall_ns {wall_ns!r}")
    start, end, counts = window.get("start_counts", {}), window.get("end_counts", {}), window.get("counts", {})
    for name in COUNTER_NAMES:
        if name not in start or name not in end or name not in counts:
            raise ValueError(f"{label}: missing counter {name!r}")
        b, e = start[name], end[name]
        expected_delta = None if b is None or e is None or e < b else e - b
        if counts[name] != expected_delta:
            raise ValueError(f"{label}: delta mismatch for {name!r}: {counts[name]!r} != {expected_delta!r}")
    rates, reasons = window.get("rates", {}), window.get("rate_unavailability", {})
    for name in COUNTER_NAMES:
        key = f"{name}_per_second"
        if counts[name] is None or wall_ns <= 0:
            if rates.get(key) is not None or key not in reasons:
                raise ValueError(f"{label}: {key} must be null with unavailability reason")
        else:
            expected = counts[name] * 1e9 / wall_ns
            actual = rates.get(key)
            if actual is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{label}: {key} mismatch ({actual!r} != {expected!r})")
    denom = counts["real_agent_decisions"]
    for name in REUSE_NAMES:
        key = f"{name}_per_real_decision"
        if counts[name] is None or denom is None or denom <= 0:
            if rates.get(key) is not None or key not in reasons:
                raise ValueError(f"{label}: {key} must be null with unavailability reason")
        else:
            expected = counts[name] / denom
            actual = rates.get(key)
            if actual is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{label}: {key} mismatch ({actual!r} != {expected!r})")


def verify_operators(run_dir: Path, ref: dict, *, device: str) -> dict:
    path, op = check_local_json(run_dir, ref, "profile.operators", max_bytes=MAX_OPERATOR_BYTES)
    if op.get("schema_version") != 1:
        raise ValueError(f"operators.json schema_version {op.get('schema_version')!r} != 1")
    interval = op.get("interval", {})
    trace = op.get("trace")
    labels = []
    if trace is not None:
        rt = trace.get("runtime", {})
        if device == "cpu" and rt.get("device_timing_status") != "not_applicable_on_cpu":
            raise ValueError(f"unexpected CPU device_timing_status: {rt.get('device_timing_status')!r}")
        for call in trace.get("attention", []):
            label = call.get("self_attention_dispatch")
            if label not in DISPATCH_LABELS:
                raise ValueError(f"unknown self_attention_dispatch label {label!r}")
            labels.append(label)
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "interval_status": interval.get("status"),
        "attention_calls": len(labels),
        "dispatch_labels": sorted(set(labels)),
    }


def verify_profile(run_dir: Path, *, require_operators: bool = False) -> dict:
    run_dir = run_dir.resolve()
    manifest = read_json(run_dir / "manifest.json")
    pref = manifest.get("training", {}).get("profile")
    if not isinstance(pref, dict):
        raise ValueError("manifest missing training.profile reference")
    path, prof = check_local_json(run_dir, pref, "training.profile")
    if prof.get("schema_version") != 1 or prof.get("run_id") != manifest.get("run_id"):
        raise ValueError("profile.json schema_version or run_id mismatch")
    if prof.get("coverage") not in ("complete", "shortened", "empty"):
        raise ValueError(f"invalid profile coverage {prof.get('coverage')!r}")
    timing = prof.get("timing", {})
    if timing.get("clock") != "perf_counter_ns" or timing.get("evaluation_included") is not False:
        raise ValueError("profile.timing violates perf_counter_ns / evaluation_included=False contract")
    device = prof.get("device")
    phases = prof.get("phases", {})
    for pname, pdata in phases.items():
        stages = pdata.get("stages", {})
        missing = [s for s in STAGES if s not in stages]
        if missing:
            raise ValueError(f"phase {pname!r} missing stages: {missing}")
        for s in INACTIVE_FEEDFORWARD:
            if stages[s]["status"] != "not_applicable":
                raise ValueError(f"phase {pname!r} stage {s!r} expected not_applicable on feedforward reference")
        if device == "cpu" and stages["host_to_device"]["status"] != "not_applicable":
            raise ValueError(f"phase {pname!r} host_to_device must be not_applicable on CPU")
        excl_sum = sum(stage["exclusive_ns"] for stage in stages.values())
        expected_unattr = pdata["wall_ns"] - excl_sum
        if pdata.get("unattributed_ns") != expected_unattr:
            raise ValueError(f"phase {pname!r} unattributed_ns {pdata.get('unattributed_ns')} != {expected_unattr}")
        if "counter_window" in pdata:
            verify_counter_window(pdata["counter_window"], f"profile.phases.{pname}.counter_window")
    counters = prof.get("counters")
    if counters is not None:
        if counters.get("counter_schema_version") != 1:
            raise ValueError("profile.counters counter_schema_version != 1")
        for wname, win in counters.get("windows", {}).items():
            verify_counter_window(win, f"profile.counters.windows.{wname}")
    resources = prof.get("resources", {})
    summary = {
        "run_id": prof["run_id"],
        "profile_path": str(path),
        "device": device,
        "coverage": prof["coverage"],
        "measured_rollouts": prof.get("measured_rollouts"),
        "phases": sorted(phases.keys()),
        "host_memory_status": resources.get("host", {}).get("status"),
        "cuda_memory_status": resources.get("cuda", {}).get("status"),
    }
    if "operators" in prof:
        summary["operators"] = verify_operators(run_dir, prof["operators"], device=device)
    elif require_operators:
        raise ValueError("profile.json missing operators reference (--require-operators)")
    return summary


def verify_attention_index(index_path: Path) -> dict:
    index_path = index_path.resolve()
    base = index_path.parent
    data = read_json(index_path)
    if data.get("schema_version") != 1 or data.get("index_origin") != 0:
        raise ValueError("attention.json must have schema_version == 1 and index_origin == 0")
    if data.get("max_weight_bytes", 0) > MAX_ATTENTION_BYTES or data.get("max_retained_bytes", 0) > MAX_ATTENTION_BYTES:
        raise ValueError("attention.json exceeds 64 MiB ceiling")
    samples = data.get("samples", [])
    if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_ATTENTION_SAMPLES:
        raise ValueError("attention.json samples must contain 1..8 entries")
    maps_checked = 0
    dispatch_checked = 0
    for sample in samples:
        for item in sample.get("maps", []):
            name, expected = item.get("path"), item.get("sha256")
            rel = Path(name)
            if rel.is_absolute() or len(rel.parts) != 1 or rel.suffix != ".png":
                raise ValueError(f"attention map path invalid: {name!r}")
            img = base / rel
            if img.is_symlink() or not img.is_file() or sha256_file(img) != expected:
                raise ValueError(f"attention map missing or digest mismatch: {img}")
            if item.get("scale") not in ("small", "medium", "large") or item.get("token_order") != "row_major":
                raise ValueError(f"attention map metadata invalid: {item}")
            maps_checked += 1
        if "dispatch" in sample:
            _, disp = check_local_json(base, sample["dispatch"], "attention.dispatch", max_bytes=MAX_OPERATOR_BYTES)
            if disp.get("schema_version") != 1:
                raise ValueError("attention-dispatch.json schema_version != 1")
            if not isinstance(disp.get("output_agreement", {}).get("finite"), bool):
                raise ValueError("attention-dispatch.json missing output_agreement.finite")
            for report_key in ("no_weights", "with_capture"):
                for call in disp.get(report_key, {}).get("attention", []):
                    if call.get("self_attention_dispatch") not in DISPATCH_LABELS:
                        raise ValueError(f"invalid dispatch label in {report_key}: {call.get('self_attention_dispatch')!r}")
            dispatch_checked += 1
    return {
        "index": str(index_path),
        "samples": len(samples),
        "maps_checked": maps_checked,
        "dispatch_receipts_checked": dispatch_checked,
    }


def verify_tensorboard(tb_dir: Path, *, require_tb: bool = False) -> dict:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        if require_tb:
            raise ValueError("tensorboard not installed; run `uv sync --locked --extra diagnostics`")
        return {"status": "skipped", "reason": "tensorboard_not_installed"}
    tb_dir = tb_dir.resolve()
    event_files = list(tb_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        raise ValueError(f"no TensorBoard event files found under {tb_dir}")
    all_tags: set[str] = set()
    nonfinite: list[str] = []
    for ef in event_files:
        ea = EventAccumulator(str(ef))
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            all_tags.add(tag)
            for ev in ea.Scalars(tag):
                if not math.isfinite(ev.value):
                    nonfinite.append(f"{tag}@{ev.step}")
    if "time/fps" in all_tags:
        raise ValueError("forbidden generic tag 'time/fps' present in TensorBoard events")
    if nonfinite:
        raise ValueError(f"non-finite TensorBoard scalar(s): {nonfinite[:5]}")
    counter_tags = sorted(t for t in all_tags if t.startswith(("counters/whole_training/", "counters/steady_state/")))
    if not counter_tags:
        raise ValueError("no counters/whole_training/* or counters/steady_state/* tags found in TensorBoard events")
    return {
        "status": "verified",
        "event_files": len(event_files),
        "counter_tags_count": len(counter_tags),
        "has_time_fps": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Run directory containing manifest.json and profile.json")
    parser.add_argument("--require-operators", action="store_true", help="Require operators.json linked from profile.json")
    parser.add_argument("--attention-index", type=Path, help="Path to attention.json produced by evaluate --attention-output")
    parser.add_argument("--tb-dir", type=Path, help="Directory to scan for TensorBoard event files")
    parser.add_argument("--require-tb", action="store_true", help="Fail instead of skipping if tensorboard is not installed")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = parser.parse_args(argv)

    if not any((args.run_dir, args.attention_index, args.tb_dir)):
        parser.error("supply at least one of --run-dir, --attention-index, or --tb-dir")

    report: dict = {"ok": True}
    try:
        if args.run_dir is not None:
            report["profile"] = verify_profile(args.run_dir, require_operators=args.require_operators)
        if args.attention_index is not None:
            report["attention"] = verify_attention_index(args.attention_index)
        if args.tb_dir is not None:
            report["tensorboard"] = verify_tensorboard(args.tb_dir, require_tb=args.require_tb)
    except Exception as exc:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for section in ("profile", "attention", "tensorboard"):
            if section in report:
                print(f"PASS [{section}]: {json.dumps(report[section])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
