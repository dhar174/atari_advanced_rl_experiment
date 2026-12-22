"""Bounded memory telemetry and storage accounting for training profiles."""
from collections.abc import Mapping
from itertools import chain
from pathlib import Path
import re
import sys

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
import torch


CUDA_METRICS = (
    "allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
    "free_bytes", "total_bytes",
)
HOST_METRICS = ("rss_bytes", "rss_lifetime_hwm_bytes", "available_bytes", "total_bytes")
WINDOWS = frozenset({"profiling_warmup", "steady_state"})
RESOURCE_STAGES = frozenset({
    "actor_encoder", "actor_value_head", "replay_sample", "replay_to_tensor", "host_to_device",
    "learner_encoder_online", "learner_encoder_target", "learner_value_head_online",
    "learner_value_head_target", "td_loss", "backward", "optimizer_step",
})
_READ_ERRORS = (OSError, UnicodeError, ValueError)
_CUDA_ERRORS = (RuntimeError, OSError, ValueError, AssertionError, NotImplementedError)


def _read_text(path):
    try:
        return Path(path).read_text()
    except _READ_ERRORS:
        return None


def _kib_fields(text, fields):
    result = {}
    for line in (text or "").splitlines():
        name, _, value = line.partition(":")
        value = value.split()
        if name in fields and len(value) == 2 and value[1] == "kB" and value[0].isascii() and value[0].isdigit():
            result[fields[name]] = int(value[0]) * 1024
    return result


def _unescape_mount(text):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), text)


def _cgroup_directories(cgroup, mounts):
    group = next((Path(line[3:]) for line in (cgroup or "").splitlines() if line.startswith("0::/")), None)
    if group is None or ".." in group.parts:
        return {}
    directories = {}
    for line in (mounts or "").splitlines():
        left, _, right = line.partition(" - ")
        if not right.startswith("cgroup2 "):
            continue
        fields = left.split()
        if len(fields) < 5:
            continue
        root, mount = map(lambda part: Path(_unescape_mount(part)), fields[3:5])
        if not (root.is_absolute() and mount.is_absolute()):
            continue
        if group.is_relative_to(root):
            relative = group.relative_to(root)
        elif root.parts[:2] == ("/", ".."):
            # "/.." identifies an ancestor of the cgroup namespace, not
            # the namespace root itself. A sibling under this mount may
            # have the same name as the namespace-relative group.
            directories.setdefault(mount, "namespace_ancestor_only")
            continue
        else:
            # Do not read the limits of a different mounted cgroup subtree.
            continue
        for inside in (relative, *relative.parents):
            directories[mount / inside] = "process_cgroup" if inside == relative else "ancestor"
    return directories


def _number(text):
    token = (text or "").strip()
    return int(token) if token.isascii() and token.isdigit() else None


def _free_percent(free, total):
    return max(0.0, min(100.0, 100 * free / total))


class MemoryBackend:
    """Read Linux RSS/cgroups and CUDA allocator counters without retaining tensors."""

    def __init__(self, *, read=_read_text, cuda=torch.cuda):
        self.read = read
        self.cuda = cuda
        self.device = torch.device("cpu")
        self.cuda_peak_reset_reason: str | None = None
        self.cgroups = _cgroup_directories(self._read("/proc/self/cgroup"), self._read("/proc/self/mountinfo"))

    def _read(self, path):
        try:
            return self.read(path)
        except _READ_ERRORS:
            return None

    def set_device(self, device):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", self.cuda.current_device())
        self.device = device

    def reset_cuda_peak(self):
        self.cuda_peak_reset_reason = None
        if self.device.type != "cuda":
            return None
        operation = "synchronize"
        try:
            self.cuda.synchronize(self.device)
            operation = "reset_peak_memory_stats"
            self.cuda.reset_peak_memory_stats(self.device)
        except _CUDA_ERRORS as error:
            self.cuda_peak_reset_reason = f"{operation}: {type(error).__name__}: {error}"
            return False
        return True

    def sample(self):
        metrics = _kib_fields(self._read("/proc/self/status"), {
            "VmRSS": "host.rss_bytes", "VmHWM": "host.rss_lifetime_hwm_bytes",
        })
        metrics.update(_kib_fields(self._read("/proc/meminfo"), {
            "MemAvailable": "host.available_bytes", "MemTotal": "host.total_bytes",
        }))
        headroom = {}
        expected = {"host_memavailable_percent"} if sys.platform == "linux" else set()
        if metrics.get("host.total_bytes") and "host.available_bytes" in metrics:
            headroom["host_memavailable_percent"] = _free_percent(
                metrics["host.available_bytes"], metrics["host.total_bytes"],
            )
        for path in self.cgroups:
            limit = _number(self._read(path / "memory.max"))
            if limit is None:
                continue
            name = f"cgroup:{path}"
            expected.add(name)
            if limit == 0:
                continue
            current = _number(self._read(path / "memory.current"))
            if current is not None:
                metrics[f"{name}.current_bytes"] = current
                metrics[f"{name}.limit_bytes"] = limit
                headroom[name] = _free_percent(limit - current, limit)

        cuda_status = "not_applicable"
        if self.device.type == "cuda":
            expected.add("cuda_driver_free_percent")
            cuda_metrics = {}
            for key, method in zip(CUDA_METRICS[:4], (
                self.cuda.memory_allocated, self.cuda.memory_reserved,
                self.cuda.max_memory_allocated, self.cuda.max_memory_reserved,
            ), strict=True):
                try:
                    cuda_metrics[key] = int(method(self.device))
                except _CUDA_ERRORS:
                    pass
            try:
                free, total = self.cuda.mem_get_info(self.device)
            except _CUDA_ERRORS:
                pass
            else:
                cuda_metrics.update(free_bytes=int(free), total_bytes=int(total))
                if total > 0:
                    headroom["cuda_driver_free_percent"] = _free_percent(free, total)
            metrics.update({f"cuda.{key}": value for key, value in cuda_metrics.items()})
            cuda_status = "measured" if len(cuda_metrics) == len(CUDA_METRICS) else (
                "partial" if cuda_metrics else "unavailable"
            )
        return {"metrics": metrics, "headroom": headroom, "cuda_status": cuda_status,
                "expected_headroom_budgets": sorted(expected | headroom.keys())}


def tensor_storage(tensors):
    """Measure unique backing storage at this instant, including storage of views."""
    seen = set()
    total, partial = 0, False
    for tensor in tensors:
        try:
            if tensor.is_meta:
                partial = True
                continue
            storage = tensor.untyped_storage()
            size = storage.nbytes()
            key = (tensor.device, storage.data_ptr(), size)
        except (RuntimeError, NotImplementedError):
            partial = True
            continue
        if size and key not in seen:
            seen.add(key)
            total += size
    return {"status": ("partial" if seen else "unavailable") if partial else "measured",
            "bytes": total if seen or not partial else None, "storages": len(seen)}


def _tree_tensors(values):
    if isinstance(values, torch.Tensor):
        yield values
    elif isinstance(values, Mapping):
        for value in values.values():
            yield from _tree_tensors(value)
    elif isinstance(values, (list, tuple)):
        for value in values:
            yield from _tree_tensors(value)


def _array_backing(arrays, seen):
    total = 0
    for array in arrays:
        if not isinstance(array, np.ndarray):
            continue
        owner = array
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        address = owner.__array_interface__["data"][0]
        if address not in seen:
            seen.add(address)
            total += owner.nbytes
    return total


def replay_storage(replay):
    reporter = getattr(replay, "storage_report", None)
    if callable(reporter):
        report = reporter()
        if isinstance(report, Mapping) and report.get("status") == "measured":
            return dict(report)
    if not isinstance(replay, ReplayBuffer) or not isinstance(replay.observations, np.ndarray):
        return {"status": "unavailable", "reason": "unrecognized SB3 replay layout"}
    shared = replay.optimize_memory_usage
    seen = set()
    observation = _array_backing((replay.observations, getattr(replay, "next_observations", None)), seen)
    metadata = _array_backing((replay.actions, replay.rewards, replay.dones, replay.timeouts), seen)
    capacity = replay.buffer_size * replay.n_envs
    occupied = replay.size() * replay.n_envs
    return {
        "status": "measured", "unit": "transitions", "capacity_transitions": capacity,
        "occupied_slots": occupied, "sampleable_transitions": occupied - (replay.n_envs if replay.full and shared else 0),
        "max_sampleable_transitions": capacity - (replay.n_envs if shared else 0),
        "observation_layout": "shared" if shared else "separate_current_and_next",
        "observation_bytes": observation, "metadata_bytes": metadata, "total_bytes": observation + metadata,
        "unique_frames": None, "sequence_starts": None, "hidden_state_bytes": None, "priority_index_bytes": None,
    }


def _aggregate(values, target):
    for name, value in values.items():
        if name not in target:
            target[name] = {"first": value, "last": value, "min": value, "max": value, "samples": 1}
        else:
            sample = target[name]
            sample["last"] = value
            sample["min"] = min(sample["min"], value)
            sample["max"] = max(sample["max"], value)
            sample["samples"] += 1


class ResourceTelemetry:
    """Keep only scalar summaries for a fixed set of phases and stage boundaries."""

    def __init__(self, min_headroom_percent, *, backend=None):
        self.target = min_headroom_percent
        self.backend = backend if backend is not None else MemoryBackend()
        self.phases = {}
        self.expected_headroom_budgets = set()
        self.models = {}
        self.optimizer = {}
        self.replay = {}
        self.batch = {"measured_batches": 0, "partial_batches": 0, "unavailable_batches": 0,
                      "max_bytes": None, "max_transitions": None}
        self._cycle_seen = set()

    def start_phase(self, phase):
        reset = self.backend.reset_cuda_peak() if phase in WINDOWS else None
        phase_data = {"samples": 0, "metrics": {}, "headroom": {}, "stages": {}, "cuda_peak_reset": reset}
        if reset is False:
            phase_data["cuda_peak_reset_reason"] = self.backend.cuda_peak_reset_reason
        self.phases[phase] = phase_data
        self.capture(phase)

    def end_phase(self, phase):
        self.capture(phase)

    def begin_cycle(self):
        self._cycle_seen.clear()

    def first_stage(self, phase, name):
        if phase not in WINDOWS or name not in RESOURCE_STAGES or name in self._cycle_seen:
            return False
        self._cycle_seen.add(name)
        return True

    def capture(self, phase, stage=None, boundary=None):
        snapshot = self.backend.sample()
        phase_data = self.phases[phase]
        metrics = snapshot["metrics"]
        if phase_data["cuda_peak_reset"] is not True:
            metrics = {key: value for key, value in metrics.items() if not key.startswith("cuda.peak_")}
        phase_data["samples"] += 1
        _aggregate(metrics, phase_data["metrics"])
        _aggregate(snapshot["headroom"], phase_data["headroom"])
        self.expected_headroom_budgets.update(snapshot.get("expected_headroom_budgets", snapshot["headroom"]))
        if stage is not None:
            data = phase_data["stages"].setdefault(stage, {}).setdefault(boundary, {"samples": 0, "metrics": {}})
            data["samples"] += 1
            _aggregate({key: value for key, value in metrics.items() if not key.startswith("cuda.peak_")},
                       data["metrics"])

    def bind_model_device(self, model):
        parameter = next(model.q_net.parameters(), None)
        self.backend.set_device(parameter.device if parameter is not None else model.device)

    def with_model(self, model, point):
        self.bind_model_device(model)
        if not self.models:
            for name, module in (("online", model.q_net), ("target", model.q_net_target)):
                self.models[name] = {
                    "parameters": sum(parameter.numel() for parameter in module.parameters()),
                    "storage": tensor_storage(chain(module.parameters(), module.buffers())),
                }
        self.replay[point] = replay_storage(model.replay_buffer)
        self.optimizer[point] = tensor_storage(_tree_tensors(model.policy.optimizer.state))

    def observe_batch(self, batch):
        storage = tensor_storage(_tree_tensors(batch))
        if storage["status"] == "measured":
            self.batch["max_bytes"] = max(self.batch["max_bytes"] or 0, storage["bytes"])
        self.batch[f"{storage['status']}_batches"] += 1
        self.batch["max_transitions"] = max(self.batch["max_transitions"] or 0, int(batch.actions.shape[0]))

    def report(self):
        metric_keys = {key for data in self.phases.values() for key in data["metrics"]}
        steady_state = self.phases.get("steady_state", {})
        expected_samples = steady_state.get("samples", 0)
        budgets = {}
        for name, values in steady_state.get("headroom", {}).items():
            if values["samples"] < expected_samples:
                status = "insufficient_coverage"
            else:
                status = "met" if values["min"] >= self.target else "below_target"
            budgets[name] = {"minimum_percent": values["min"], "samples": values["samples"],
                             "expected_samples": expected_samples, "status": status}

        missing_budgets = sorted(self.expected_headroom_budgets - budgets.keys())
        partially_sampled = any(entry["samples"] < expected_samples for entry in budgets.values())
        coverage_complete = bool(budgets) and not missing_budgets and not partially_sampled
        if not budgets:
            headroom_status = "unavailable"
        elif any(entry["minimum_percent"] < self.target for entry in budgets.values()):
            headroom_status = "below_target"
        elif partially_sampled:
            headroom_status = "insufficient_coverage"
        else:
            headroom_status = "partial" if missing_budgets else "met"

        cuda_measured = sum(f"cuda.{name}" in metric_keys for name in CUDA_METRICS)
        cuda = self.backend.device.type == "cuda"
        cgroups = sorted(key.removesuffix(".limit_bytes") for key in metric_keys
                         if key.startswith("cgroup:") and key.endswith(".limit_bytes"))
        scope_kinds = {f"cgroup:{path}": kind for path, kind in self.backend.cgroups.items()
                       if f"cgroup:{path}" in cgroups}
        return {
            "host": {"status": "measured" if "host.rss_bytes" in metric_keys else "unavailable",
                     "unavailable_metrics": [name for name in HOST_METRICS if f"host.{name}" not in metric_keys]},
            "cuda": {"device": str(self.backend.device), "status": (
                ("measured" if cuda_measured == len(CUDA_METRICS) else "partial" if cuda_measured else "unavailable")
                if cuda else "not_applicable"),
                "unavailable_metrics": [name for name in CUDA_METRICS if cuda and f"cuda.{name}" not in metric_keys]},
            "cgroups": {"status": "measured" if cgroups else "no_readable_finite_budget",
                        "scopes": cgroups, "scope_kinds": scope_kinds},
            "models": self.models, "optimizer": self.optimizer, "replay": self.replay, "sample_batch": self.batch,
            "pinned_staging": {"status": "not_applicable", "bytes": None},
            "steady_state_headroom": {
                "target_percent": self.target, "comparison": "minimum_observed_by_budget",
                "budgets": budgets, "unavailable_budgets": missing_budgets,
                "expected_samples": expected_samples, "coverage_complete": coverage_complete,
                "status": headroom_status,
            },
            "phases": self.phases,
        }
