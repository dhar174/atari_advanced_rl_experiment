from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

from gymnasium.spaces import Box, Dict, Discrete
import numpy as np
import pytest
from stable_baselines3.common.buffers import DictReplayBuffer, ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
import torch

from atari_rl.resources import MemoryBackend, ResourceTelemetry, replay_storage, tensor_storage


def test_tensor_storage_counts_backing_once_without_retaining_view():
    tensor = torch.empty(16, dtype=torch.float32)
    view = tensor[4:8]
    ref = weakref.ref(view)
    report = tensor_storage((tensor, view, torch.empty(3, dtype=torch.int64)))
    assert report == {"status": "measured", "bytes": 16 * 4 + 3 * 8, "storages": 2}
    del view
    assert ref() is None


@pytest.mark.parametrize("optimized", [False, True])
def test_replay_capacity_and_bytes_after_wraparound(optimized):
    shape = (4, 5, 7)
    envs, rows = 2, 4
    buffer = ReplayBuffer(
        rows * envs, Box(0, 255, shape, dtype=np.uint8), Discrete(3), device="cpu",
        n_envs=envs, optimize_memory_usage=optimized, handle_timeout_termination=False,
    )
    initial = replay_storage(buffer)
    assert initial["capacity_transitions"] == rows * envs
    assert initial["sampleable_transitions"] == 0
    obs = np.zeros((envs, *shape), dtype=np.uint8)
    for _ in range(rows + 1):
        buffer.add(obs, obs, np.zeros((envs, 1), np.int64), np.zeros(envs),
                   np.zeros(envs), [{} for _ in range(envs)])
    full = replay_storage(buffer)
    assert full["occupied_slots"] == rows * envs
    assert full["sampleable_transitions"] == (rows - int(optimized)) * envs
    assert full["observation_bytes"] == (1 if optimized else 2) * rows * envs * np.prod(shape)
    assert full["metadata_bytes"] == rows * envs * (8 + 4 + 4 + 4)
    assert full["total_bytes"] == full["observation_bytes"] + full["metadata_bytes"]


def test_host_memory_and_nested_cgroup_limits_are_distinct():
    files = {
        "/proc/self/status": "VmRSS:\t10 kB\nVmHWM:\t20 kB\n",
        "/proc/meminfo": "MemTotal: 100 kB\nMemAvailable: 25 kB\n",
        "/proc/self/cgroup": "0::/outer/job\n",
        "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/outer/job/memory.current": "30",
        "/sys/fs/cgroup/outer/job/memory.max": "100",
        "/sys/fs/cgroup/outer/memory.current": "90",
        "/sys/fs/cgroup/outer/memory.max": "100",
    }
    reading = MemoryBackend(read=lambda path: files.get(str(path))).sample()
    assert reading["metrics"]["host.rss_bytes"] == 10 * 1024
    assert reading["metrics"]["host.rss_lifetime_hwm_bytes"] == 20 * 1024
    assert reading["headroom"]["host_memavailable_percent"] == 25
    limits = {k: v for k, v in reading["headroom"].items() if k.startswith("cgroup:")}
    assert limits == {"cgroup:/sys/fs/cgroup/outer/job": 70, "cgroup:/sys/fs/cgroup/outer": 10}
    assert reading["cuda_status"] == "not_applicable"


@pytest.mark.parametrize("mount_root,expected", [("/..", 55.0), ("/unrelated", None)])
def test_cgroup_namespace_root_does_not_use_an_unrelated_mount(mount_root, expected):
    files = {
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": f"1 0 0:1 {mount_root} /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/memory.current": "45",
        "/sys/fs/cgroup/memory.max": "100",
    }
    reading = MemoryBackend(read=lambda path: files.get(str(path))).sample()
    assert reading["headroom"].get("cgroup:/sys/fs/cgroup") == expected


def test_cuda_uses_the_bound_device_and_resets_before_each_window():
    events = []

    def action(name, result=None):
        def call(device):
            events.append((name, str(device)))
            return result
        return call

    cuda = SimpleNamespace(
        synchronize=action("sync"), reset_peak_memory_stats=action("reset"),
        memory_allocated=action("allocated", 20), memory_reserved=action("reserved", 30),
        max_memory_allocated=action("peak_allocated", 40),
        max_memory_reserved=action("peak_reserved", 50),
        mem_get_info=action("driver", (15, 100)),
    )
    backend = MemoryBackend(read=lambda _: None, cuda=cuda)
    backend.set_device("cuda:1")
    r = ResourceTelemetry(20, backend=backend)
    for phase in ("profiling_warmup", "steady_state"):
        r.start_phase(phase)
        r.end_phase(phase)
    report = r.report()
    assert events[0:2] == [("sync", "cuda:1"), ("reset", "cuda:1")]
    assert events.count(("reset", "cuda:1")) == 2
    assert all(device == "cuda:1" for _, device in events)
    assert report["cuda"]["status"] == "measured"
    assert report["steady_state_headroom"]["budgets"]["cuda_driver_free_percent"]["minimum_percent"] == 15
    assert report["steady_state_headroom"]["status"] == "below_target"
    assert report["phases"]["steady_state"]["metrics"]["cuda.peak_reserved_bytes"]["max"] == 50


def test_missing_probes_do_not_fabricate_capacity_or_measurements():
    r = ResourceTelemetry(20, backend=MemoryBackend(read=lambda _: None))
    r.start_phase("steady_state")
    r.end_phase("steady_state")
    report = r.report()
    assert report["host"]["status"] == "unavailable"
    assert report["cuda"]["status"] == "not_applicable"
    headroom = report["steady_state_headroom"]
    assert headroom["status"] == "unavailable"
    assert headroom["coverage_complete"] is False and headroom["expected_samples"] == 2
    expected_missing = ["host_memavailable_percent"] if sys.platform == "linux" else []
    assert headroom["unavailable_budgets"] == expected_missing
    assert report["cgroups"]["status"] == "no_readable_finite_budget"


@pytest.mark.parametrize("operation", ["synchronize", "reset_peak_memory_stats"])
def test_failed_cuda_peak_reset_preserves_reason_and_suppresses_window_peaks(operation):
    def failed(_):
        raise RuntimeError("allocator unavailable")

    cuda = SimpleNamespace(
        synchronize=lambda _: None, reset_peak_memory_stats=lambda _: None,
        memory_allocated=lambda _: 20, memory_reserved=lambda _: 30,
        max_memory_allocated=lambda _: 400, max_memory_reserved=lambda _: 500,
        mem_get_info=lambda _: (15, 100),
    )
    setattr(cuda, operation, failed)
    backend = MemoryBackend(read=lambda _: None, cuda=cuda)
    backend.set_device("cuda:1")
    r = ResourceTelemetry(20, backend=backend)
    r.start_phase("profiling_warmup")
    r.end_phase("profiling_warmup")
    report = r.report()
    assert report["cuda"]["status"] == "partial"
    phase = report["phases"]["profiling_warmup"]
    expected_reason = f"{operation}: RuntimeError: allocator unavailable"
    assert phase["cuda_peak_reset"] is False
    assert phase["cuda_peak_reset_reason"] == expected_reason
    assert not any(name.startswith("cuda.peak_") for name in phase["metrics"])
    assert phase["metrics"]["cuda.allocated_bytes"]["max"] == 20

    setattr(cuda, operation, lambda _: None)
    r.start_phase("steady_state")
    r.end_phase("steady_state")
    recovered = r.report()["phases"]["steady_state"]
    assert recovered["cuda_peak_reset"] is True
    assert "cuda_peak_reset_reason" not in recovered
    assert recovered["metrics"]["cuda.peak_reserved_bytes"]["max"] == 500
    assert r.report()["phases"]["profiling_warmup"]["cuda_peak_reset_reason"] == expected_reason


@pytest.mark.skipif(not Path("/proc/self/status").is_file(), reason="requires Linux procfs")
def test_touched_memory_in_new_process_increases_resident_bytes():
    command = """
from atari_rl.resources import MemoryBackend
r = MemoryBackend()
before = r.sample()['metrics']['host.rss_bytes']
allocation = bytearray(24 * 1024 * 1024)
for i in range(0, len(allocation), 4096):
    allocation[i] = 1
after = r.sample()['metrics']['host.rss_bytes']
print(after - before)
"""
    result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True, check=True)
    assert not result.stderr
    assert int(result.stdout) >= 12 * 1024 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device in pinned CPU environment")
def test_real_cuda_peak_counter_records_known_allocation():
    backend = MemoryBackend()
    backend.set_device(torch.device("cuda", torch.cuda.current_device()))
    assert backend.reset_cuda_peak()
    before = backend.sample()["metrics"]["cuda.allocated_bytes"]
    tensor = torch.empty(1024 * 1024, dtype=torch.float32, device=backend.device)
    metrics = backend.sample()["metrics"]
    assert metrics["cuda.peak_allocated_bytes"] >= before + tensor.numel() * tensor.element_size()


def test_ancestor_cgroup_mount_does_not_guess_namespace_relative_leaf():
    files = {
        "/proc/self/cgroup": "0::/job\n",
        "/proc/self/mountinfo": "1 0 0:1 /.. /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/memory.current": "45",
        "/sys/fs/cgroup/memory.max": "100",
        "/sys/fs/cgroup/job/memory.current": "99",
        "/sys/fs/cgroup/job/memory.max": "100",
    }
    r = ResourceTelemetry(20, backend=MemoryBackend(read=lambda path: files.get(str(path))))
    r.start_phase("steady_state")
    r.end_phase("steady_state")
    report = r.report()
    assert report["cgroups"]["scope_kinds"] == {"cgroup:/sys/fs/cgroup": "namespace_ancestor_only"}
    assert report["steady_state_headroom"]["budgets"].keys() == {"cgroup:/sys/fs/cgroup"}


def test_unrecognized_dict_replay_layout_is_not_measured_as_zero():
    replay = DictReplayBuffer(8, Dict({"frames": Box(0, 255, (4, 5, 7), dtype=np.uint8)}),
                              Discrete(3), device="cpu")
    assert replay_storage(replay)["status"] == "unavailable"


def test_virtual_storage_does_not_claim_backing_bytes_or_exact_batch_max():
    meta = torch.empty((2, 4), device="meta")
    actual = torch.ones((2, 4))
    assert tensor_storage([meta])["bytes"] is None
    assert tensor_storage([meta, actual])["status"] == "partial"
    r = ResourceTelemetry(20, backend=MemoryBackend(read=lambda _: None))
    r.observe_batch(ReplayBufferSamples(meta, actual[:, :1], actual, actual[:, :1], actual[:, :1]))
    assert r.report()["sample_batch"]["partial_batches"] == 1
    assert r.report()["sample_batch"]["max_bytes"] is None


def test_known_budget_missing_during_steady_state_is_partial():
    files = {
        "/proc/meminfo": "MemTotal: 100 kB\nMemAvailable: 70 kB\n",
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/memory.current": "45",
        "/sys/fs/cgroup/memory.max": "100",
    }
    r = ResourceTelemetry(20, backend=MemoryBackend(read=lambda path: files.get(str(path))))
    r.start_phase("setup")
    r.end_phase("setup")
    del files["/sys/fs/cgroup/memory.current"]
    r.start_phase("steady_state")
    r.end_phase("steady_state")
    headroom = r.report()["steady_state_headroom"]
    assert headroom["status"] == "partial"
    assert headroom["unavailable_budgets"] == ["cgroup:/sys/fs/cgroup"]


@pytest.mark.parametrize("available", [10, 70])
def test_intermittent_steady_state_headroom_is_insufficient_coverage(available):
    files = {
        "/proc/meminfo": f"MemTotal: 100 kB\nMemAvailable: {available} kB\n",
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/memory.current": "45",
        "/sys/fs/cgroup/memory.max": "100",
    }
    r = ResourceTelemetry(20, backend=MemoryBackend(read=lambda path: files.get(str(path))))
    r.start_phase("steady_state")
    del files["/proc/meminfo"]
    r.end_phase("steady_state")

    headroom = r.report()["steady_state_headroom"]
    assert headroom["status"] == ("below_target" if available < 20 else "insufficient_coverage")
    assert headroom["coverage_complete"] is False
    assert headroom["unavailable_budgets"] == []
    assert headroom["budgets"]["host_memavailable_percent"] == {
        "minimum_percent": available, "samples": 1, "expected_samples": 2,
        "status": "insufficient_coverage",
    }
    assert headroom["budgets"]["cgroup:/sys/fs/cgroup"] == {
        "minimum_percent": 55, "samples": 2, "expected_samples": 2, "status": "met",
    }


def test_unindexed_cuda_device_is_resolved_before_later_sampling():
    class CUDA:
        def current_device(self):
            return 2

    backend = MemoryBackend(read=lambda _: None, cuda=CUDA())
    backend.set_device("cuda")
    assert backend.device == torch.device("cuda:2")


def test_cuda_headroom_expected_even_if_driver_query_never_succeeds():
    def unavailable(_):
        raise RuntimeError("driver has no reading")

    cuda = SimpleNamespace(
        synchronize=lambda _: None, reset_peak_memory_stats=lambda _: None,
        memory_allocated=lambda _: 20, memory_reserved=lambda _: 30,
        max_memory_allocated=lambda _: 40, max_memory_reserved=lambda _: 50,
        mem_get_info=unavailable,
    )
    backend = MemoryBackend(
        read=lambda path: "MemTotal: 100 kB\nMemAvailable: 75 kB\n" if str(path) == "/proc/meminfo" else None,
        cuda=cuda,
    )
    backend.set_device("cuda:1")
    telemetry = ResourceTelemetry(20, backend=backend)
    telemetry.start_phase("steady_state")
    telemetry.end_phase("steady_state")

    report = telemetry.report()
    assert report["cuda"]["status"] == "partial"
    headroom = report["steady_state_headroom"]
    assert headroom["status"] == "partial"
    assert headroom["unavailable_budgets"] == ["cuda_driver_free_percent"]
    assert headroom["coverage_complete"] is False
    assert headroom["expected_samples"] == 2
    assert headroom["budgets"]["host_memavailable_percent"]["samples"] == 2
    assert "cuda_driver_free_percent" not in headroom["budgets"]


@pytest.mark.parametrize("limit,status", [("100", "partial"), ("max", "met")])
def test_known_finite_cgroup_limit_requires_samples_from_first_capture(limit, status):
    files = {
        "/proc/meminfo": "MemTotal: 100 kB\nMemAvailable: 75 kB\n",
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        "/sys/fs/cgroup/memory.max": limit,
    }
    telemetry = ResourceTelemetry(20, backend=MemoryBackend(read=lambda path: files.get(str(path))))
    telemetry.start_phase("steady_state")
    telemetry.end_phase("steady_state")
    headroom = telemetry.report()["steady_state_headroom"]
    assert headroom["status"] == status
    expected_missing = ["cgroup:/sys/fs/cgroup"] if limit != "max" else []
    assert headroom["unavailable_budgets"] == expected_missing
    assert headroom["coverage_complete"] == (limit == "max")
    assert headroom["expected_samples"] == 2
