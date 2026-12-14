"""Bounded, opt-in wall-clock profiling for the pinned synchronous SB3 runner."""
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from math import ceil
from threading import Lock
from time import perf_counter_ns
from unittest.mock import patch

from stable_baselines3.common import policies
from stable_baselines3.dqn import dqn
import torch

from .artifacts import atomic_json, digest
from .counters import counter_window, dense_snapshot
from .operators import OperatorRecorder, stage_annotation, write_operators
from .resources import WINDOWS, ResourceTelemetry


STAGES = (
    "environment_step", "actor_preprocess", "actor_encoder", "actor_memory", "actor_value_head",
    "replay_sample", "replay_to_tensor", "host_to_device", "learner_update",
    "learner_encoder_online", "learner_encoder_target", "learner_recurrence_online",
    "learner_recurrence_target", "learner_value_head_online", "learner_value_head_target",
    "quantile_target_build", "quantile_loss", "td_loss", "backward", "optimizer_step",
    "target_update", "logging", "checkpoint_io", "memory_probe",
)
INACTIVE = frozenset({
    "actor_memory", "learner_recurrence_online", "learner_recurrence_target",
    "quantile_target_build", "quantile_loss",
})
SAMPLED_PHASES = frozenset({"profiling_warmup", "steady_state", "finalization"})
COUNTERS = ("real_agent_decisions", "vector_steps", "optimizer_updates", "sampled_transitions")
_SB3_INSTRUMENTATION = Lock()


@dataclass(frozen=True)
class ProfileOptions:
    warmup_rollouts: int = 2
    rollouts: int = 6
    min_headroom_percent: float = 20.0
    operators: bool = False

    def __post_init__(self):
        if type(self.operators) is not bool:
            raise ValueError("operator profiling option must be a boolean")
        if type(self.warmup_rollouts) is not int or self.warmup_rollouts < 0:
            raise ValueError("profile warm-up rollouts must be a nonnegative integer")
        if type(self.rollouts) is not int or self.rollouts < 1:
            raise ValueError("profile rollouts must be a positive integer")
        if type(self.min_headroom_percent) not in (int, float) or not 0 <= self.min_headroom_percent <= 100:
            raise ValueError("profile headroom target must be a finite percentage in [0, 100]")


def stage_timer(device, *, clock=perf_counter_ns, synchronize=torch.cuda.synchronize):
    """Use a synchronized wall clock for device spans, not enqueue latency."""
    device = torch.device(device)
    if device.type == "cuda":
        def tick():
            synchronize(device)
            return clock()
        return tick
    return clock


@dataclass
class _Samples:
    durations: list[int] = field(default_factory=list)
    exclusive: int = 0

    def summary(self):
        ordered = sorted(self.durations)
        n, total = len(ordered), sum(ordered)
        return dict(status="measured", calls=n, total_ns=total, exclusive_ns=self.exclusive,
                    mean_ns=total / n, p50_ns=ordered[ceil(0.50 * n) - 1],
                    p95_ns=ordered[ceil(0.95 * n) - 1])


class StageProfiler:
    """Collect nested spans in bounded windows, separately from counters."""

    def __init__(self, options: ProfileOptions, *, clock=perf_counter_ns, resources: ResourceTelemetry | None = None):
        self.options = options
        self.resources = resources
        self.clock = self.device_clock = clock
        self.device = "cpu"
        self.phases = {}
        self.counts = dict.fromkeys(COUNTERS, 0)
        self.update_rollouts = 0
        self.phase = None
        self.counter_frames = None
        self.counter_lanes = None
        self._cycle_open = False
        self._operator_recorder = None
        self._operator_interval = None
        self._operator_device = None
        self._stack: list[int] = []
        self.advance("setup")

    @property
    def measuring(self):
        return self.phase in SAMPLED_PHASES

    def advance(self, phase: str):
        if phase == self.phase:
            return
        if self.resources is not None:
            self.finish()
            now = self.clock()
        else:
            now = self.clock()
            self.finish(now)
        self.phase = phase
        self._start = now
        self._initial = self.counts.copy()
        self._initial_frames = self.counter_frames.read() if self.counter_frames is not None else None
        self._rollouts = 0
        self._samples: dict[str, _Samples] = {}
        self._probe_calls = self._probe_ns = 0
        if self.resources is not None:
            self._probe(self.resources.start_phase, phase)

    def begin_rollout(self, update_bearing: bool):
        # Boundaries precede collection. The prior cycle's learner work has
        # already returned, including on the final cycle of a window.
        index = self.update_rollouts
        if not update_bearing:
            phase = "collection_warmup"
        elif index < self.options.warmup_rollouts:
            phase = "profiling_warmup"
        elif index < self.options.warmup_rollouts + self.options.rollouts:
            phase = "steady_state"
        else:
            phase = "unmeasured_training"
        self.advance(phase)
        self._cycle_open = True
        if self.options.operators and phase == "steady_state" and self._operator_recorder is None:
            recorder = OperatorRecorder(self._operator_device, compile_enabled=False)
            self._operator_recorder = recorder
            self._operator_interval = dict(phase=phase, start_counts=self.counts.copy(), status="recording")
            try:
                recorder.__enter__()
            except BaseException:
                self._operator_interval.update(status="failed", reason="operator_trace_start_failed")
                raise
        if self.resources is not None:
            self.resources.begin_cycle()

    def end_rollout(self, update_bearing: bool):
        self.close_operator_interval()
        self._rollouts += 1
        self.update_rollouts += int(update_bearing)
        if self.resources is not None and self.phase in WINDOWS:
            self._probe(self.resources.capture, self.phase)
        self._cycle_open = False

    def close_operator_interval(self, error=None):
        recorder = self._operator_recorder
        if recorder is None or not recorder.active:
            return
        self._operator_interval.update(end_counts=self.counts.copy(), status="incomplete" if error else "completed")
        try:
            recorder.__exit__(type(error) if error else None, error, error.__traceback__ if error else None)
        except BaseException:
            self._operator_interval["status"] = "failed"
            raise

    def _probe(self, operation, *args):
        with self._span("memory_probe"):
            operation(*args)

    def capture_memory(self, name, boundary):
        if self.resources is not None:
            self._probe(self.resources.capture, self.phase, name, boundary)

    def capture_storage(self, model, point):
        if self.resources is not None:
            self._probe(self.resources.with_model, model, point)

    @contextmanager
    def stage(self, name: str, *, device_work: bool = False):
        observed = self.resources is not None and self.resources.first_stage(self.phase, name)
        if observed:
            self.capture_memory(name, "before")
        failure = None
        try:
            with self._span(name, device_work=device_work):
                yield
        except BaseException as error:
            failure = error
            raise
        finally:
            if observed:
                try:
                    self.capture_memory(name, "after")
                except BaseException as probe_error:
                    if failure is None:
                        raise
                    failure.add_note(f"could not read memory after {name}: {probe_error}")

    @contextmanager
    def _span(self, name: str, *, device_work: bool = False):
        if not self.measuring and name != "memory_probe":
            yield
            return
        timer = self.device_clock if device_work else self.clock
        start = timer()
        self._stack.append(0)
        failure = None
        try:
            with stage_annotation(name):
                yield
        except BaseException as operation_error:
            failure = operation_error
            raise
        finally:
            children = self._stack.pop()
            try:
                elapsed = timer() - start
            except BaseException as timer_error:
                if failure is None:
                    raise
                failure.add_note(f"could not close profiling span {name}: {timer_error}")
            else:
                if self._stack:
                    self._stack[-1] += elapsed
                if name == "memory_probe":
                    self._probe_calls += 1
                    self._probe_ns += elapsed
                else:
                    entry = self._samples.setdefault(name, _Samples())
                    entry.durations.append(elapsed)
                    entry.exclusive += elapsed - children

    def finish(self, now=None):
        if self.phase is None:
            return
        if self._stack:
            raise RuntimeError("cannot close a profiling window with active spans")
        if self.resources is not None:
            self._probe(self.resources.end_phase, self.phase)
        duration = (self.clock() if now is None else now) - self._start
        counts = {key: self.counts[key] - self._initial[key] for key in COUNTERS}
        stages = {}
        for name in STAGES:
            if name == "memory_probe" and self._probe_calls:
                stages[name] = dict(status="measured", calls=self._probe_calls, total_ns=self._probe_ns,
                                    exclusive_ns=self._probe_ns, mean_ns=self._probe_ns / self._probe_calls,
                                    p50_ns=None, p95_ns=None)
            elif name in self._samples:
                stages[name] = self._samples[name].summary()
            else:
                if name in INACTIVE or (name == "host_to_device" and self.device == "cpu"):
                    status = "not_applicable"
                else:
                    status = "not_called" if self.measuring else "not_measured"
                stages[name] = dict(status=status, calls=0, total_ns=0, exclusive_ns=0, mean_ns=None,
                                    p50_ns=None, p95_ns=None)
        self.phases[self.phase] = dict(
            wall_ns=duration, rollouts=self._rollouts, start_counts=self._initial,
            end_counts=self.counts.copy(), counts=counts,
            rates={f"{key}_per_second": count * 1e9 / duration if duration and self.phase == "steady_state"
                   else None for key, count in counts.items()},
            unattributed_ns=duration - sum(stage["exclusive_ns"] for stage in stages.values()),
            stages=stages,
        )
        self.phases[self.phase]["rates"]["sampled_valid_learning_positions_per_second"] = None
        if self.counter_lanes is not None and self.phase in ("collection_warmup", "profiling_warmup", "steady_state",
                                                              "unmeasured_training"):
            def snapshot(raw, frames):
                return dense_snapshot(decisions=raw["real_agent_decisions"], lanes=self.counter_lanes,
                                      vector_steps=raw["vector_steps"], frames=frames,
                                      updates=raw["optimizer_updates"], transitions=raw["sampled_transitions"])

            # The same boundaries and clock are used by the timing and counter receipts.
            window = counter_window(snapshot(self._initial, self._initial_frames),
                                    snapshot(self.counts, self.counter_frames.read()), duration,
                                    status="partial" if self._cycle_open else "completed")
            self.phases[self.phase]["counter_window"] = window
            if self.phase == "steady_state":
                self.phases[self.phase]["rates"].update(window["rates"])
        self.phase = None

    def write(self, run, status: str):
        self.finish()
        measured = self.phases.get("steady_state", {}).get("rollouts", 0)
        path = run.path / "profile.json"
        receipt = {
            "schema_version": 1, "run_id": run.data["run_id"], "source": run.data.get("source"),
            "runtime": run.data.get("runtime"), "config": run.data["config"], "status": status,
            "device": self.device, "requested": {"warmup_rollouts": self.options.warmup_rollouts,
                                                "rollouts": self.options.rollouts}, "measured_rollouts": measured,
            "coverage": ("complete" if measured == self.options.rollouts
                         else "shortened" if measured else "empty"),
            "timing": {"clock": "perf_counter_ns", "percentiles": "nearest_rank",
                       "device_sync": self.device == "cuda", "evaluation_included": False},
            "phases": self.phases,
        }
        if self.resources is not None:
            receipt["resources"] = self.resources.report()
        if "counters" in run.data["training"]:
            receipt["counters"] = run.data["training"]["counters"]
        if "recovery_checkpoints" in run.data["training"]:
            receipt["recovery_checkpoint_io"] = run.data["training"]["recovery_checkpoints"]
        if self.options.operators:
            interval = self._operator_interval or dict(status="not_measured", reason="no_eligible_steady_cycle")
            recorded = self._operator_recorder is not None and self._operator_recorder.profiler is not None
            trace = self._operator_recorder.report() if recorded else None
            artifact = dict(schema_version=1, run_id=receipt["run_id"], source=receipt["source"],
                            config=receipt["config"], interval=interval, trace=trace)
            receipt["operators"] = write_operators(run.path / "operators.json", artifact, [trace] if trace else [])
            receipt["operators"]["status"] = interval["status"]
            receipt["timing"]["operator_instrumented"] = bool(
                self._operator_recorder is not None and self._operator_recorder.started_trace
            )
        atomic_json(path, receipt, replace=False)
        run.phase("training", profile={"path": path.name, "status": status, "sha256": digest(path)})


@contextmanager
def instrument_dqn(model: dqn.DQN, profile: StageProfiler, *, checkpoint_boundary=None):
    """Wrap pinned call sites without copying SB3's train or collect loops."""
    if not _SB3_INSTRUMENTATION.acquire(blocking=False):
        raise RuntimeError("only one SB3 training profiler can be installed per process")
    try:
        with ExitStack() as patches:
            complete_cycle = _install(model, profile, patches, checkpoint_boundary)
            try:
                yield
                complete_cycle()
                if checkpoint_boundary is not None:
                    checkpoint_boundary()
                profile.finish()
            except BaseException as error:
                try:
                    profile.close_operator_interval(error)
                except BaseException as close_error:
                    error.add_note(f"could not close operator profile: {close_error}")
                raise
    finally:
        _SB3_INSTRUMENTATION.release()


def _install(model, profile, patches, checkpoint_boundary):
    role = ContextVar("sb3_profiling_role", default=None)
    device = torch.device(model.device)
    if profile.resources is not None:
        profile.resources.bind_model_device(model)
        device = profile.resources.backend.device
    profile.device = device.type
    if profile.options.operators:
        freq = model.train_freq.frequency
        updates = model.gradient_steps if model.gradient_steps >= 0 else freq * model.n_envs
        if model.n_envs != 1 or not 1 <= freq <= 4 or updates != 1 or not 1 <= model.batch_size <= 32:
            raise ValueError("operator tracing requires one lane, up to four vector steps, one update and batch at most 32")
        profile._operator_device = device
    profile.device_clock = stage_timer(device, clock=profile.clock)
    pending = None

    def bind(obj, name, wrapper):
        original = getattr(obj, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            return wrapper(original, args, kwargs)

        patches.enter_context(patch.object(obj, name, wrapped))

    def timed(obj, name, stage, *, device=False, only_role=None, count=None, after=None):
        def call(fn, args, kwargs):
            if only_role is not None and role.get() != only_role:
                return fn(*args, **kwargs)
            stage_name = stage() if callable(stage) else stage
            timing = (profile.stage(stage_name, device_work=device)
                      if profile.measuring and stage_name is not None else nullcontext())
            with timing:
                result = fn(*args, **kwargs)
                # Record completed work even if a closing timer or probe raises.
                if count is not None:
                    count(result)
            if after is not None:
                after(result)
            return result
        bind(obj, name, call)

    def in_role(name, *, stage=None):
        def call(fn, args, kwargs):
            token = role.set(name)
            try:
                if stage is None or not profile.measuring:
                    return fn(*args, **kwargs)
                with profile.stage(stage):
                    return fn(*args, **kwargs)
            finally:
                role.reset(token)
        return call

    def setup(fn, args, kwargs):
        result = fn(*args, **kwargs)
        timed(model.logger, "record", "logging")
        timed(model.logger, "dump", "logging")
        return result

    def complete_cycle():
        nonlocal pending
        if pending is not None:
            profile.end_rollout(pending)
            pending = None

    def rollout(fn, args, kwargs):
        nonlocal pending
        complete_cycle()
        if checkpoint_boundary is not None:
            checkpoint_boundary()
        # Reference SB3 uses step-frequency rollouts without early-stop callbacks.
        env, frequency = args[0], kwargs["train_freq"]
        update = (model.gradient_steps != 0
                  and model.num_timesteps + frequency.frequency * env.num_envs > model.learning_starts)
        profile.begin_rollout(update)
        result = fn(*args, **kwargs)
        if result.continue_training:
            pending = update
        return result

    def increment(key, n=1):
        profile.counts[key] += n

    def step_done(_):
        increment("vector_steps")
        increment("real_agent_decisions", model.env.num_envs)

    def sample_done(batch):
        increment("sampled_transitions", int(batch.actions.shape[0]))

    def observe_batch(batch):
        if profile.resources is not None and profile.phase in WINDOWS:
            profile._probe(profile.resources.observe_batch, batch)

    bind(model, "_setup_learn", setup)
    bind(model, "collect_rollouts", rollout)
    bind(model, "_sample_action", in_role("actor"))
    bind(model, "_on_step", in_role("on_step"))
    bind(model, "train", in_role("learner", stage="learner_update"))
    timed(model.env, "step", "environment_step", count=step_done)
    timed(model.policy, "obs_to_tensor", "actor_preprocess", device=True, only_role="actor")
    timed(model.replay_buffer, "sample", "replay_sample", count=sample_done, after=observe_batch)
    transfer = "host_to_device" if profile.device == "cuda" else "replay_to_tensor"
    timed(model.replay_buffer, "to_torch", transfer, device=True)
    timed(model.policy.optimizer, "step", "optimizer_step", device=True,
          count=lambda _: increment("optimizer_updates"))
    for component, stage in (("features_extractor", "encoder"), ("q_net", "value_head")):
        timed(getattr(model.q_net, component), "forward",
              lambda s=stage: f"actor_{s}" if role.get() == "actor"
              else f"learner_{s}_online" if role.get() == "learner" else None, device=True)
        timed(getattr(model.q_net_target, component), "forward", f"learner_{stage}_target",
              device=True, only_role="learner")
    # These functions are called directly by pinned SB3, bypassing instance
    # dispatch. Context guards delegate unrelated calls without timing them.
    timed(policies, "preprocess_obs", "actor_preprocess", device=True, only_role="actor")
    timed(dqn.F, "smooth_l1_loss", "td_loss", device=True, only_role="learner")
    timed(torch.Tensor, "backward", "backward", device=True, only_role="learner")
    timed(dqn, "polyak_update", "target_update", device=True, only_role="on_step")
    return complete_cycle
