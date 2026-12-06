"""Opt-in PyTorch operator traces with scoped, observed attention dispatch."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from contextvars import ContextVar
from hashlib import sha256
import json
from threading import Lock
from time import perf_counter_ns

import torch

from .artifacts import atomic_json, digest, preserve_primary_error


MAX_JSON_BYTES = 2 * 1024 ** 2
MAX_EVENTS = 1000
MAX_ATTENTION_CALLS = 128
TOP_OPERATORS = 30
_STAGE = 'atari.stage.'
_ATTENTION = 'atari.attention.'
_ACTIVE = ContextVar('atari_operator_recorder', default=None)
_KINETO_LOCK = Lock()

_BACKENDS = {
    'aten::_native_multi_head_attention': 'native_mha',
    'aten::_scaled_dot_product_attention_math': 'sdpa_math',
    'aten::_scaled_dot_product_flash_attention_for_cpu': 'sdpa_cpu_flash',
    'aten::_scaled_dot_product_flash_attention': 'sdpa_flash_operator',
    'aten::_scaled_dot_product_efficient_attention': 'sdpa_efficient_operator',
    'aten::_scaled_dot_product_cudnn_attention': 'sdpa_cudnn_operator',
    'aten::_scaled_dot_product_fused_attention_overrideable': 'sdpa_overrideable_operator',
}
_PUBLIC_SDPA = 'aten::scaled_dot_product_attention'
_PRODUCTS = {'aten::bmm', 'aten::baddbmm', 'aten::matmul'}
_SOFTMAX = {'aten::softmax', 'aten::_softmax', 'aten::_safe_softmax'}


def classify_dispatch(events):
    names = {e.name for e in events}
    labels = {_BACKENDS[name] for name in names & _BACKENDS.keys()}
    if len(labels) > 1:
        return 'multiple_observed_paths'
    if labels:
        return next(iter(labels))
    if _PUBLIC_SDPA in names:
        return 'sdpa_backend_unobserved'
    if names & _PRODUCTS and names & _SOFTMAX:
        return 'observed_matmul_softmax'
    return 'unobserved'


def _runtime(device, cuda_activity):
    torch_cuda = torch.version.cuda
    driver_device = device.type == 'cuda' and torch.cuda.is_available()
    cuda = (dict(name=torch.cuda.get_device_name(device),
                 compute_capability=torch.cuda.get_device_capability(device),
                 device_index=device.index) if driver_device else None)
    return dict(
        torch_version=str(torch.__version__), device=str(device), torch_cuda_version=torch_cuda, gpu=cuda,
        device_timing_status=('enabled' if cuda_activity else
                              'unavailable' if device.type == 'cuda' else 'not_applicable_on_cpu'),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        num_threads=torch.get_num_threads(), float32_matmul_precision=torch.get_float32_matmul_precision(),
        backend_flags=dict(mha_fastpath_enabled=torch.backends.mha.get_fastpath_enabled(),
                           mkldnn_enabled=torch.backends.mkldnn.enabled,
                           # These policy flags can affect SDPA on CPU too.
                           flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
                           efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
                           math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
                           cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
                           cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32 if torch_cuda else None,
                           cudnn_enabled=torch.backends.cudnn.enabled if torch_cuda else None,
                           cudnn_version=torch.backends.cudnn.version() if torch_cuda else None,
                           cudnn_allow_tf32=torch.backends.cudnn.allow_tf32 if torch_cuda else None,
                           cudnn_deterministic=torch.backends.cudnn.deterministic if torch_cuda else None,
                           cudnn_benchmark=torch.backends.cudnn.benchmark if torch_cuda else None),
    )


def _safe_name(name):
    return name if len(name) <= 256 else name[:238] + '…#' + sha256(name.encode()).hexdigest()[:16]


def _ancestor(event, prefix):
    parent = event.cpu_parent
    while parent is not None:
        if parent.name.startswith(prefix):
            return parent.name
        parent = parent.cpu_parent
    return None


def _top(rows, key, *, allocations=False):
    available = [row for row in rows.values() if (row[key] != 0 if allocations else row[key] > 0)]
    return sorted(available, key=lambda row: (-abs(row[key]), row['operator']))[:TOP_OPERATORS]


class OperatorRecorder:
    """One bounded workload interval. No backend flags or model state are changed."""

    def __init__(self, device, *, compile_enabled=None, max_events=MAX_EVENTS):
        self.device = torch.device(device)
        if type(max_events) is not int or not 0 <= max_events <= MAX_EVENTS:
            raise ValueError('invalid saved operator event limit')
        self.max_events = max_events
        self.compile_enabled = compile_enabled
        self.calls = []
        self.attention_calls_seen = 0
        self.profiler = None
        self.token = None
        self.active = False
        self.started_trace = False

    def __enter__(self):
        if _ACTIVE.get() is not None or self.profiler is not None:
            raise RuntimeError('operator traces cannot be reused or nested')
        if not _KINETO_LOCK.acquire(blocking=False):
            raise RuntimeError('another operator recorder owns the process profiler')
        try:
            return self._start()
        except BaseException:
            _KINETO_LOCK.release()
            raise

    def _start(self):
        # PyTorch 2.5.1 exposes this native state probe. Never nest into or
        # tear down a trace we did not start.
        if torch.autograd._profiler_enabled():
            raise RuntimeError('an external PyTorch profiler is already active')
        supported = torch.profiler.supported_activities()
        cpu, cuda = torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
        if cpu not in supported:
            raise RuntimeError('this PyTorch runtime does not expose CPU operator activity')
        self.cuda_activity = self.device.type == 'cuda' and cuda in supported
        self.runtime = _runtime(self.device, self.cuda_activity)
        self.runtime['compile'] = dict(enabled=self.compile_enabled, backend=None)
        self.profiler = torch.profiler.profile(
            activities=[cpu, cuda] if self.cuda_activity else [cpu], record_shapes=False, profile_memory=True,
        )
        native_started = False
        try:
            self.profiler.__enter__()
            native_started = True
            self.started_trace = True
            self.started = perf_counter_ns()
            self.token = _ACTIVE.set(self)
            self.active = True
        except BaseException as error:
            try:
                with preserve_primary_error('finish partially started operator profiler', error):
                    # Native entry can activate Kineto before writing metadata.
                    if native_started or torch.autograd._profiler_enabled():
                        self.started_trace = True
                        for action, failure in self._close_owned_trace(type(error), error, error.__traceback__):
                            error.add_note(f'could not {action}: {failure}')
            finally:
                if self.token is not None:
                    _ACTIVE.reset(self.token)
                self.profiler = None
                self.active = False
            raise
        return self

    def _close_owned_trace(self, exc_type, error, tb):
        failures = []
        try:
            self.profiler.__exit__(exc_type, error, tb)
        except BaseException as close_error:
            failures.append(('close native operator profile', close_error))
            # A native close may fail before it stops. Retry only this owned trace.
            try:
                if torch.autograd._profiler_enabled():
                    self.profiler.stop()
            except BaseException as stop_error:
                failures.append(('stop native operator profile after close failed', stop_error))
            finally:
                self.profiler = None
        return failures

    def __exit__(self, exc_type, error, tb):
        failures = []
        try:
            try:
                self.wall_ns = perf_counter_ns() - self.started
            except BaseException as clock_error:
                self.wall_ns = None
                failures.append(('read closing operator clock', clock_error))
            failures.extend(self._close_owned_trace(exc_type, error, tb))
        finally:
            try:
                _ACTIVE.reset(self.token)
            finally:
                self.active = False
                _KINETO_LOCK.release()
        if failures:
            first = failures[0][1] if error is None else error
            for action, failure in failures:
                if failure is not first:
                    first.add_note(f'could not {action}: {failure}')
            if error is None:
                raise first

    def attention(self, scale, mha, query, mask, need_weights, average):
        index = self.attention_calls_seen
        self.attention_calls_seen += 1
        if len(self.calls) >= MAX_ATTENTION_CALLS:
            return nullcontext()
        tag = f'{_ATTENTION}{scale}.{index}'
        device_type = query.device.type
        self.calls.append((tag, dict(
            scale=scale, call_index=index, input_shape=list(query.shape), dtype=str(query.dtype),
            device=str(query.device), num_heads=mha.num_heads, training=mha.training,
            configured_dropout=float(mha.dropout), effective_dropout=float(mha.dropout) if mha.training else 0.0,
            padding_mask_dtype=str(mask.dtype) if mask is not None else None,
            padding_mask_shape=list(mask.shape) if mask is not None else None,
            need_weights=need_weights, average_attn_weights=average if need_weights else None,
            grad_enabled=torch.is_grad_enabled(), inference_mode=torch.is_inference_mode_enabled(),
            autocast_enabled=torch.is_autocast_enabled(device_type),
            autocast_dtype=str(torch.get_autocast_dtype(device_type)),
        )))
        return torch.profiler.record_function(tag)

    def report(self):
        if self.active or self.profiler is None:
            raise RuntimeError('operator report requires a finished trace')
        events = self.profiler.events()
        attention_events = defaultdict(list)
        attention_roots = {}
        rows = defaultdict(lambda: dict(calls=0, self_cpu_us=0.0, self_device_us=0.0,
                                        self_cpu_net_bytes=0, self_device_net_bytes=0))
        excerpt, fallback = [], []
        for event in events:
            name = event.name
            if name.startswith(_ATTENTION):
                attention_roots[name] = event
                continue
            if name.startswith(_STAGE):
                continue
            attention = _ancestor(event, _ATTENTION)
            stage = _ancestor(event, _STAGE)
            if attention:
                attention_events[attention].append(event)
            device_event = event.device_type.name != 'CPU'
            if not device_event and name != '[memory]' and ':' not in name:
                continue
            short_name = _safe_name(name)
            row = rows[(name, device_event)]
            row['operator'] = short_name
            row['calls'] += 1
            if device_event:
                row['self_device_us'] += event.self_device_time_total
            else:
                row['self_cpu_us'] += event.self_cpu_time_total
                row['self_cpu_net_bytes'] += event.self_cpu_memory_usage
                # Kineto attributes device allocations to the calling CPU ops.
                if self.cuda_activity:
                    row['self_device_net_bytes'] += event.self_device_memory_usage
            if len(excerpt) < self.max_events and attention and name in (*_BACKENDS, _PUBLIC_SDPA):
                target = excerpt
            elif len(fallback) < self.max_events:
                target = fallback
            else:
                continue
            target.append(dict(operator=short_name, stage=stage, attention_scope=attention,
                               device_type=event.device_type.name, start_us=event.time_range.start,
                               self_cpu_us=event.self_cpu_time_total, self_device_us=event.self_device_time_total))
        cpu_rows = {key: row for key, row in rows.items() if not key[1]}
        device_rows = {key: row for key, row in rows.items() if key[1]}
        device_ranks = _top(device_rows, 'self_device_us') if self.cuda_activity else None
        if self.cuda_activity:
            self.runtime['device_timing_status'] = 'observed' if device_ranks else 'no_events_observed'
        attention = []
        for tag, call in self.calls:
            descendants = attention_events[tag]
            root = attention_roots.get(tag)
            observed = Counter(evt.name for evt in descendants
                               if evt.name in (*_BACKENDS, _PUBLIC_SDPA, *_PRODUCTS, *_SOFTMAX))
            kernels = Counter(kernel.name for evt in descendants for kernel in evt.kernels)
            attention.append(dict(
                call=call, scope=tag, stage=_ancestor(root, _STAGE) if root is not None else None,
                self_attention_dispatch=classify_dispatch(descendants), observed_operators=dict(observed),
                linked_device_kernels={_safe_name(name): n for name, n in kernels.most_common(10)}
                if self.cuda_activity else None,
                inclusive_cpu_us=root.cpu_time_total if root is not None else None,
                cpu_net_bytes=root.cpu_memory_usage if root is not None else None,
                device_net_bytes=root.device_memory_usage if root is not None and self.cuda_activity else None,
            ))
        saved = (excerpt + fallback)[:self.max_events]
        return dict(
            runtime=self.runtime, wall_ns=self.wall_ns, top_self_cpu=_top(cpu_rows, 'self_cpu_us'),
            top_self_device=device_ranks,
            top_abs_self_cpu_net_bytes=_top(cpu_rows, 'self_cpu_net_bytes', allocations=True),
            top_abs_self_device_net_bytes=_top(cpu_rows, 'self_device_net_bytes', allocations=True)
            if self.cuda_activity else None,
            attention=attention, attention_calls_seen=self.attention_calls_seen,
            attention_truncated=len(attention) < self.attention_calls_seen,
            events=saved, trace_event_count=len(events), events_truncated=len(saved) < len(events),
        )


def stage_annotation(name):
    return torch.profiler.record_function(_STAGE + name) if _ACTIVE.get() is not None else nullcontext()


def attention_annotation(scale, mha, query, mask, need_weights, average):
    recorder = _ACTIVE.get()
    if recorder is None:
        return nullcontext()
    return recorder.attention(scale, mha, query, mask, need_weights, average)


def write_operators(path, receipt, reports):
    """Keep evidence and summaries first, trim event excerpts before committing."""
    reports = tuple(reports)
    while len((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()) > MAX_JSON_BYTES:
        targets = [report for report in reports if report['events']]
        if not targets:
            raise RuntimeError('operator receipt metadata exceeds its permitted size')
        for report in targets:
            del report['events'][len(report['events']) // 2:]
            report['events_truncated'] = True
    atomic_json(path, receipt, replace=False)
    return dict(path=path.name, sha256=digest(path))
