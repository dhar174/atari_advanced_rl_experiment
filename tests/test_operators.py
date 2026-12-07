from types import SimpleNamespace
from contextvars import ContextVar
import json
from threading import Lock

import pytest
import torch

from atari_rl.operators import OperatorRecorder, _safe_name, classify_dispatch, write_operators
from atari_rl.vision import SimpleAttentionBlock


def dispatch_event(name):
    return SimpleNamespace(name=name, kernels=[])


@pytest.mark.parametrize(('name', 'label'), [
    ('aten::_native_multi_head_attention', 'native_mha'),
    ('aten::_scaled_dot_product_attention_math', 'sdpa_math'),
    ('aten::_scaled_dot_product_flash_attention_for_cpu', 'sdpa_cpu_flash'),
    ('aten::_scaled_dot_product_flash_attention', 'sdpa_flash_operator'),
    ('aten::_scaled_dot_product_efficient_attention', 'sdpa_efficient_operator'),
    ('aten::_scaled_dot_product_cudnn_attention', 'sdpa_cudnn_operator'),
    ('aten::scaled_dot_product_attention', 'sdpa_backend_unobserved'),
    ('aten::add', 'unobserved'),
])
def test_classifier_reports_only_observed_operator(name, label):
    assert classify_dispatch([dispatch_event(name)]) == label


def test_real_cpu_attention_trace_records_one_scope_and_no_device_times():
    block = SimpleAttentionBlock(8, 2, 16).eval()
    with torch.inference_mode(), OperatorRecorder(torch.device('cpu')) as recorder:
        out = block(torch.zeros(1, 7, 8))
    result = recorder.report()
    assert out.shape == (1, 7, 8)
    assert result['runtime']['torch_version'] == torch.__version__
    assert result['runtime']['device'] == 'cpu'
    assert result['top_self_cpu']
    assert result['top_self_device'] is None
    assert len(result['attention']) == 1
    assert result['attention'][0]['call']['need_weights'] is False
    assert result['attention'][0]['self_attention_dispatch'] != 'unobserved'
    assert len(result['events']) <= 1000


def test_operator_trace_closes_after_failure_and_does_not_change_backend_flags():
    baseline = (torch.are_deterministic_algorithms_enabled(), torch.backends.mha.get_fastpath_enabled())
    with pytest.raises(RuntimeError, match='original workload failure'):
        with OperatorRecorder('cpu'):
            torch.ones(5).sum()
            raise RuntimeError('original workload failure')
    with OperatorRecorder('cpu') as recorder:
        torch.ones(5).sum()
    assert recorder.report()['top_self_cpu']
    assert baseline == (torch.are_deterministic_algorithms_enabled(), torch.backends.mha.get_fastpath_enabled())


def test_cpu_receipt_records_sdp_flags_that_affect_actual_dispatch():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    block = SimpleAttentionBlock(8, 2, 16, attention_dropout=0).train()
    baseline = torch.backends.cuda.flash_sdp_enabled()
    with sdpa_kernel(SDPBackend.MATH), OperatorRecorder('cpu') as recorder:
        block(torch.zeros(1, 7, 8))
    result = recorder.report()
    assert result['runtime']['backend_flags']['math_sdp_enabled'] is True
    assert result['runtime']['backend_flags']['flash_sdp_enabled'] is False
    assert result['attention'][0]['self_attention_dispatch'] == 'sdpa_math'
    assert torch.backends.cuda.flash_sdp_enabled() is baseline


@pytest.mark.parametrize('when', ['start', 'stop', 'stop_with_workload_error'])
def test_native_profiler_is_closed_when_timer_raises(monkeypatch, when):
    from atari_rl import operators

    class FakeKineto:
        entered = closed = False

        def __enter__(self):
            self.entered = True

        def __exit__(self, *_):
            self.closed = True

    fake = FakeKineto()
    lock = Lock()
    active = ContextVar('test_trace', default=None)
    mock_ticks = iter([True] if when == 'start' else [False, True])

    def clock():
        if next(mock_ticks):
            raise KeyboardInterrupt('test timer interrupted')
        return 1

    monkeypatch.setattr(operators, '_KINETO_LOCK', lock)
    monkeypatch.setattr(operators, '_ACTIVE', active)
    monkeypatch.setattr(operators, 'perf_counter_ns', clock)
    monkeypatch.setattr(torch.profiler, 'profile', lambda **_: fake)
    expected = RuntimeError if when == 'stop_with_workload_error' else KeyboardInterrupt
    with pytest.raises(expected) as error:
        with OperatorRecorder('cpu') as recorder:
            if when == 'stop_with_workload_error':
                raise RuntimeError('original workload error')
    if when == 'stop_with_workload_error':
        assert str(error.value) == 'original workload error'
        assert any('test timer interrupted' in note for note in error.value.__notes__)
        assert not recorder.active
    assert fake.entered and fake.closed and not lock.locked() and active.get() is None


def test_shortened_kernel_labels_remain_distinct():
    front = 'cuda::kernel<' + 'abcdefghijklmnop' * 25
    left, right = _safe_name(front + 'float>'), _safe_name(front + 'double>')
    assert left != right and len(left) <= 256 and len(right) <= 256


def test_failure_after_native_start_cleans_up_owned_kineto(monkeypatch):
    original = torch.profiler.profile.add_metadata_json
    owners = []

    def interrupt(self, key, value):
        if key == 'profile_memory':
            owners.append(self)
            raise RuntimeError('test native metadata failure')
        return original(self, key, value)

    monkeypatch.setattr(torch.profiler.profile, 'add_metadata_json', interrupt)
    try:
        with pytest.raises(RuntimeError, match='test native metadata failure'):
            with OperatorRecorder('cpu') as recorder:
                pytest.fail('operator trace should not have reached the workload')
        assert owners and not torch.autograd._profiler_enabled()
    finally:
        if owners and torch.autograd._profiler_enabled():
            owners[-1].__exit__(None, None, None)


def test_operator_recorder_does_not_stop_external_profiler():
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as external:
        with pytest.raises(RuntimeError, match='external PyTorch profiler'):
            with OperatorRecorder('cpu'):
                pytest.fail('a second profiler should not start')
        assert torch.autograd._profiler_enabled()
        torch.ones(3).sum()
    assert any(row.name == 'aten::sum' for row in external.events())


def test_serialized_byte_cap_preserves_dispatch_and_trims_events(tmp_path, monkeypatch):
    monkeypatch.setattr('atari_rl.operators.MAX_JSON_BYTES', 1040)
    report = dict(attention=[{'observed': 'aten::_native_multi_head_attention'}],
                  events=[{'operator': f'aten::sum_{i}', 'duration_us': 25} for i in range(100)])
    path = tmp_path / 'operators.json'
    write_operators(path, {'trace': report}, [report])
    actual = json.loads(path.read_text())['trace']
    assert actual['attention'] == report['attention'] and actual['events_truncated']
    assert path.stat().st_size <= 1040 and len(actual['events']) < 100


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA operator activity')
def test_cuda_operator_trace_only_claims_observed_events():
    device = torch.device('cuda:0')
    block = SimpleAttentionBlock(8, 2, 16).to(device).eval()
    with torch.inference_mode(), OperatorRecorder(device) as recorder:
        block(torch.zeros(1, 7, 8, device=device))
    outcome = recorder.report()
    assert outcome['runtime']['gpu']['name']
    if outcome['runtime']['device_timing_status'] == 'observed':
        assert outcome['top_self_device']
    else:
        assert not outcome['top_self_device']


def test_partially_started_native_trace_stops_after_close_also_fails(monkeypatch):
    from atari_rl import operators

    native = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
    original = ValueError("native start failed after activation")

    class BrokenEntryAndClose:
        def __enter__(self):
            native.__enter__()
            raise original

        def __exit__(self, *_):
            raise OSError("native close failed before stopping")

        def stop(self):
            native.stop()

    recorder = OperatorRecorder("cpu")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(torch.profiler, "profile", lambda **_: BrokenEntryAndClose())
            with pytest.raises(ValueError) as caught:
                with recorder:
                    pytest.fail("workload should not start")
        assert caught.value is original
        assert any("native close failed before stopping" in note for note in original.__notes__)
        assert recorder.started_trace and not recorder.active and recorder.profiler is None
        assert operators._ACTIVE.get() is None and not operators._KINETO_LOCK.locked()
        assert not torch.autograd._profiler_enabled()

        with OperatorRecorder("cpu") as next_recorder:
            torch.arange(3).add(1)
        assert next_recorder.report()["top_self_cpu"]
    finally:
        if torch.autograd._profiler_enabled():
            native.stop()
