from types import SimpleNamespace
import json

import pytest
import torch

from atari_rl.operators import OperatorRecorder, classify_dispatch, write_operators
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
