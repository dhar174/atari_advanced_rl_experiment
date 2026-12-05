from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from atari_rl.vision import MultiScaleAttentionBlock, SimpleAttentionBlock


def test_legacy_attention_has_a_head_axis_and_retains_only_latest(tmp_path):
    block = SimpleAttentionBlock(8, 1, 16, record_attention=True).eval()
    with torch.inference_mode():
        block(torch.ones(2, 5, 8))
        block(torch.zeros(2, 5, 8))
    assert [m.shape for m in block.attention_maps] == [(2, 1, 5, 5)]
    output = tmp_path / 'legacy.png'
    block.visualize_attention(output)
    assert output.read_bytes().startswith(b'\x89PNG')
    assert len(block.pop_attention_maps()) == 1
    assert block.attention_maps == []


@pytest.mark.parametrize('heads,shape', [('averaged', (6, 6)), ((1,), (1, 6, 6))])
def test_scoped_attention_has_explicit_layout_and_batch_time(heads, shape):
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16).eval()
    x = torch.randn(6, 6, 8)
    with torch.inference_mode():
        baseline = block(x)
        with capture_attention({'small': block}, heads=heads, sample=(1, 2)) as capture:
            actual = block(x, grid=(2, 3), batch_time=(2, 3))
    torch.testing.assert_close(actual, baseline)
    item, = capture.maps
    assert item.weights.shape == shape
    assert item.grid == (2, 3) and item.sample == (1, 2)
    assert item.averaged_heads is (heads == 'averaged')
    assert block.attention_maps == []


@pytest.mark.parametrize('budget,fail', [(1, False), (10_000, True)])
def test_scope_limits_weight_requests_and_restores_after_errors(monkeypatch, budget, fail):
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16).eval()
    x = torch.randn(1, 5, 8)
    original = block.mha.forward
    calls = []

    def forward(*args, **kwargs):
        calls.append(kwargs['need_weights'])
        if fail and kwargs['need_weights']:
            raise RuntimeError('test capture failure')
        return original(*args, **kwargs)

    monkeypatch.setattr(block.mha, 'forward', forward)
    with pytest.raises(RuntimeError, match='test capture failure') if fail else nullcontext():
        with capture_attention({'small': block}, heads='all', max_weight_bytes=budget) as capture:
            block(x)
    block(x)
    assert calls == [fail, False]
    assert capture.maps == []
    if not fail:
        assert capture.skipped == {'small': 'weight_budget_exceeded'}


def test_evaluation_observations_do_not_change_trajectory():
    import numpy as np
    from atari_rl.evaluation import collect_episodes

    class Env:
        def reset(self, **_):
            self.obs = np.zeros((1, 2, 2), dtype=np.uint8)
            return self.obs, {}

        def step(self, action):
            self.obs += action
            return self.obs, 1.0, self.obs.max() == 2, False, {}

    class Policy:
        def predict(self, obs, **_):
            return np.ones(1, dtype=int), None

    seen = {}
    options = dict(episodes=2, seed=7, deterministic=True)
    expected = collect_episodes(Env(), Policy(), **options)
    actual = collect_episodes(Env(), Policy(), **options, observe=lambda e, s, obs: seen.update({(e, s): obs.copy()}))
    assert actual == expected
    assert seen.keys() == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert [int(obs.max()) for obs in seen.values()] == [0, 1, 0, 1]


def test_index_identifies_different_scale_grids_and_unreached_observations(tmp_path):
    import numpy as np
    from atari_rl.artifacts import digest
    from atari_rl.attention_diagnostics import EvaluationAttention

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scales = MultiScaleAttentionBlock(8, 2, 16)
            self.features_extractor = SimpleNamespace(cnn=SimpleNamespace(attention_block=self.scales))

        def forward(self, _):
            return self.scales(*(torch.zeros(1, n, 8) for n in (6, 4, 2)), grids=((2, 3), (2, 2), (1, 2)))

    model = SimpleNamespace(q_net=Network(), policy=SimpleNamespace(obs_to_tensor=lambda x: (x,)))
    model.q_net.scales.attn_small.eval()
    capture = EvaluationAttention(tmp_path / 'maps', [(0, 0), (0, 8)], 'all', (0, 1))
    capture.observe(0, 0, np.zeros((1, 4, 84, 84), dtype=np.uint8))
    receipt = capture.write(model, capture.branches(model), tmp_path / 'eval.json', {'run_id': 'pinned'})
    index = tmp_path / receipt['path']
    assert receipt['sha256'] == digest(index)
    data = json.loads(index.read_text())
    assert data['run_id'] == 'pinned'
    actual, missing = data['samples']
    assert missing == {'episode': 0, 'step': 8, 'status': 'not_reached'}
    assert actual['status'] == 'captured'
    assert [(m['scale'], m['grid'], m['returned_shape']) for m in actual['maps']] == [
        ('small', [2, 3], [1, 2, 6, 6]), ('medium', [2, 2], [1, 2, 4, 4]), ('large', [1, 2], [1, 2, 2, 2]),
    ]
    assert all(digest(index.parent / m['path']) == m['sha256'] for m in actual['maps'])
    assert model.q_net.training and not model.q_net.scales.attn_small.training


def test_capture_frequency_and_retention_do_not_request_extra_weights(monkeypatch):
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16).eval()
    original = block.mha.forward
    wanted = []

    def forward(*args, **kwargs):
        wanted.append(kwargs['need_weights'])
        return original(*args, **kwargs)

    monkeypatch.setattr(block.mha, 'forward', forward)
    with capture_attention({'small': block}, every=2, max_samples=2) as capture:
        for _ in range(6):
            block(torch.zeros(1, 4, 8))
    assert wanted == [True, False, True, False, False, False]
    assert len(capture.maps) == 2
    with capture_attention({'small': block}, max_retained_bytes=63) as capture:
        block(torch.zeros(1, 4, 8))
    assert capture.skipped == {'small': 'retention_budget_exceeded'}
    assert wanted[-1] is False
