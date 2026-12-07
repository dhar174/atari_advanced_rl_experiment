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
    svg = tmp_path / 'legacy.svg'
    block.visualize_attention(svg)
    assert b'<svg' in svg.read_bytes()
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


@pytest.mark.parametrize('dispatch', [False, True])
def test_index_identifies_different_scale_grids_and_unreached_observations(tmp_path, dispatch):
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

    model = SimpleNamespace(q_net=Network(), policy=SimpleNamespace(obs_to_tensor=lambda x: (torch.from_numpy(x),)))
    model.q_net.scales.attn_small.eval()
    selected = [(0, 0)] if dispatch else [(0, 0), (0, 8)]
    capture = EvaluationAttention(tmp_path / 'maps', selected, 'all', (0, 1), dispatch=dispatch)
    capture.observe(0, 0, np.zeros((1, 4, 84, 84), dtype=np.uint8))
    receipt = capture.write(model, capture.branches(model), tmp_path / 'eval.json', {'run_id': 'pinned'})
    index = tmp_path / receipt['path']
    assert receipt['sha256'] == digest(index)
    data = json.loads(index.read_text())
    assert data['run_id'] == 'pinned'
    actual, *missing = data['samples']
    if dispatch:
        assert not missing
        paired_path = index.parent / actual['dispatch']['path']
        paired = json.loads(paired_path.read_text())
        assert actual['dispatch']['sha256'] == digest(paired_path)
        assert actual['observation_sha256'] == paired['observation_sha256']
        assert paired['output_agreement']['finite']
        assert all(not row['call']['need_weights'] for row in paired['no_weights']['attention'])
        assert all(row['call']['need_weights'] for row in paired['with_capture']['attention'])
    else:
        assert missing == [{'episode': 0, 'step': 8, 'status': 'not_reached'}]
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
    assert [item.forward_index for item in capture.maps] == [0, 2]
    with capture_attention({'small': block}, max_retained_bytes=63) as capture:
        block(torch.zeros(1, 4, 8))
    assert capture.skipped == {'small': 'retention_budget_exceeded'}
    assert wanted[-1] is False


def test_capture_preserves_unbatched_inputs_and_padding_mask():
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16).eval()
    x = torch.zeros(4, 8)
    mask = torch.tensor([False, True, False, True])
    with torch.inference_mode():
        baseline = block(x, key_padding_mask=mask)
        block.record_attention = True
        torch.testing.assert_close(block(x, key_padding_mask=mask), baseline)
        legacy, = block.pop_attention_maps()
        assert legacy.shape == (1, 2, 4, 4)
        assert not torch.count_nonzero(legacy[..., mask])
        with capture_attention({'small': block}, heads='averaged') as capture:
            torch.testing.assert_close(block(x, key_padding_mask=mask), baseline)
    item, = capture.maps
    assert item.returned_shape == (4, 4)
    assert item.weights.shape == (4, 4)
    assert not torch.count_nonzero(item.weights[..., mask])


def test_evaluation_capture_clears_snapshots_on_rollout_failure(tmp_path, monkeypatch):
    import numpy as np
    from atari_rl import evaluation
    from atari_rl.attention_diagnostics import EvaluationAttention

    capture = EvaluationAttention(tmp_path / 'maps', [(0, 0)], 'all', 'averaged')
    capture.observe(0, 0, np.ones((1, 4, 84, 84), dtype=np.uint8))

    def fail_load(*_):
        assert capture.observations == {}
        capture.observe(0, 0, np.zeros((1, 4, 84, 84), dtype=np.uint8))
        raise RuntimeError('failed after observation')

    source = tmp_path / 'source'
    source.mkdir()
    (source / 'manifest.json').write_text(json.dumps(dict(schema_version=1, run_id='r', training={
        'status': 'completed', 'checkpoint': {'path': 'checkpoint.zip', 'sha256': 'unused'},
    }, config={'protocol_name': 'legacy'}, seeds={})))
    monkeypatch.setattr(evaluation, 'checkpoint_for', lambda *_: source / 'checkpoint.zip')
    monkeypatch.setattr(evaluation, '_load_checkpoint_with_widths', fail_load)
    with pytest.raises(RuntimeError, match='failed after observation'):
        evaluation.evaluate_checkpoint(source, tmp_path / 'failed.json', episodes=1,
                                       mode='deterministic', attention=capture)
    assert capture.observations == {}


def test_attention_output_and_eval_receipt_cannot_contain_each_other(tmp_path):
    from atari_rl.attention_diagnostics import EvaluationAttention

    output = tmp_path / 'evaluation.json'
    capture = EvaluationAttention(output / 'maps', [(0, 0)], 'all', 'averaged')
    with pytest.raises(ValueError, match='must not contain'):
        capture.validate_paths(tmp_path / 'source', output)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("additive", [False, True])
def test_fully_masked_attention_is_neutral_with_and_without_capture(batched, additive):
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16).eval()
    x = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8) / 64
    blocked = torch.tensor([[True, True, True, True], [False, True, False, True]])
    if not batched:
        x, blocked = x[0], blocked[0]
    mask = torch.zeros_like(blocked, dtype=x.dtype).masked_fill(blocked, -torch.inf) if additive else blocked
    original_mask = mask.clone()
    with torch.inference_mode():
        block.mha.out_proj.bias.fill_(0.75)
        empty_row = x[0] if batched else x
        expected = empty_row + block.ff(block.norm2(empty_row))
        ordinary = block(x, key_padding_mask=mask)
        torch.testing.assert_close(ordinary[0] if batched else ordinary, expected)
        if batched:
            torch.testing.assert_close(ordinary[1], block(x[1], key_padding_mask=mask[1]))

        block.record_attention = True
        torch.testing.assert_close(block(x, key_padding_mask=mask), ordinary)
        legacy, = block.pop_attention_maps()
        assert legacy.shape == ((2 if batched else 1), 2, 4, 4)
        assert torch.count_nonzero(legacy[0]) == 0
        if batched:
            assert torch.count_nonzero(legacy[1, ..., blocked[1]]) == 0
            torch.testing.assert_close(legacy[1].sum(dim=-1), torch.ones(2, 4))

        with capture_attention({"small": block}, heads="averaged") as capture:
            torch.testing.assert_close(block(x, key_padding_mask=mask), ordinary)
        item, = capture.maps
        assert item.returned_shape == ((2, 4, 4) if batched else (4, 4))
        assert item.weights.shape == (4, 4) and torch.count_nonzero(item.weights) == 0
        torch.testing.assert_close(mask, original_mask)
        assert block.record_attention
        assert block.pop_attention_maps() == []


def test_captured_fully_masked_attention_has_finite_gradients():
    from atari_rl.attention_diagnostics import capture_attention

    block = SimpleAttentionBlock(8, 2, 16, p_dropout=0).train()
    x = torch.randn(4, 8, requires_grad=True)
    with capture_attention({"small": block}, heads="all"):
        block(x, key_padding_mask=torch.ones(4, dtype=torch.bool)).square().sum().backward()
    assert x.grad.isfinite().all()
    assert torch.count_nonzero(block.mha.in_proj_weight.grad) == 0
