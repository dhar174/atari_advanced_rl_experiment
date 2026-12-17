from dataclasses import asdict, replace
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from advanced_smoke import small
from atari_rl.attention_diagnostics import capture_attention
from atari_rl.models import StatefulAtariExtractor
from atari_rl.preprocessing import ATARI_CHW
from atari_rl.vision import AtariCNN_Final, AtariVisualEncoder, SB3AtariCNN_Final


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
def test_sb3_rejects_recurrence_before_constructing_or_sampling(monkeypatch, cell):
    space = gym.spaces.Box(0, 255, ATARI_CHW, np.uint8)

    def unexpected(*args, **kwargs):
        pytest.fail("a recurrent SB3 request must stop before encoder construction or sizing")

    monkeypatch.setattr(space, "sample", unexpected)
    monkeypatch.setattr(AtariVisualEncoder, "__init__", unexpected)
    with pytest.raises(ValueError, match="feedforward.*StatefulAtariExtractor"):
        SB3AtariCNN_Final(space, use_rnn=True, rnn_type=cell)


@torch.no_grad()
def test_sb3_wraps_only_the_tensor_encoder():
    space = gym.spaces.Box(0, 255, ATARI_CHW, np.uint8)
    extractor = SB3AtariCNN_Final(space, **asdict(small().vision)).eval()
    assert isinstance(extractor.cnn, AtariVisualEncoder)
    assert not any(isinstance(module, nn.RNNBase) for module in extractor.modules())
    assert all(name.rsplit(".", 1)[-1] not in {"h0", "c0"} for name in extractor.state_dict())
    frames = torch.rand(2, 3, *ATARI_CHW)
    width = extractor.features_dim
    assert extractor(frames[:1, 0]).shape == (1, width)
    assert extractor(frames[:, 0]).shape == (2, width)
    assert extractor.cnn(frames).shape == (2, 3, width)
    sequence = extractor.extract_features(frames, hidden=object())
    assert sequence.shape == (2, 3, width)
    torch.testing.assert_close(sequence[:, 0], extractor(frames[:, 0]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
@pytest.mark.parametrize("learned", [False, True])
def test_explicit_stateful_extractor_matches_legacy_readout(cell, learned):
    config = small(cell, learned=learned)
    vision = replace(config.vision, features_dim=11)
    memory = replace(config.memory, hidden_size=7, layers=1)
    native = StatefulAtariExtractor(vision, memory, encoding=config.encoding).eval()
    legacy = AtariCNN_Final(
        **asdict(vision), use_rnn=True, rnn_type=cell, rnn_hidden_size=7, learnable_init=learned,
    ).eval()
    # Use identical weights and templates to isolate axis and module-order differences.
    old = legacy.state_dict()
    for module in (native.vision_backbone, native.memory_core, native.final_fc):
        source = legacy.final_fc.state_dict() if module is native.final_fc else old
        module.load_state_dict({name: source[name] for name in module.state_dict()})

    templates = {"h0", "c0"} if cell == "LSTM" else {"h0"}
    named = native.memory_core.named_parameters() if learned else native.memory_core.named_buffers()
    assert templates <= dict(named).keys()

    for frames in (torch.rand(1, *ATARI_CHW), torch.rand(2, 3, *ATARI_CHW)):
        batch, time = frames.shape[:2] if frames.ndim == 5 else (1, 1)
        with torch.no_grad():
            sequence, next_state = native(frames)
            final, final_state = native.final_features(frames)
            old_final, old_state = legacy(frames)
            assert sequence.shape == (batch, time, 11)
            for tensor in next_state if isinstance(next_state, tuple) else (next_state,):
                assert tensor.shape == (1, batch, 7)
            torch.testing.assert_close(final, sequence[:, -1], rtol=0, atol=0)
            torch.testing.assert_close(final_state, next_state, rtol=0, atol=0)
            torch.testing.assert_close(final, native.linear(old_final))
            torch.testing.assert_close(next_state, old_state)

    first, carry = native(frames[:, 0])
    later, end = native(frames[:, 1:], carry)
    torch.testing.assert_close(torch.cat((first, later), dim=1), sequence, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(end, next_state, atol=1e-5, rtol=1e-5)
    later.sum().backward()
    for name in templates:
        grad = getattr(native.memory_core, name).grad
        if learned:
            assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero()
        else:
            assert grad is None


@torch.no_grad()
def test_stateful_extractor_prepares_pixels_once_and_keeps_attention_axes():
    config = small("GRU")
    model = StatefulAtariExtractor(config.vision, config.memory).eval()
    frames = torch.arange(2 * 3 * np.prod(ATARI_CHW)).reshape(2, 3, *ATARI_CHW).to(torch.uint8)
    layers = {"medium": model.vision_backbone.attention_block.attn_medium}
    seen = []
    memory_inputs = []
    with capture_attention(layers, sample=(1, 2)) as capture:
        hooks = (
            model.vision_backbone.register_forward_pre_hook(lambda _, args: seen.append(args[0])),
            model.memory_core.register_forward_pre_hook(lambda _, args: memory_inputs.append(args[0].shape)),
        )
        try:
            model.final_features(frames)
        finally:
            for hook in hooks:
                hook.remove()
    with capture_attention(layers, sample=(0, 0)) as reference:
        model.final_features(frames[1:2, 2])
    (pixels,) = seen
    assert memory_inputs == [(2, 3, config.vision.d_model)]
    torch.testing.assert_close(pixels, frames.float() / 255, rtol=0, atol=0)
    assert capture.maps[0].sample == (1, 2)
    torch.testing.assert_close(capture.maps[0].weights, reference.maps[0].weights)


def test_native_stateful_extraction_in_fresh_process_without_sb3():
    script = """
import sys
sys.modules['stable_baselines3'] = None
sys.modules['sb3_contrib'] = None
import torch
from advanced_smoke import small
from atari_rl.models import StatefulAtariExtractor
torch.set_num_threads(1)
config = small('LSTM')
extractor = StatefulAtariExtractor(config.vision, config.memory).eval()
with torch.no_grad():
    features, state = extractor(torch.zeros(1, 4, 84, 84, dtype=torch.uint8))
    assert features.shape == (1, 1, config.vision.features_dim)
    assert state[0].shape == state[1].shape == (config.memory.layers, 1, config.memory.hidden_size)
"""
    # Use the test directory for the bounded fixture and the installed package for source.
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parent,
                   check=True, timeout=120, capture_output=True, text=True)
