from io import BytesIO
from itertools import product
from re import escape

import numpy as np
import pytest
import torch

from atari_rl.config import load_config, seeds_for
from atari_rl.preprocessing import prepare_atari_pixels
from atari_rl.protocol import make_env
from atari_rl.vision import AtariCNN_Final


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def recurrent(name, learned=False):
    torch.manual_seed(42)
    return AtariCNN_Final(
        use_rnn=True, rnn_type=name, rnn_hidden_size=7, learnable_init=learned,
        d_model=16, ff_dim=32, features_dim=11, p_dropout=0,
    )


def pixels(batch, time, *, dtype=torch.float32):
    return torch.rand(batch, time, 4, 16, 16, dtype=dtype, generator=torch.Generator().manual_seed(43))


def state_tensors(state):
    return state if isinstance(state, tuple) else (state,)


def assert_output_close(actual, expected, *, exact=True):
    if exact:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name,learned", list(product(("LSTM", "GRU"), (False, True))))
@pytest.mark.parametrize("batch,dtype", [(1, torch.float64), (3, torch.float32)])
@torch.no_grad()
def test_default_state_matches_explicit_seed(name, learned, batch, dtype):
    model = recurrent(name, learned).to(dtype).eval()
    x = pixels(batch, 5, dtype=dtype)
    assert torch.count_nonzero(model.h0) == 0
    assert ("c0" in model.state_dict()) == (name == "LSTM")
    if name == "LSTM":
        assert torch.count_nonzero(model.c0) == 0
    if learned:
        model.h0.fill_(0.4)
        if name == "LSTM":
            model.c0.fill_(-0.2)
    h = torch.full((1, batch, 7), 0.4 if learned else 0.0, dtype=dtype)
    c = torch.full_like(h, -0.2 if learned else 0.0)
    explicit = (h, c) if name == "LSTM" else h

    features, state = model(x)
    assert features.shape == (batch, 11)
    assert isinstance(state, tuple if name == "LSTM" else torch.Tensor)
    assert len(state_tensors(state)) == (2 if name == "LSTM" else 1)
    for tensor in state_tensors(state):
        assert tensor.shape == (1, batch, 7)
        assert tensor.dtype == dtype and tensor.device == x.device
    assert_output_close((features, state), model(x, hidden=None))
    assert_output_close((features, state), model(x, explicit))
    assert_output_close(model(x[:, 0]), model(x[:, :1]))
    assert_output_close(features, model.final_fc(state_tensors(state)[0][-1]))


@pytest.mark.parametrize("name,learned", list(product(("LSTM", "GRU"), (False, True))))
def test_seed_ownership_survives_training_and_state_dict_round_trip(name, learned):
    model = recurrent(name, learned)
    seeds = ("h0", "c0") if name == "LSTM" else ("h0",)
    before = {seed: getattr(model, seed).detach().clone() for seed in seeds}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    x = pixels(3, 5)
    features, state = model(x)
    (features.square().sum() + sum(t.square().sum() for t in state_tensors(state))).backward()
    optimizer.step()
    for seed in seeds:
        template = getattr(model, seed)
        if learned:
            assert parameters[seed] is template and seed not in buffers
            assert template.grad is not None and template.grad.abs().sum() > 0
            assert not torch.equal(template, before[seed])
        else:
            assert buffers[seed] is template and seed not in parameters
            assert template.grad is None and torch.equal(template, before[seed])

    saved = BytesIO()
    torch.save(model.state_dict(), saved)
    saved.seek(0)
    restored = recurrent(name, learned).eval()
    restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
    for seed in seeds:
        assert getattr(restored, seed).shape == (1, 1, 7)
        assert (seed in dict(restored.named_parameters())) == learned
        assert (seed in dict(restored.named_buffers())) != learned
    with torch.no_grad():
        assert_output_close(model.eval()(x), restored(x))


@pytest.mark.parametrize("name", ("LSTM", "GRU"))
def test_explicit_state_is_detached_without_using_learned_seed(name):
    model = recurrent(name, learned=True)
    h = torch.full((1, 3, 7), 0.4, requires_grad=True)
    c = torch.full((1, 3, 7), -0.2, requires_grad=True)
    supplied = (h, c) if name == "LSTM" else h
    features, state = model(pixels(3, 5), supplied)
    (features.sum() + sum(t.sum() for t in state_tensors(state))).backward()
    assert model.rnn.weight_hh_l0.grad is not None
    assert h.grad is None and c.grad is None and model.h0.grad is None
    if name == "LSTM":
        assert model.c0.grad is None


@pytest.mark.parametrize("name", ("LSTM", "GRU"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.float64))
@torch.no_grad()
def test_explicit_state_preserves_cpu_autocast_behavior(name, dtype):
    model = recurrent(name).eval()
    x = pixels(3, 5)
    h = torch.linspace(-0.4, 0.4, 21, dtype=dtype).reshape(1, 3, 7)
    supplied = (h, h.flip(-1)) if name == "LSTM" else h
    with torch.autocast("cpu", dtype=torch.bfloat16):
        if dtype == torch.float64:
            with pytest.raises(ValueError, match=r"state dtype.*bfloat16.*float64"):
                model(x, supplied)
            return

        inputs = []
        hook = model.rnn.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
        try:
            actual = model(x, supplied)
            resumed = model(x, actual[1])
        finally:
            hook.remove()
        for result, sequence, state in zip((actual, resumed), inputs, (supplied, actual[1]), strict=True):
            assert sequence.dtype == torch.bfloat16
            # The underlying RNN must see the caller's precision, not a coerced state.
            expected, expected_state = model.rnn(sequence, state)
            assert_output_close(result, (model.final_fc(expected[:, -1, :]), expected_state))


@pytest.mark.parametrize("name", ("LSTM", "GRU"))
@torch.no_grad()
def test_recurrence_carries_state_only_when_explicitly_requested(name):
    model = recurrent(name, learned=True).eval()
    x = pixels(5, 3).transpose(0, 1)  # Noncontiguous B=3, T=5
    _, prefix_state = model(x[:, :2].contiguous())
    suffix_default = model(x[:, 2:].contiguous())
    continued = model(x[:, 2:].contiguous(), prefix_state)
    assert_output_close(continued, model(x.contiguous()), exact=False)
    assert not torch.allclose(suffix_default[0], continued[0])
    assert_output_close(suffix_default, model(x[:, 2:]))


@pytest.mark.parametrize("name,part", [("LSTM", "h"), ("LSTM", "c"), ("GRU", "hidden")])
@pytest.mark.parametrize("shape", [(2, 3, 7), (1, 5, 7), (1, 3, 5), (3, 7)])
def test_explicit_state_reports_bad_shape(name, part, shape):
    model = recurrent(name).eval()
    good = torch.zeros(1, 3, 7)
    bad = torch.zeros(shape)
    if name == "LSTM":
        supplied = (bad, good) if part == "h" else (good, bad)
    else:
        supplied = bad
    with pytest.raises(ValueError, match=rf"{name} {part}.*shape.*\(1, 3, 7\).*{escape(str(shape))}"):
        model(pixels(3, 5), supplied)


@pytest.mark.parametrize("name,part", [("LSTM", "h"), ("LSTM", "c"), ("GRU", "hidden")])
@pytest.mark.parametrize("mismatch", ["dtype", "device"])
def test_explicit_state_reports_device_or_dtype_mismatch(name, part, mismatch):
    model = recurrent(name).eval()
    good = torch.zeros(1, 3, 7)
    bad = good.double() if mismatch == "dtype" else torch.zeros_like(good, device="meta")
    if name == "LSTM":
        supplied = (bad, good) if part == "h" else (good, bad)
    else:
        supplied = bad
    details = r"torch\.float32.*torch\.float64" if mismatch == "dtype" else "cpu.*meta"
    with pytest.raises(ValueError, match=rf"{name} {part}.*{mismatch}.*{details}"):
        model(pixels(3, 5), supplied)


@pytest.mark.parametrize("name,kind,message", [
    ("LSTM", "list", r"LSTM.*tuple"),
    ("LSTM", "short_tuple", r"LSTM.*tuple"),
    ("LSTM", "bad_h", "LSTM h.*tensor"),
    ("LSTM", "bad_c", "LSTM c.*tensor"),
    ("GRU", "tuple", "GRU.*tensor"),
])
def test_explicit_state_reports_malformed_container_or_member(name, kind, message):
    h = torch.zeros(1, 3, 7)
    bad = {"list": [h, h], "short_tuple": (h,), "bad_h": (None, h), "bad_c": (h, None), "tuple": (h, h)}
    with pytest.raises(ValueError, match=message):
        recurrent(name)(pixels(3, 5), bad[kind])


@pytest.mark.parametrize("shape,reason", [
    ((4, 16, 16), "4D or 5D"),
    ((0, 4, 16, 16), "nonempty batch and time"),
    ((3, 0, 4, 16, 16), "nonempty batch and time"),
])
def test_recurrent_input_reports_invalid_rank_or_empty_axes(shape, reason):
    with pytest.raises(ValueError, match=reason):
        recurrent("GRU")(torch.empty(shape))


@pytest.mark.atari
@torch.no_grad()
def test_native_recurrence_accepts_pinned_assault_observations():
    spec = load_config("configs/assault.toml", "legacy", "smoke")["protocol"]
    seed = seeds_for(42)
    env, _, _ = make_env(
        spec, training=False, env_seed=seed["eval_env"],
        action_seed=seed["eval_action"], observation_seed=seed["eval_observation"],
    )
    try:
        frames = [env.reset()]
        for _ in range(2):
            obs, _, done, _ = env.step([0])
            assert not done[0]
            frames.append(obs)
        x = prepare_atari_pixels(np.stack(frames, axis=1), encoding="raw_uint8")
        assert x.shape == (1, 3, 4, 84, 84)
        for name, learned in product(("LSTM", "GRU"), (False, True)):
            features, state = recurrent(name, learned).eval()(x)
            assert features.shape == (1, 11) and torch.isfinite(features).all()
            assert all(t.shape == (1, 1, 7) and torch.isfinite(t).all() for t in state_tensors(state))
    finally:
        env.close()


@pytest.mark.parametrize("name", ["LTSM", "", 3, None])
def test_native_recurrent_rejects_invalid_cell_name(name):
    with pytest.raises(ValueError, match="rnn_type"):
        recurrent(name)


@pytest.mark.parametrize("name,cell_class", [("lStM", torch.nn.LSTM), ("gRu", torch.nn.GRU)])
def test_native_recurrent_mode_names_are_case_insensitive(name, cell_class):
    model = recurrent(name).eval()
    assert isinstance(model.rnn, cell_class)
    _, state = model(pixels(2, 1))
    assert isinstance(state, tuple) == (cell_class is torch.nn.LSTM)
