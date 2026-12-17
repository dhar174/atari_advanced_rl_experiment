import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

CONFIG = Path(__file__).resolve().parents[1] / "configs/assault.toml"
SHAPE = (4, 84, 84)
SB3_CONTRACT = {
    "owner": "sb3",
    "source_encoding": "raw_uint8",
    "encoder_input_encoding": "unit_float32",
}


def patterned_pixels():
    return np.resize(np.array([0, 127, 1, 254, 255], dtype=np.uint8), SHAPE)


@pytest.mark.parametrize("value", [0, 127, 255])
def test_raw_uint8_values_exactly_once(value):
    from atari_rl.preprocessing import prepare_atari_pixels

    raw = np.full(SHAPE, value, dtype=np.uint8)
    pixels = prepare_atari_pixels(raw, encoding="raw_uint8")
    assert pixels.dtype == torch.float32
    torch.testing.assert_close(pixels, torch.from_numpy(raw).float() / 255.0, rtol=0, atol=0)
    assert np.all(raw == value)


def test_actor_and_replay_agree_for_unequal_batch_time_axes():
    from atari_rl.preprocessing import prepare_atari_pixels

    frame = patterned_pixels()
    sequences = np.broadcast_to(frame, (3, 5, *SHAPE)).copy()
    sequences[1, 0] = 255 - frame
    raw_replay = torch.from_numpy(sequences)
    result = prepare_atari_pixels(raw_replay, encoding="raw_uint8")
    assert result.shape == (3, 5, *SHAPE) and result.device == raw_replay.device
    torch.testing.assert_close(result, raw_replay.float() / 255.0, rtol=0, atol=0)
    for index in ((0, 1), (1, 0), (2, 4)):
        actor = prepare_atari_pixels(sequences[index], encoding="raw_uint8")
        torch.testing.assert_close(actor, result[index], rtol=0, atol=0)
    assert prepare_atari_pixels(result, encoding="unit_float32") is result


@pytest.mark.parametrize("encoding", ["raw_uint8", "unit_float32"])
def test_torch_pixels_keep_device_in_default_device_context(encoding):
    from atari_rl.preprocessing import prepare_atari_pixels

    raw = torch.from_numpy(patterned_pixels())
    expected = raw.float() / 255.0
    source = raw if encoding == "raw_uint8" else expected
    with torch.device("meta"):
        result = prepare_atari_pixels(source, encoding=encoding)
    assert result.device == source.device
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if encoding == "unit_float32":
        assert result is source


@pytest.mark.parametrize("encoding", ["raw_uint8", "unit_float32"])
def test_negative_stride_numpy_pixels_keep_flipped_values(encoding):
    from atari_rl.preprocessing import prepare_atari_pixels

    raw = patterned_pixels()
    expected = torch.from_numpy(raw).float().flip(-1) / 255.0
    source = raw if encoding == "raw_uint8" else raw.astype(np.float32) / 255.0
    flipped = np.flip(source, axis=-1)
    assert flipped.strides[-1] < 0
    result = prepare_atari_pixels(flipped, encoding=encoding)
    assert result.shape == SHAPE and result.device.type == "cpu"
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("encoding,dtype,shape,value,error", [
    ("raw_uint8", torch.uint8, (3, 84, 84, 4), 255, "CHW"),
    ("raw_uint8", torch.uint8, (3, 4, 5, 84, 84), 255, "CHW"),
    ("raw_uint8", torch.float32, SHAPE, 0.5, "uint8"),
    ("unit_float32", torch.uint8, SHAPE, 1, "float32"),
    ("unit_float32", torch.float64, SHAPE, 0.5, "float32"),
    ("unit_float32", torch.float32, SHAPE, 1.1, "finite"),
    ("unit_float32", torch.float32, SHAPE, -0.1, "finite"),
    ("unit_float32", torch.float32, SHAPE, float("nan"), "finite"),
    ("unit_float32", torch.float32, SHAPE, float("inf"), "finite"),
    ("guess", torch.uint8, SHAPE, 255, "encoding"),
])
def test_invalid_encoding_and_layout_fail(encoding, dtype, shape, value, error):
    from atari_rl.preprocessing import prepare_atari_pixels

    with pytest.raises(ValueError, match=error):
        prepare_atari_pixels(torch.full(shape, value, dtype=dtype), encoding=encoding)


class ProbeImages(gym.Env):
    action_space = gym.spaces.Discrete(7)

    def __init__(self, observation_space=None):
        self.observation_space = observation_space if observation_space is not None else FixedPixels(0, 255, SHAPE, np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return patterned_pixels(), {}


class FixedPixels(gym.spaces.Box):
    def sample(self, mask=None, probability=None):
        return patterned_pixels()


def test_extractor_sizes_on_a_prepared_float_observation_space(monkeypatch):
    from atari_rl.vision import AtariVisualEncoder, SB3AtariCNN_Final

    class PreparedPixels(gym.spaces.Box):
        def sample(self, mask=None, probability=None):
            return patterned_pixels().astype(np.float32) / 255.0

    space = PreparedPixels(0.0, 1.0, SHAPE, np.float32)
    seen = []
    original = AtariVisualEncoder.forward

    def record(self, pixels, *args, **kwargs):
        seen.append(pixels.detach().clone())
        return original(self, pixels, *args, **kwargs)

    monkeypatch.setattr(AtariVisualEncoder, "forward", record)
    torch.set_num_threads(2)
    extractor = SB3AtariCNN_Final(space, features_dim=16).eval()
    expected = torch.from_numpy(space.sample()[None])
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
    with torch.inference_mode():
        output = extractor(expected)
    assert output.shape == (1, 16) and torch.isfinite(output).all()
    torch.testing.assert_close(seen[-1], expected, rtol=0, atol=0)


@pytest.mark.parametrize("high,dtype", [(255, np.uint8), (1.0, np.float32)])
def test_extractor_sizing_follows_model_device(high, dtype):
    from atari_rl.vision import SB3AtariCNN_Final

    space = gym.spaces.Box(0, high, SHAPE, dtype)
    # The meta device exercises construction on a different device without requiring a GPU.
    with torch.device("meta"):
        extractor = SB3AtariCNN_Final(space, features_dim=16)
    assert extractor.linear[0].weight.device.type == "meta"
    assert extractor.features_dim == 16


def test_real_cnn_probe_online_and_target_are_normalized(monkeypatch):
    from atari_rl.config import load_config
    from atari_rl.preprocessing import prepare_atari_pixels
    from atari_rl.training import build_model
    from atari_rl.vision import AtariVisualEncoder

    seen = []
    original = AtariVisualEncoder.forward

    def record(self, pixels, *args, **kwargs):
        seen.append(pixels.detach().clone())
        return original(self, pixels, *args, **kwargs)

    monkeypatch.setattr(AtariVisualEncoder, "forward", record)
    torch.set_num_threads(2)
    env = DummyVecEnv([ProbeImages])
    try:
        model = build_model(env, load_config(CONFIG, "legacy", "smoke"))
        expected_probe = prepare_atari_pixels(patterned_pixels()[None], encoding="raw_uint8")
        assert len(seen) == 2
        for sizing_pixels in seen:
            torch.testing.assert_close(sizing_pixels, expected_probe, rtol=0, atol=0)
        model.policy.set_training_mode(False)
        for count in (1, 3):
            raw = torch.from_numpy(np.stack([patterned_pixels()] * count))
            native = prepare_atari_pixels(raw, encoding="raw_uint8")
            with torch.inference_mode():
                for network in (model.q_net, model.q_net_target):
                    assert network(raw).shape == (count, 7)
                    torch.testing.assert_close(seen[-1], native, rtol=0, atol=0)
        extractor = model.q_net.features_extractor
        with pytest.raises(ValueError, match="float32"):
            extractor(raw)
    finally:
        env.close()


@pytest.mark.parametrize("dtype,high,shape", [(np.float32, 255, SHAPE), (np.uint8, 1, SHAPE),
                                            (np.uint8, 255, (84, 84, 4))])
def test_invalid_dqn_observation_space_rejected(dtype, high, shape):
    from atari_rl.config import load_config
    from atari_rl.training import build_model

    space = gym.spaces.Box(0, high, shape, dtype)
    env = DummyVecEnv([lambda: ProbeImages(space)])
    try:
        with pytest.raises(ValueError, match="observation space"):
            build_model(env, load_config(CONFIG, "legacy", "smoke"))
    finally:
        env.close()


def test_config_records_owner_and_legacy_default(tmp_path):
    from atari_rl.config import load_config

    source = CONFIG.read_text()
    assert "[image_preprocessing]" in source
    assert load_config(CONFIG, "legacy", "smoke")["image_preprocessing"] == SB3_CONTRACT
    path = tmp_path / "assault.toml"
    path.write_text(source.replace('[image_preprocessing]\nowner = "sb3"\n', ""))
    assert load_config(path, "legacy", "smoke")["image_preprocessing"] == SB3_CONTRACT
    path.write_text(source.replace('owner = "sb3"', 'owner = "native"'))
    with pytest.raises(ValueError, match="owner"):
        load_config(path, "legacy", "smoke")


@pytest.mark.parametrize("normalizes", [True, False])
def test_evaluating_prior_v1_manifest_checks_actual_normalization(tmp_path, monkeypatch, normalizes):
    from atari_rl import evaluation
    from atari_rl.artifacts import digest
    from atari_rl.config import load_config, seeds_for
    from atari_rl.training import build_model

    torch.set_num_threads(2)
    env = DummyVecEnv([ProbeImages])
    try:
        config = load_config(CONFIG, "legacy", "smoke")
        model = build_model(env, config)
        model.policy_kwargs["normalize_images"] = normalizes
        checkpoint = tmp_path / "checkpoint.zip"
        model.save(checkpoint)
    finally:
        env.close()
    config.pop("image_preprocessing")
    manifest = {
        "schema_version": 1, "config": config, "run_id": "v1-run",
        "seeds": seeds_for(42),
        "training": {"status": "completed", "checkpoint": {"path": checkpoint.name, "sha256": digest(checkpoint)}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    eval_env = DummyVecEnv([ProbeImages])
    monkeypatch.setattr(evaluation, "make_env", lambda *args, **kwargs: (eval_env, {}, None))
    monkeypatch.setattr(evaluation, "collect_episodes", lambda *args, **kwargs: [{"return": 0.0, "length": 2}])
    out = tmp_path / "evaluation.json"
    try:
        if not normalizes:
            with pytest.raises(ValueError, match="normaliz"):
                evaluation.evaluate_checkpoint(tmp_path, out, episodes=1, mode="deterministic")
            assert json.loads(out.read_text())["status"] == "failed"
        else:
            record = evaluation.evaluate_checkpoint(tmp_path, out, episodes=1, mode="deterministic")
            assert record["image_preprocessing"] == SB3_CONTRACT
            counts = record["counters"]["windows"]["evaluation"]["counts"]
            assert counts["evaluation_decisions"] == 2 and counts["real_agent_decisions"] is None
            assert json.loads(out.read_text())["image_preprocessing"] == SB3_CONTRACT
    finally:
        eval_env.close()
