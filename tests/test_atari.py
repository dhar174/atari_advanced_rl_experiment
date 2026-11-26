import pytest

from atari_rl.config import load_config
from atari_rl.protocol import make_env


@pytest.mark.atari
@pytest.mark.parametrize("profile,sticky", [("legacy", 0.0), ("modern", 0.25)])
@pytest.mark.parametrize("training", [True, False])
def test_real_protocol(profile, sticky, training):
    spec = load_config("configs/assault.toml", profile, "smoke")["protocol"]
    env, effective, ale = make_env(spec, training=training, env_seed=43, action_seed=44, observation_seed=45)
    try:
        assert effective["rom_sha256"] == "d32ca4dd9e849af7b776bc73bf464468839ddab66d7e6efacf877fe6eb841dc2"
        assert effective["sticky_probability"] == sticky
        assert effective["life_loss_terminal"] == training
        assert effective["clip_reward"] == training
        assert effective["frameskip"] == 1 and effective["repeat"] == 4
        obs = env.reset()
        assert obs.shape == (1, 4, 84, 84) and obs.dtype.name == "uint8"
        start = ale.getFrameNumber()
        step = env.step([0])
        assert len(step) == 4 and ale.getFrameNumber() - start == 4
    finally:
        env.close()
