---
name: setup-rl-environment
description: >
  Set up a complete Python reinforcement learning development environment with PyTorch,
  Stable-Baselines3, OpenAI Gymnasium, ALE Atari ROMs, and optional CUDA/GPU support.
  Covers conda/venv creation, dependency installation, ROM setup, and environment validation.
license: MIT
---

# Set Up RL Environment

## Repository use

Follow [the repository-wide agent instructions](../../../AGENTS.md). Set up this
repo with the [pinned Python version and dependency lock](../../../README.md#run-the-assault-reference).
The conda, pip, and stock SB3 smoke examples below are generic environment
examples. They do not replace the locked setup or validate the custom agent.

## Overview

Bootstrap a fully functional RL development environment for training Atari agents with PyTorch and Stable-Baselines3. This skill covers everything from Python environment creation through dependency installation, ROM acquisition, and validation.

---

## Step 1 — Create Python Environment

### Using conda (recommended)

```bash
conda create -n atari_rl python=3.11 -y
conda activate atari_rl
```

### Using venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate   # Windows
```

---

## Step 2 — Install Core Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# PyTorch — choose the correct CUDA version for your GPU
# CUDA 12.1 (most modern GPUs):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Stable-Baselines3 + Gymnasium + Atari
pip install "stable-baselines3[extra]>=2.0.0"
pip install "gymnasium[atari,accept-rom-license]>=0.29.0"
pip install ale-py>=0.9.0
pip install autorom

# SB3-Contrib (extra algorithms: QRDQN, RecurrentPPO, TQC, TRPO)
pip install sb3-contrib>=2.0.0

# Hyperparameter optimization
pip install optuna optuna-dashboard

# Visualisation and utilities
pip install tensorboard matplotlib pandas seaborn tqdm rich
```

---

## Step 3 — Install Atari ROMs

```bash
# Automatically download and install Atari 2600 ROMs
AutoROM --accept-license

# Verify ROMs were installed
python -c "
import ale_py
import gymnasium as gym

gym.register_envs(ale_py)
env = gym.make('ALE/Breakout-v5')
obs, info = env.reset()
print(f'✓ ALE Breakout ready — obs shape: {obs.shape}')
env.close()
"
```

---

## Step 4 — Validate Full Stack

```python
"""validate_env.py — confirm all dependencies work end-to-end."""
import sys
import numpy as np
import torch
import gymnasium as gym
import ale_py
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack


def check_pytorch() -> None:
    print(f"PyTorch {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
    x = torch.randn(3, 3)
    assert x.shape == (3, 3), "Tensor creation failed"
    print("  ✓ Tensor ops OK")


def check_gymnasium() -> None:
    print(f"\nGymnasium {gym.__version__}")
    gym.register_envs(ale_py)
    env = gym.make("ALE/Breakout-v5", render_mode="rgb_array")
    obs, _ = env.reset(seed=42)
    action = env.action_space.sample()
    obs2, reward, term, trunc, info = env.step(action)
    print(f"  Obs shape: {obs.shape}, dtype: {obs.dtype}")
    print(f"  Action space: {env.action_space}")
    env.close()
    print("  ✓ Gymnasium / ALE OK")


def check_sb3() -> None:
    import stable_baselines3 as sb3
    print(f"\nStable-Baselines3 {sb3.__version__}")
    env = make_atari_env("ALE/Breakout-v5", n_envs=1, seed=42)
    env = VecFrameStack(env, n_stack=4)
    model = DQN("CnnPolicy", env, verbose=0, device="auto")
    model.learn(total_timesteps=1000)
    print(f"  DQN sanity run: 1000 steps ✓")
    env.close()


if __name__ == "__main__":
    check_pytorch()
    check_gymnasium()
    check_sb3()
    print("\n✅ All checks passed — environment is ready!")
```

```bash
python validate_env.py
```

---

## Step 5 — Project `requirements.txt` / `pyproject.toml`

### requirements.txt

```
torch>=2.0.0
stable-baselines3[extra]>=2.0.0
sb3-contrib>=2.0.0
gymnasium[atari,accept-rom-license]>=0.29.0
ale-py>=0.9.0
optuna>=3.0.0
tensorboard>=2.14.0
matplotlib>=3.7.0
pandas>=2.0.0
numpy>=1.24.0
tqdm>=4.65.0
rich>=13.0.0
pytest>=7.4.0
pytest-cov>=4.1.0
```

### pyproject.toml (modern approach)

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "atari_advanced_rl_experiment"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.0.0",
    "stable-baselines3[extra]>=2.0.0",
    "sb3-contrib>=2.0.0",
    "gymnasium[atari,accept-rom-license]>=0.29.0",
    "ale-py>=0.9.0",
    "optuna>=3.0.0",
    "tensorboard>=2.14.0",
    "matplotlib>=3.7.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
]

[project.optional-dependencies]
dev = ["pytest>=7.4.0", "pytest-cov>=4.1.0", "ruff>=0.1.0"]
```

---

## Common Installation Issues

| Problem | Fix |
|---|---|
| `ROM not found` error | Run `AutoROM --accept-license` or `python -m ale_py.roms` |
| `gymnasium` not found | `pip install gymnasium>=0.29`; SB3 ≥ 2.0 does NOT support old `gym` |
| CUDA not detected | Install the correct PyTorch CUDA wheel for your driver version |
| `ImportError: ale_py` | `pip install ale-py && AutoROM --accept-license` |
| Slow Atari rendering | Use `render_mode=None` during training; only render during eval |
| `DummyVecEnv` pickle error | Switch to `SubprocVecEnv` with `start_method="fork"` on Linux |

---

## Environment Checklist

- [ ] Python 3.10+ environment active
- [ ] `torch` imports and `torch.cuda.is_available()` returns expected result
- [ ] `gymnasium` imports without error
- [ ] `ale-py` imported; `gym.make("ALE/Breakout-v5")` works
- [ ] SB3 version ≥ 2.0.0
- [ ] `AutoROM --accept-license` completed successfully
- [ ] `validate_env.py` runs to completion without errors
