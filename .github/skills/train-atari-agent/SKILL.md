---
name: train-atari-agent
description: >
  Complete Atari agent training workflow: configure preprocessing, select algorithm,
  set hyperparameters, run a training loop with callbacks and checkpointing, and
  monitor progress via TensorBoard — using Stable-Baselines3 and PyTorch.
license: MIT
---

# Train Atari Agent

## Repository use

Follow [the repository-wide agent instructions](../../../AGENTS.md). For
feedforward reference work, use the [pinned Assault runner](../../../README.md#run-the-assault-reference).
Preserve and repair the original design's custom components and modes. The stock
Breakout DQN and PPO recipes below are generic comparisons. Their training and
resume behavior does not certify the repository's feedforward or recurrent paths.

## Overview

Run a complete, reproducible Atari agent training session with Stable-Baselines3. This skill covers environment setup, algorithm configuration, callback wiring, training execution, and post-training model persistence.

---

## Generic SB3 Quick Start

```bash
# Install dependencies (see setup-rl-environment skill)
pip install "stable-baselines3[extra]>=2.0.0" "gymnasium[atari,accept-rom-license]>=0.29.0" ale-py
AutoROM --accept-license
```

```python
"""quick_train.py — minimal Atari DQN training."""
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

env = make_atari_env("ALE/Breakout-v5", n_envs=4, seed=42)
env = VecFrameStack(env, n_stack=4)

model = DQN("CnnPolicy", env, verbose=1, tensorboard_log="./tb_logs/")
model.learn(total_timesteps=1_000_000, progress_bar=True)
model.save("dqn_breakout")
```

```bash
python quick_train.py
tensorboard --logdir ./tb_logs/   # monitor in browser
```

---

## Generic SB3 Training Script with Callbacks

```python
"""train.py — stock SB3 Atari training example."""
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

# ── Configuration ─────────────────────────────────────────────────────────────
GAME        = "Breakout"
ALGORITHM   = "DQN"        # "DQN" | "PPO"
SEED        = 42
N_ENVS      = 8
TOTAL_STEPS = 10_000_000
LOG_DIR     = Path("./logs")
MODEL_DIR   = Path("./models")

# ── Reproducibility ───────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# ── Environments ──────────────────────────────────────────────────────────────
env = make_atari_env(f"ALE/{GAME}-v5", n_envs=N_ENVS, seed=SEED)
env = VecMonitor(env)
env = VecFrameStack(env, n_stack=4)

eval_env = make_atari_env(f"ALE/{GAME}-v5", n_envs=1, seed=SEED + 1000)
eval_env = VecMonitor(eval_env)
eval_env = VecFrameStack(eval_env, n_stack=4)

# ── Directories ───────────────────────────────────────────────────────────────
(MODEL_DIR / "best").mkdir(parents=True, exist_ok=True)
(MODEL_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
(LOG_DIR / "eval").mkdir(parents=True, exist_ok=True)

# ── Callbacks ─────────────────────────────────────────────────────────────────
eval_cb = EvalCallback(
    eval_env,
    best_model_save_path=str(MODEL_DIR / "best"),
    log_path=str(LOG_DIR / "eval"),
    eval_freq=max(250_000 // N_ENVS, 1),
    n_eval_episodes=20,
    deterministic=True,
    verbose=1,
)
ckpt_cb = CheckpointCallback(
    save_freq=max(500_000 // N_ENVS, 1),
    save_path=str(MODEL_DIR / "checkpoints"),
    name_prefix=f"{ALGORITHM.lower()}_{GAME.lower()}",
    save_replay_buffer=ALGORITHM == "DQN",
    verbose=1,
)

# ── Model ─────────────────────────────────────────────────────────────────────
if ALGORITHM == "DQN":
    model = DQN(
        "CnnPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=100_000,
        learning_starts=50_000,
        batch_size=32,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.1,
        exploration_final_eps=0.01,
        max_grad_norm=10,
        optimize_memory_usage=True,
        verbose=1,
        tensorboard_log=str(LOG_DIR / "tb"),
        seed=SEED,
        device="auto",
    )
elif ALGORITHM == "PPO":
    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=2.5e-4,
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=str(LOG_DIR / "tb"),
        seed=SEED,
        device="auto",
    )

# ── Train ─────────────────────────────────────────────────────────────────────
print(f"Training {ALGORITHM} on {GAME} for {TOTAL_STEPS:,} steps ...")
model.learn(
    total_timesteps=TOTAL_STEPS,
    callback=CallbackList([eval_cb, ckpt_cb]),
    progress_bar=True,
    log_interval=1,
)
model.save(str(MODEL_DIR / f"{ALGORITHM.lower()}_{GAME.lower()}_final"))
print("Training complete.")
```

---

## Resume Training from Checkpoint

```python
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

env = make_atari_env("ALE/Breakout-v5", n_envs=8, seed=42)
env = VecMonitor(env)
env = VecFrameStack(env, n_stack=4)

# Load and resume
model = DQN.load(
    "models/checkpoints/dqn_breakout_5000000_steps",
    env=env,
    device="auto",
)
# Restore replay buffer for smooth continuation (available because the
# checkpoint callback above uses save_replay_buffer=ALGORITHM == "DQN")
model.load_replay_buffer("models/checkpoints/dqn_breakout_replay_buffer_5000000_steps")

model.learn(
    total_timesteps=5_000_000,        # additional steps
    reset_num_timesteps=False,        # continue timestep count
    progress_bar=True,
)
```

---

## Multi-Algorithm Comparison

```python
"""compare_algorithms.py — train DQN, PPO, and QR-DQN and compare."""
from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack


ALGORITHMS = {
    "DQN": (DQN, dict(learning_rate=1e-4, buffer_size=100_000, batch_size=32)),
    "PPO": (PPO, dict(learning_rate=2.5e-4, n_steps=128, batch_size=256)),
    "QRDQN": (QRDQN, dict(learning_rate=1e-4, buffer_size=100_000, batch_size=32)),
}

for name, (AlgClass, kwargs) in ALGORITHMS.items():
    env = make_atari_env("ALE/Breakout-v5", n_envs=4, seed=42)
    env = VecFrameStack(env, n_stack=4)
    model = AlgClass(
        "CnnPolicy", env,
        tensorboard_log=f"./tb_logs/{name}",
        verbose=0,
        **kwargs,
    )
    model.learn(total_timesteps=1_000_000, progress_bar=True)
    model.save(f"models/{name.lower()}_breakout")
    env.close()
    print(f"{name} training complete.")
```

---

## Training Tips

| Tip | Detail |
|---|---|
| **Use `device="auto"`** | Automatically selects CUDA/MPS/CPU |
| **Start with PPO** | More stable than DQN for quick experiments |
| **Set `progress_bar=True`** | Shows ETA and step rate during training |
| **Use `n_envs=8–16`** | More parallel envs = faster wall-clock time |
| **`SubprocVecEnv`** | True parallelism; faster than `DummyVecEnv` on multi-core |
| **Monitor `ep_rew_mean`** | Primary training signal in TensorBoard |
| **Save replay buffer** | Set `save_replay_buffer=True` to resume DQN training seamlessly |
| **`learning_starts`** | Don't set too low — fill buffer before learning starts |

---

## Training Checklist

- [ ] ROMs installed (`AutoROM --accept-license`)
- [ ] Environment validates (`check_env` passes)
- [ ] Seeds set on model, env, numpy, random, torch
- [ ] Callbacks include `EvalCallback` and `CheckpointCallback`
- [ ] TensorBoard log directory configured
- [ ] `MODEL_DIR` exists and is writable
- [ ] `total_timesteps` ≥ 1M (DQN on Atari needs ≥ 10M for good performance)
- [ ] GPU detected if expected (`torch.cuda.is_available()` is True)
