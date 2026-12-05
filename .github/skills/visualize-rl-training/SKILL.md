---
name: visualize-rl-training
description: >
  Visualize reinforcement learning training progress using TensorBoard and matplotlib.
  Covers training curves, reward smoothing, multi-run comparison, Q-value monitoring,
  loss diagnostics, and exporting publication-quality figures.
license: MIT
---

# Visualize RL Training

## Repository use

Follow [the repository-wide agent instructions](../../../AGENTS.md). Label each
plot with the actual configuration and protocol it represents. The generic SB3
examples below are diagnostic references. A stock model or a plot of a reduced
run is not evidence that the full design works.

## Overview

Monitor and analyze RL training progress with TensorBoard (real-time) and matplotlib (publication-quality post-hoc plots). This skill covers the standard SB3 TensorBoard metrics, custom metric logging, multi-run comparison, and figure export.

---

## TensorBoard — Real-Time Monitoring

### Launch TensorBoard

```bash
# Single run
tensorboard --logdir ./tb_logs/ --port 6006

# Compare multiple runs side-by-side
tensorboard --logdir_spec \
    dqn:./tb_logs/dqn_breakout,\
    ppo:./tb_logs/ppo_breakout,\
    qrdqn:./tb_logs/qrdqn_breakout \
    --port 6006
```

### Key SB3 Metrics to Monitor

| TensorBoard Tag | Meaning | Healthy Pattern |
|---|---|---|
| `rollout/ep_rew_mean` | Mean episode reward | Increasing trend |
| `rollout/ep_len_mean` | Mean episode length | Increases for survival tasks |
| `train/loss` | TD loss (DQN) / policy loss (PPO) | Finite, slowly decreasing |
| `train/value_loss` | Value function loss (PPO) | Should decrease |
| `train/entropy_loss` | Policy entropy (PPO) | Should decrease slowly |
| `train/explained_variance` | How well value fn predicts return | Approaches 1.0 |
| `train/learning_rate` | Current LR (if using schedule) | Decreases as scheduled |
| `train/n_updates` | Number of gradient updates | Increases monotonically |
| `time/fps` | Env steps per second | Higher = faster training |
| `time/total_timesteps` | Total env steps so far | Increases monotonically |

---

## Custom Metric Logging in SB3

```python
"""custom_logger_callback.py — log extra metrics to TensorBoard."""
import torch
from stable_baselines3.common.callbacks import BaseCallback


class DetailedMetricsCallback(BaseCallback):
    """
    Log Q-value statistics, policy parameter norms, and exploration metrics
    to TensorBoard at regular intervals.
    """

    def __init__(self, log_freq: int = 5000, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq != 0:
            return True

        # ── Q-value statistics (DQN only) ────────────────────────────────
        if hasattr(self.model, "q_net") and hasattr(self.model, "replay_buffer"):
            if self.model.replay_buffer.size() >= self.model.batch_size:
                with torch.no_grad():
                    # Sample a mini-batch and compute Q-value stats
                    replay_data = self.model.replay_buffer.sample(
                        self.model.batch_size, env=self.model._vec_normalize_env
                    )
                    obs = replay_data.observations
                    q_values = self.model.q_net(obs)
                    self.logger.record("debug/q_value_mean", q_values.mean().item())
                    self.logger.record("debug/q_value_max", q_values.max().item())
                    self.logger.record("debug/q_value_min", q_values.min().item())
                    self.logger.record("debug/q_value_std", q_values.std().item())

        # ── Policy parameter norm (valid during callbacks) ───────────────
        total_norm = 0.0
        for p in self.model.policy.parameters():
            total_norm += p.detach().norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        self.logger.record("debug/param_norm", total_norm)

        # ── Exploration rate (DQN) ────────────────────────────────────────
        if hasattr(self.model, "exploration_rate"):
            self.logger.record("debug/exploration_rate", self.model.exploration_rate)

        # ── Buffer fill level (DQN) ───────────────────────────────────────
        if hasattr(self.model, "replay_buffer"):
            fill = self.model.replay_buffer.size() / self.model.replay_buffer.buffer_size
            self.logger.record("debug/replay_buffer_fill", fill)

        self.logger.dump(step=self.num_timesteps)
        return True
```

---

## Post-Hoc Plots with matplotlib

### Smooth Reward Curve

```python
"""plot_training.py — smooth and plot reward curves from SB3 monitor logs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_monitor_csv(log_dir: str) -> pd.DataFrame:
    """Load and concatenate all monitor.csv files from a VecMonitor log dir."""
    dfs = []
    for csv_path in Path(log_dir).rglob("*.monitor.csv"):
        df = pd.read_csv(csv_path, skiprows=1)  # skip header comment
        dfs.append(df)
    if not dfs:
        raise FileNotFoundError(f"No monitor CSV files found in {log_dir}")
    return pd.concat(dfs, ignore_index=True).sort_values("t")


def smooth(values: np.ndarray, window: int = 100) -> np.ndarray:
    """Exponential moving average smoothing."""
    smoothed = np.zeros_like(values, dtype=float)
    alpha = 2.0 / (window + 1)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = alpha * values[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed


def plot_reward_curve(
    log_dirs: dict[str, str],
    title: str = "Training Reward",
    save_path: str | None = None,
    window: int = 100,
) -> None:
    """
    Plot smoothed reward curves for one or more runs.

    :param log_dirs: Dict mapping label → log directory path.
    :param title: Plot title.
    :param save_path: If given, save figure to this path.
    :param window: EMA smoothing window.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    colours = plt.cm.tab10.colors

    for i, (label, log_dir) in enumerate(log_dirs.items()):
        df = load_monitor_csv(log_dir)
        rewards = df["r"].values
        episodes = np.arange(len(rewards))
        smoothed = smooth(rewards, window)

        colour = colours[i % len(colours)]
        ax.plot(episodes, rewards, alpha=0.15, color=colour)
        ax.plot(episodes, smoothed, label=label, color=colour, linewidth=2)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_reward_curve(
        {
            "DQN": "./logs/dqn_monitor",
            "PPO": "./logs/ppo_monitor",
        },
        title="Breakout — DQN vs PPO",
        save_path="results/breakout_comparison.png",
        window=50,
    )
```

### Learning Curve from TensorBoard Logs

```python
"""plot_tensorboard.py — parse TensorBoard event files and plot."""
from pathlib import Path
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_tb_scalar(log_dir: str, tag: str) -> tuple[list[int], list[float]]:
    """Load a scalar tag from a TensorBoard event file."""
    ea = EventAccumulator(log_dir)
    ea.Reload()
    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values


def plot_tb_comparison(
    runs: dict[str, str],
    tag: str = "rollout/ep_rew_mean",
    title: str = "Episode Reward",
    save_path: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, log_dir in runs.items():
        steps, values = load_tb_scalar(log_dir, tag)
        ax.plot(steps, values, label=label, linewidth=2)

    ax.set_xlabel("Timesteps")
    ax.set_ylabel(tag)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    plot_tb_comparison(
        runs={
            "DQN": "./tb_logs/DQN_1",
            "PPO": "./tb_logs/PPO_1",
        },
        tag="rollout/ep_rew_mean",
        title="Breakout Training — DQN vs PPO",
        save_path="results/tb_comparison.png",
    )
```

---

## Q-Value Distribution Plot

```python
"""plot_qvalues.py — histogram of Q-values over time."""
import torch
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack


def plot_q_distribution(model_path: str, game: str, n_samples: int = 1000) -> None:
    env = make_atari_env(
        f"ALE/{game}-v5", n_envs=1, seed=0, env_kwargs={"frameskip": 1}
    )
    env = VecFrameStack(env, n_stack=4)
    model = DQN.load(model_path, env=env, device="auto")

    obs = env.reset()
    q_values_list = []

    for _ in range(n_samples):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, device=model.device)
            q_vals = model.q_net(obs_tensor)
            q_values_list.append(q_vals.cpu().numpy().flatten())
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)
        if done[0]:
            obs = env.reset()

    import numpy as np
    all_q = np.concatenate(q_values_list)

    plt.figure(figsize=(8, 5))
    plt.hist(all_q, bins=50, edgecolor="black", alpha=0.7)
    plt.xlabel("Q-value")
    plt.ylabel("Count")
    plt.title(f"Q-value Distribution — {game}")
    plt.tight_layout()
    from pathlib import Path

    Path("results").mkdir(parents=True, exist_ok=True)
    plt.savefig(f"results/{game.lower()}_q_distribution.png", dpi=150)
    plt.show()
    env.close()
```

---

## Visualization Checklist

- [ ] TensorBoard running during training (`tensorboard --logdir ./tb_logs/`)
- [ ] `ep_rew_mean` increasing in TensorBoard
- [ ] `train/loss` is finite (not NaN)
- [ ] Custom metrics callback added (Q-values, parameter norms, exploration rate)
- [ ] Post-training reward curve saved to `results/`
- [ ] Comparison plot generated if running multiple algorithms
- [ ] Q-value distribution checked for divergence
