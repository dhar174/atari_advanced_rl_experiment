---
name: evaluate-rl-agent
description: >
  Evaluate a trained Stable-Baselines3 RL agent on Atari: compute mean/std episode
  reward, human-normalized score, record gameplay video, generate a results report,
  and compare multiple model checkpoints side-by-side.
license: MIT
---

# Evaluate RL Agent

## Repository use

Follow [the repository-wide agent instructions](../../../AGENTS.md). Evaluate a
reference checkpoint through the [repo's independent evaluator](../../../README.md#run-the-assault-reference)
with its declared protocol. The stock SB3 and other-game examples below are
diagnostics or comparisons. They do not establish that the existing design or a
dormant mode works.

## Overview

Systematically evaluate a trained Stable-Baselines3 agent on an Atari (or any Gymnasium) environment. This skill covers standard evaluation protocols, human-normalized score computation, video recording, checkpoint comparison, and saving a structured results report.

---

## Basic Evaluation

```python
"""evaluate.py — evaluate a saved model."""
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecFrameStack

# ── Load model and environment ─────────────────────────────────────────────
model = DQN.load("models/best/best_model", device="auto")

eval_env = make_atari_env("ALE/Breakout-v5", n_envs=1, seed=0)
eval_env = VecFrameStack(eval_env, n_stack=4)

# ── Evaluate ───────────────────────────────────────────────────────────────
mean_reward, std_reward = evaluate_policy(
    model,
    eval_env,
    n_eval_episodes=30,
    deterministic=True,
    render=False,
    return_episode_rewards=False,
)
print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
eval_env.close()
```

---

## Detailed Evaluation with Episode Statistics

```python
"""evaluate_detailed.py — per-episode statistics and HNS."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

# ── Human and random baseline scores for common Atari games ───────────────
# Source: Mnih et al. (2015) and Bellemare et al. (2013)
HUMAN_SCORES: dict[str, float] = {
    "Breakout": 31.8,
    "Pong": 9.3,
    "SpaceInvaders": 1652.3,
    "Qbert": 13455.0,
    "Seaquest": 20182.0,
    "BeamRider": 16926.5,
    "Asterix": 8503.3,
    "Frostbite": 4334.7,
    "MontezumaRevenge": 4753.3,
}
RANDOM_SCORES: dict[str, float] = {
    "Breakout": 1.7,
    "Pong": -20.7,
    "SpaceInvaders": 148.0,
    "Qbert": 163.9,
    "Seaquest": 68.4,
    "BeamRider": 363.9,
    "Asterix": 210.0,
    "Frostbite": 65.2,
    "MontezumaRevenge": 0.0,
}


def human_normalized_score(game: str, agent_score: float) -> Optional[float]:
    """Compute human-normalized score (HNS) as a percentage."""
    if game not in HUMAN_SCORES or game not in RANDOM_SCORES:
        return None
    human = HUMAN_SCORES[game]
    random = RANDOM_SCORES[game]
    if human == random:
        return None
    return (agent_score - random) / (human - random) * 100.0


def evaluate_model(
    model_path: str,
    game: str,
    n_episodes: int = 30,
    seed: int = 0,
) -> dict:
    model = DQN.load(model_path, device="auto")
    env = make_atari_env(
        f"ALE/{game}-v5",
        n_envs=1,
        seed=seed,
        env_kwargs={"frameskip": 1},
        wrapper_kwargs={"clip_reward": False, "terminal_on_life_loss": False},
    )
    env = VecFrameStack(env, n_stack=4)

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    obs = env.reset()
    episode_reward = 0.0
    episode_length = 0

    while len(episode_rewards) < n_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        episode_reward += float(reward[0])
        episode_length += 1

        if done[0]:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_reward = 0.0
            episode_length = 0
            obs = env.reset()

    env.close()

    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))
    hns = human_normalized_score(game, mean_reward)

    return {
        "model_path": model_path,
        "game": game,
        "n_episodes": n_episodes,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "human_normalized_score": hns,
        "episode_rewards": episode_rewards,
    }


if __name__ == "__main__":
    results = evaluate_model("models/best/best_model", game="Breakout", n_episodes=30)
    print(f"Mean reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    if results["human_normalized_score"] is not None:
        print(f"Human-normalized score: {results['human_normalized_score']:.1f}%")

    Path("results").mkdir(exist_ok=True)
    with open("results/evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/evaluation.json")
```

---

## Record Gameplay Video

```python
"""record_video.py — record agent gameplay as an MP4."""
from pathlib import Path

import gymnasium as gym
import ale_py
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


def record_agent_video(
    model_path: str,
    game: str,
    output_dir: str = "./videos",
    n_episodes: int = 3,
) -> None:
    gym.register_envs(ale_py)

    def make_env():
        env = gym.make(f"ALE/{game}-v5", render_mode="rgb_array")
        env = RecordVideo(
            env,
            video_folder=output_dir,
            episode_trigger=lambda ep: True,   # record every episode
            name_prefix=f"{game.lower()}_eval",
        )
        return env

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    raw_env = make_env()
    env = DummyVecEnv([lambda: raw_env])
    env = VecFrameStack(env, n_stack=4)

    model = DQN.load(model_path, device="cpu")

    obs = env.reset()
    episodes_done = 0
    while episodes_done < n_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)
        if done[0]:
            episodes_done += 1
            obs = env.reset()

    env.close()
    print(f"Videos saved to {output_dir}/")


if __name__ == "__main__":
    record_agent_video("models/best/best_model", game="Breakout", n_episodes=3)
```

---

## Compare Multiple Checkpoints

```python
"""compare_checkpoints.py — evaluate all checkpoints and plot learning curve."""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecFrameStack


def compare_checkpoints(
    checkpoint_dir: str,
    game: str,
    n_eval_episodes: int = 10,
) -> None:
    checkpoint_dir_path = Path(checkpoint_dir)
    checkpoints = sorted(
        checkpoint_dir_path.glob("*.zip"),
        key=lambda p: int(re.search(r"_(\d+)_steps", p.stem).group(1))
        if re.search(r"_(\d+)_steps", p.stem) else 0,
    )

    steps_list: list[int] = []
    rewards_list: list[float] = []

    for ckpt in checkpoints:
        match = re.search(r"_(\d+)_steps", ckpt.stem)
        step = int(match.group(1)) if match else 0

        eval_env = make_atari_env(
            f"ALE/{game}-v5",
            n_envs=1,
            seed=0,
            env_kwargs={"frameskip": 1},
            wrapper_kwargs={"clip_reward": False, "terminal_on_life_loss": False},
        )
        eval_env = VecFrameStack(eval_env, n_stack=4)

        model = DQN.load(str(ckpt), device="auto")
        mean_rew, _ = evaluate_policy(
            model, eval_env, n_eval_episodes=n_eval_episodes, deterministic=True
        )
        eval_env.close()

        steps_list.append(step)
        rewards_list.append(mean_rew)
        print(f"Step {step:>10,}: mean_reward = {mean_rew:.2f}")

    # Plot learning curve
    plt.figure(figsize=(10, 5))
    plt.plot(steps_list, rewards_list, marker="o")
    plt.xlabel("Training Steps")
    plt.ylabel("Mean Episode Reward (10 episodes)")
    plt.title(f"Learning Curve — {game}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"results/{game.lower()}_learning_curve.png", dpi=150)
    plt.show()
    print("Learning curve saved.")


if __name__ == "__main__":
    compare_checkpoints("models/checkpoints", game="Breakout")
```

---

## Evaluation Protocols

| Protocol | Config | Use When |
|---|---|---|
| Deterministic | `deterministic=True` | Standard benchmark reporting |
| Stochastic | `deterministic=False` | Assessing policy entropy / robustness |
| No-op starts | `noop_max=30` (default in `AtariPreprocessing`) | DeepMind paper protocol |
| Sticky actions | `repeat_action_probability=0.25` | ALE2 / modern benchmark |
| Human-normalized | See `human_normalized_score()` | Cross-game comparison |

---

## Evaluation Checklist

- [ ] Using a held-out eval seed (different from training seed)
- [ ] Evaluating over ≥ 20 episodes for statistical reliability
- [ ] Using `deterministic=True` for benchmark reporting
- [ ] Frame stacking applied to eval env (same as training env)
- [ ] Results saved to a structured format (JSON / CSV)
- [ ] Human-normalized score computed if comparing to literature
- [ ] Video recorded for qualitative assessment
