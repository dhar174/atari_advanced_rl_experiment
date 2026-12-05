---
name: rl-hyperparameter-tuning
description: >
  Automated hyperparameter search for RL agents using Optuna. Defines sampler spaces
  for DQN, PPO, and other SB3 algorithms, runs parallel trials, prunes bad runs early,
  and exports the best hyperparameter configuration.
license: MIT
---

# RL Hyperparameter Tuning

## Repository use

Follow [the repository-wide agent instructions](../../../AGENTS.md). Tune within
the declared experiment and keep every intended mode available. The stock DQN
and PPO searches below are generic comparisons. Their winning settings are not
defaults for the custom agent, and a pruned trial is not grounds to remove a mode.

## Overview

Use Optuna to efficiently search hyperparameter spaces for Stable-Baselines3 RL agents. This skill covers defining trial samplers, running pruned studies, interpreting results, and exporting the best configuration for a full training run.

---

## Quick Setup

```bash
pip install optuna optuna-dashboard
```

---

## Generic DQN Hyperparameter Search

```python
"""tune_dqn.py — Optuna-based DQN hyperparameter search for Atari."""
from __future__ import annotations

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecFrameStack


GAME               = "Breakout"
N_EVAL_EPISODES    = 10
N_TIMESTEPS        = 500_000    # steps per trial (short for tuning)
EVAL_FREQ          = 50_000
N_TRIALS           = 50
N_JOBS             = 1          # increase if running on multiple cores/GPUs
SEED               = 42


class TrialEvalCallback(EvalCallback):
    """SB3-compatible evaluation callback that reports metrics back to Optuna."""

    def __init__(self, eval_env, trial: optuna.Trial, *args, **kwargs) -> None:
        super().__init__(eval_env, *args, **kwargs)
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        continue_training = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, step=self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return continue_training


def sample_dqn_params(trial: optuna.Trial) -> dict:
    """Define the DQN hyperparameter search space."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "buffer_size": trial.suggest_categorical("buffer_size", [10_000, 50_000, 100_000]),
        "gamma": trial.suggest_categorical("gamma", [0.95, 0.97, 0.99, 0.999]),
        "exploration_fraction": trial.suggest_float("exploration_fraction", 0.05, 0.3),
        "exploration_final_eps": trial.suggest_float("exploration_final_eps", 0.005, 0.1, log=True),
        "target_update_interval": trial.suggest_categorical(
            "target_update_interval", [500, 1000, 5000, 10000]
        ),
        "train_freq": trial.suggest_categorical("train_freq", [1, 4, 8]),
        "learning_starts": trial.suggest_categorical("learning_starts", [10_000, 50_000, 100_000]),
    }


def objective(trial: optuna.Trial) -> float:
    """Objective function: return mean eval reward."""
    params = sample_dqn_params(trial)

    env = make_atari_env(f"ALE/{GAME}-v5", n_envs=4, seed=SEED)
    env = VecFrameStack(env, n_stack=4)
    eval_env = make_atari_env(f"ALE/{GAME}-v5", n_envs=1, seed=SEED + 1)
    eval_env = VecFrameStack(eval_env, n_stack=4)

    eval_cb = TrialEvalCallback(
        eval_env,
        trial,
        eval_freq=max(EVAL_FREQ // 4, 1),
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        verbose=0,
    )

    try:
        model = DQN(
            "CnnPolicy",
            env,
            verbose=0,
            seed=SEED,
            device="auto",
            optimize_memory_usage=True,
            **params,
        )
        model.learn(N_TIMESTEPS, callback=eval_cb, reset_num_timesteps=True)
        if eval_cb.is_pruned:
            raise optuna.TrialPruned()

        mean_reward, _ = evaluate_policy(
            model, eval_env, n_eval_episodes=N_EVAL_EPISODES, deterministic=True
        )
    except optuna.TrialPruned:
        raise
    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        mean_reward = float("-inf")
    finally:
        env.close()
        eval_env.close()

    return mean_reward


if __name__ == "__main__":
    sampler = TPESampler(n_startup_trials=10, seed=SEED)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)

    study = optuna.create_study(
        study_name=f"dqn_{GAME.lower()}",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=f"sqlite:///optuna_{GAME.lower()}.db",
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=N_JOBS, show_progress_bar=True)

    print("\n=== Best Trial ===")
    trial = study.best_trial
    print(f"  Value (mean reward): {trial.value:.2f}")
    print("  Params:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    # Save best params as JSON
    import json
    with open(f"configs/best_dqn_{GAME.lower()}.json", "w") as f:
        json.dump(trial.params, f, indent=2)
    print(f"\nBest params saved to configs/best_dqn_{GAME.lower()}.json")
```

---

## Generic PPO Hyperparameter Search

```python
"""tune_ppo.py — Optuna PPO search space."""
import optuna
from stable_baselines3 import PPO


def sample_ppo_params(trial: optuna.Trial) -> dict:
    """PPO search space following SB3 zoo recommendations."""
    n_steps = trial.suggest_categorical("n_steps", [64, 128, 256, 512, 1024, 2048])
    n_envs = 8  # fixed
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    # Ensure batch_size divides n_steps * n_envs
    if (n_steps * n_envs) % batch_size != 0:
        raise optuna.TrialPruned(f"batch_size {batch_size} doesn't divide n_steps*n_envs")

    return {
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": trial.suggest_categorical("n_epochs", [1, 5, 10, 20]),
        "gamma": trial.suggest_categorical("gamma", [0.9, 0.95, 0.99, 0.999]),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.1, log=True),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3, 0.4]),
        "gae_lambda": trial.suggest_categorical("gae_lambda", [0.8, 0.9, 0.92, 0.95, 0.98, 1.0]),
        "max_grad_norm": trial.suggest_categorical("max_grad_norm", [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2, 5]),
        "vf_coef": trial.suggest_float("vf_coef", 0.1, 1.0),
    }
```

---

## Visualize Optuna Study Results

```python
"""plot_optuna.py — export Optuna visualizations as self-contained HTML files."""
from pathlib import Path

import optuna
import optuna.visualization as vis

study = optuna.load_study(
    study_name="dqn_breakout",
    storage="sqlite:///optuna_breakout.db",
)

Path("results").mkdir(parents=True, exist_ok=True)

# Parallel coordinate plot (shows parameter interactions)
fig = vis.plot_parallel_coordinate(study)
fig.write_html("results/optuna_parallel.html")

# Hyperparameter importances
fig = vis.plot_param_importances(study)
fig.write_html("results/optuna_importances.html")

# Optimisation history
fig = vis.plot_optimization_history(study)
fig.write_html("results/optuna_history.html")

print("HTML plots saved to results/")
```

```bash
# Or use the Optuna Dashboard for interactive exploration
optuna-dashboard sqlite:///optuna_breakout.db
```

---

## Load and Apply Best Hyperparameters

```python
"""train_with_best_params.py — apply tuned hyperparameters to full run."""
import json
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList

# Load best params
with open("configs/best_dqn_breakout.json") as f:
    best_params = json.load(f)

print("Best hyperparameters:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

# Full training run with best params
env = make_atari_env("ALE/Breakout-v5", n_envs=8, seed=42)
env = VecFrameStack(env, n_stack=4)
eval_env = make_atari_env("ALE/Breakout-v5", n_envs=1, seed=0)
eval_env = VecFrameStack(eval_env, n_stack=4)

model = DQN(
    "CnnPolicy",
    env,
    verbose=1,
    seed=42,
    device="auto",
    optimize_memory_usage=True,
    tensorboard_log="./tb_logs/best/",
    **best_params,
)

callbacks = CallbackList([
    EvalCallback(eval_env, best_model_save_path="./models/best_tuned/",
                 eval_freq=250_000 // 8, n_eval_episodes=20, verbose=1),
    CheckpointCallback(save_freq=500_000 // 8, save_path="./models/ckpts/", verbose=1),
])

model.learn(total_timesteps=10_000_000, callback=callbacks, progress_bar=True)
model.save("models/dqn_breakout_tuned_final")
```

---

## Hyperparameter Tuning Checklist

- [ ] N_TIMESTEPS per trial is large enough to differentiate good from bad params
- [ ] `N_TRIALS` ≥ 30 for reliable TPE estimates
- [ ] Study stored in SQLite (`storage=`) so it can be resumed if interrupted
- [ ] Parallel coordinate and importance plots reviewed before final run
- [ ] Best config saved to `configs/` for reproducibility
- [ ] Final training run uses same seed as tuning for fair comparison
- [ ] `EvalCallback` present during tuning to catch catastrophic failures early
