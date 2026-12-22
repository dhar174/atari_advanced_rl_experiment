---
name: rl-hyperparameter-tuning
description: >-
  Runs Optuna-based hyperparameter searches and pruning studies for generic
  Stable-Baselines3 DQN and PPO comparison baselines, and exports best-trial
  configurations and visualizations. Use when tuning comparison baselines with
  Optuna or designing controlled experiments while preserving all custom agent
  modes.
---

# RL Hyperparameter Tuning

Follow [AGENTS.md](../../../AGENTS.md) and the
[acceptance gates](../../../reports/04_EXPERIMENTS_AND_ACCEPTANCE.md). Tune only
within a declared experiment and keep every intended mode available. Winning
stock DQN/PPO settings are **not** defaults for the custom agent, and pruned
trials are never grounds to remove or disable a mode.

## Workflow

1. Check environment isolation: `optuna` and `optuna-dashboard` are **not** in
   this repository's locked [pyproject.toml](../../../pyproject.toml) /
   [uv.lock](../../../uv.lock). Do not modify the lockfile for ad-hoc generic
   searches; use a separate scratch virtual environment instead.
2. Follow the generic Optuna DQN, PPO, visualization, and apply-best-params
   scripts in
   [generic-optuna-tuning.md](./references/generic-optuna-tuning.md).
3. Persist every study in SQLite (`storage=`) so interrupted sweeps can resume,
   and save exported configs outside pinned reference configs
   (`configs/assault.toml`, `configs/advanced_model.toml`,
   `configs/recurrent_smoke.toml`).
4. Label any tuned run with its exact environment, protocol (`legacy` vs
   `modern`), seed, and decision budget. Re-evaluate promoted checkpoints with
   the repository's independent evaluator or declared Gate 3 protocol rather
   than relying on callback rewards.

## Validation

- Confirm `pyproject.toml`, `uv.lock`, and pinned TOML configs remain unchanged
  unless the user explicitly requested updating them.
- Verify the SQLite study contains completed trials (`N_TRIALS >= 30` for
  reliable TPE estimates) and that `EvalCallback` runs cleanly.
- Record exported parameter JSON, seed, and evaluation protocol alongside any
  comparison report.
