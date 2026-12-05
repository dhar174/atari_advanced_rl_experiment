# GitHub Copilot Instructions

## Project Overview

This repository contains a custom Atari-playing reinforcement learning agent built with PyTorch, Stable-Baselines3, and OpenAI Gymnasium. The goal is to experiment with advanced RL techniques — including custom neural network architectures, reward shaping, and algorithm modifications — to push performance on Atari benchmark games.

## Experimental Research Guardrails

- Treat the repository as an **experimental research codebase**, not a generic production app.
- Follow [the repository-wide agent instructions](../AGENTS.md) and the [feature preservation rule](../README.md#feature-preservation). Preserve and repair existing experimental capabilities and modes, including dormant and broken ones.
- Do **not** simplify the full design or drop, disable, or mark an existing feature unsupported to pass a correctness or resource gate. Labeled baselines and ablations are comparisons only.
- When improving code, optimize **within** the architecture's research goals and theoretical motivation.
- If a design seems unusual, assume it may be intentional for experimentation; document trade-offs and proposed alternatives instead of silently flattening it into a standard baseline.

---

## Stack & Key Libraries

| Library | Role |
|---|---|
| **PyTorch** | Neural network construction, custom policies, loss functions |
| **Stable-Baselines3 (SB3)** | Algorithm implementations (DQN, PPO, A2C, SAC, TD3, …) |
| **OpenAI Gymnasium** | Environment interface (`gymnasium`, `ale-py`) |
| **Stable-Baselines3 Contrib** | Extra algorithms (TQC, QRDQN, RecurrentPPO, …) |
| **Optuna** | Hyperparameter search |
| **TensorBoard** | Training visualization |
| **NumPy / Matplotlib** | Data manipulation and plotting |

---

## Code Conventions

### Python Style
- Use Python 3.10+; prefer type hints on all function signatures.
- Follow PEP 8. Lines ≤ 100 characters.
- Use f-strings for string formatting.
- Prefer dataclasses or `TypedDict` for structured configuration objects.

### PyTorch
- Keep tensor operations on the correct device; always call `.to(device)` explicitly.
- Use `torch.no_grad()` blocks during inference / evaluation.
- Prefer `nn.Module` subclasses for all custom networks; implement `forward()`.
- Use `register_buffer` for non-parameter tensors that belong to a module.

### Stable-Baselines3
- Subclass `BaseFeaturesExtractor` for custom CNN / MLP feature extractors.
- Pass `policy_kwargs` dicts to algorithms, not hard-coded architecture strings.
- Use `EvalCallback` and `CheckpointCallback` in every training run.
- Prefer the `VecEnv` / `SubprocVecEnv` wrappers when running multiple envs in parallel.

### Gymnasium / Atari
- Always apply the standard Atari preprocessing wrappers unless intentionally testing raw observations:
  - `AtariWrapper` (SB3) or equivalent `NoopResetEnv → MaxAndSkipEnv → EpisodicLifeEnv → FireResetEnv → WarpFrame → ClipRewardEnv` chain.
  - When wrapping an `ALE/<game>-v5` environment, construct the base environment with `frameskip=1` so frame skipping is applied exactly once.
- Specify `render_mode="rgb_array"` during evaluation for video capture.
- Use `gymnasium.make("ALE/<game>-v5")` (ALE interface) rather than the deprecated `gym` package.

### Reproducibility
- Always set seeds: `random.seed`, `np.random.seed`, `torch.manual_seed`, and `env.reset(seed=…)`.
- Log the full hyperparameter config at the start of every run.

### File Structure
```
.
├── agents/          # Custom SB3 algorithm subclasses / wrappers
├── configs/         # Hyperparameter YAML/JSON configs
├── envs/            # Custom environment wrappers and preprocessing
├── models/          # PyTorch nn.Module definitions (feature extractors, heads)
├── scripts/         # Training, evaluation, and utility entry-point scripts
├── notebooks/       # Analysis and visualization notebooks
├── tests/           # Unit and integration tests (pytest)
└── .github/         # Copilot agents, skills, and workflow configs
```

---

## Copilot Agent & Skill Usage

| Task | Recommended Asset |
|---|---|
| Implement or modify a custom PyTorch policy | `rl-pytorch-expert` agent |
| Configure / tune SB3 algorithms or wrappers | `sb3-gymnasium-specialist` agent |
| Train an Atari agent end-to-end | `atari-agent-trainer` agent + `train-atari-agent` skill |
| Debug diverging loss or poor reward | `rl-debugger` agent |
| Search latest RL research for ideas | `rl-experiment-researcher` agent |
| Set up the Python/CUDA/ROM environment | `setup-rl-environment` skill |
| Evaluate a saved model and produce metrics | `evaluate-rl-agent` skill |
| Tune hyperparameters with Optuna | `rl-hyperparameter-tuning` skill |
| Produce TensorBoard / matplotlib plots | `visualize-rl-training` skill |

---

## Testing

- Run tests with `pytest tests/ -v`.
- Use `pytest-cov` for coverage reports: `pytest --cov=. tests/`.
- Mock environment steps (`unittest.mock`) to avoid needing ROM files in CI.

## Common Pitfalls to Avoid

- **Forgetting frame stacking** — Atari policies typically need 4 stacked frames.
- **Mixing `gym` and `gymnasium`** — use only `gymnasium`; SB3 ≥ 2.0 requires it.
- **Running without `VecNormalize` for continuous action spaces** — normalize observations and rewards.
- **Saving only the policy weights** — save the full model with `model.save()` so hyperparams are preserved.
- **Training without an eval callback** — always monitor reward on a held-out eval env.
