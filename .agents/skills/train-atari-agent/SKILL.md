---
name: train-atari-agent
description: >-
  Runs reproducible Atari training and resume workflows in this repository via
  the pinned Assault feedforward reference CLI (`python -m atari_rl run` and
  `resume`), periodic recovery checkpoints, and the native recurrent CPU
  diagnostic. Use when launching Gate 0 smoke or reference runs, saving or
  restoring learner/replay/RNG checkpoints, or comparing against stock SB3
  DQN, PPO, or QR-DQN recipes.
---

# Train Atari Agent

Follow [AGENTS.md](../../../AGENTS.md) and the
[acceptance gates](../../../reports/04_EXPERIMENTS_AND_ACCEPTANCE.md). Keep the
pinned Assault feedforward reference reproducible and preserve all intended
modes in [docs/feature-inventory.md](../../../docs/feature-inventory.md).

## Pinned Assault Reference Runs (Gate 0)

Use a **new** `--output` directory for every run. Both protocols share the
pinned ROM digest in [configs/assault.toml](../../../configs/assault.toml);
`legacy` disables sticky actions (`0.0`) and `modern` sets `0.25`.

```sh
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-1
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-2
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol modern --budget smoke --seed 42 --output runs/gate0-modern-1
```

- Use `--budget reference` for the full reference decision horizon.
- Add `--tensorboard` after `uv sync --locked --extra diagnostics`.
- Add `--profile` (with optional `--profile-warmup-rollouts`,
  `--profile-rollouts`, `--profile-operators`) to write `profile.json`.

## Learner State, Periodic Checkpointing, and Resume

- Save inspectable state with `--save-learner-state` (v1), plus
  `--save-replay-state` (v2) and `--save-continuation-state` (v3).
- Save periodic v3 recovery bundles on a local Linux filesystem (including WSL
  Linux storage, not Windows mounts or network sync):

  ```sh
  uv run --frozen python -m atari_rl run \
    --config configs/assault.toml --protocol legacy --budget smoke --seed 42 \
    --checkpoint-every-decisions 16 --checkpoint-keep 3 --checkpoint-on-interrupt \
    --output runs/assault-recovery
  ```

- Resume into a **new** output directory with `learner_resume` (v3 + intact
  replay) or `weights_restart` (v1–v3 online weights). `exact_simulator_resume`
  is rejected for both Assault protocols:

  ```sh
  uv run --frozen python -m atari_rl resume \
    --from runs/assault-recovery/checkpoints/latest.json --mode learner_resume \
    --output runs/assault-resumed
  ```

## Native Recurrent CPU Diagnostic

For the SB3-free recurrent lifecycle check (synthetic CPU diagnostic only, not
Atari or full P1 evidence), see
[docs/recurrent-learner.md](../../../docs/recurrent-learner.md):

```sh
out=$(mktemp -d)
uv run --frozen python tests/recurrent_smoke.py save configs/recurrent_smoke.toml "$out/state.pt"
uv run --frozen python tests/recurrent_smoke.py restore configs/recurrent_smoke.toml "$out/state.pt"
```

## Validation

- Each `run` or `resume` exits `0` and writes `manifest.json`, `checkpoint.zip`,
  and the independent evaluation receipt in its output directory.
- Interrupted runs saved with `--checkpoint-on-interrupt` exit `130` and leave
  evaluation pending.
- Recurrent `restore` exits `0` and matches the recorded third-step state and
  loss.

## Generic SB3 Reference

For standalone Breakout DQN, PPO, and QR-DQN comparison scripts (which do
**not** certify the repository's feedforward or recurrent paths), see
[generic-sb3-training.md](./references/generic-sb3-training.md).
