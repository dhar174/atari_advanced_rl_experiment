---
name: atari-rl-gate0-recovery
description: >-
  Runs and verifies this repository's Gate 0 Assault reference, versioned
  learner/replay/continuation checkpoints (`learner-state.pt` v1-v3,
  `replay-state.npz`), periodic recovery stores (`checkpoints/latest.json`,
  `checkpoint-events.jsonl`), and `resume` lineage using `uv run --frozen` and
  `scripts/verify_gate0_recovery.py`. Use when running Gate 0 smoke/reference
  checks, validating checkpoint integrity or determinism, or resuming a run.
---

# `atari_rl` Gate 0 & Checkpoint-Recovery Contract

Follow [AGENTS.md](../../../AGENTS.md),
[README.md](../../../README.md#run-the-assault-reference), and
[reports/04_EXPERIMENTS_AND_ACCEPTANCE.md](../../../reports/04_EXPERIMENTS_AND_ACCEPTANCE.md).
The pinned Assault runner is the feedforward reference—passing Gate 0 does
**not** certify the full recurrent QR-DQN design.

## Environment & Dependencies

- Authoritative lock: `uv sync --locked` (Python `3.11.17`, `torch==2.5.1+cpu`).
- Pinned mirror: [requirements.txt](./requirements.txt).
- Always invoke commands with `uv run --frozen` and write every run to a **new**
  `--output` directory on a local Linux filesystem (never Windows mounts or
  network sync for recovery stores).

## Gate 0 Reference Workflow

1. Run the three Gate 0 smoke checks (`legacy` sticky `0.0` twice for
   determinism, `modern` sticky `0.25` once):

   ```sh
   uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-1
   uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-2
   uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol modern --budget smoke --seed 42 --output runs/gate0-modern-1
   ```

2. Verify receipts, SHA-256 digests, counter schema v1, and exact `legacy`
   determinism:

   ```sh
   uv run --frozen python .agents/skills/atari-rl-gate0-recovery/scripts/verify_gate0_recovery.py \
     --run-dir runs/gate0-legacy-1 --run-dir runs/gate0-legacy-2 --compare-determinism
   uv run --frozen python .agents/skills/atari-rl-gate0-recovery/scripts/verify_gate0_recovery.py \
     --run-dir runs/gate0-modern-1
   ```

## Learner State, Periodic Recovery & Resume

1. Save a version 3 learner + replay + continuation bundle with periodic
   recovery boundaries:

   ```sh
   uv run --frozen python -m atari_rl run \
     --config configs/assault.toml --protocol legacy --budget smoke --seed 42 \
     --save-learner-state --save-replay-state --save-continuation-state \
     --checkpoint-every-decisions 16 --checkpoint-keep 3 --checkpoint-on-interrupt \
     --output runs/assault-recovery
   ```

2. Verify the run, `learner-state.pt` (`weights_only=True`, ZIP `*/data.pkl`
   only, no `*/constants.pkl`), `replay-state.npz` (streaming header + CRC
   check with `allow_pickle=False`), `checkpoints/latest.json`, and
   `checkpoint-events.jsonl`:

   ```sh
   uv run --frozen python .agents/skills/atari-rl-gate0-recovery/scripts/verify_gate0_recovery.py \
     --run-dir runs/assault-recovery --check-recovery
   ```

   Pass `--allow-incomplete` when inspecting an interrupted run (exit `130`).

3. Resume into a **new** output directory (`learner_resume` requires v3 +
   saved replay; `weights_restart` accepts v1–v3; `exact_simulator_resume` is
   rejected for both Assault protocols):

   ```sh
   uv run --frozen python -m atari_rl resume \
     --from runs/assault-recovery/checkpoints/latest.json --mode learner_resume \
     --output runs/assault-resumed
   uv run --frozen python .agents/skills/atari-rl-gate0-recovery/scripts/verify_gate0_recovery.py \
     --run-dir runs/assault-resumed --resume-parent runs/assault-recovery
   ```

## Contract Summary

- `manifest.json` (`schema_version: 1`): links `training.checkpoint`
  (`checkpoint.zip`), `evaluation` (`evaluation.json`), and optional
  `training.learner_checkpoint` (`learner-state.pt`) by single-segment filename
  and SHA-256.
- `learner-state.pt`: v1 = networks + Adam + counters; v2 = v1 +
  `replay-state.npz` (`layout: sb3_uniform_one_step`, uniform sampler);
  v3 = v2 (optional) + Python/NumPy MT19937/Torch CPU/action-space PCG64 RNG
  and schedule state.
- `checkpoints/latest.json` (`schema_version: 1`): non-symlink directory
  `checkpoint-XXXXXX`, matching `manifest_sha256`, `run_id`, `checkpoint_id`.
- `verify_gate0_recovery.py` accepts `--json` for machine-readable output and
  exits non-zero on any contract violation.
