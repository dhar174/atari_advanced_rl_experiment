---
name: evaluate-rl-agent
description: >-
  Evaluates saved Atari RL checkpoints through this repository's independent
  evaluator (`python -m atari_rl evaluate`) with declared protocols, action
  modes, and optional bounded attention capture. Also provides generic SB3
  evaluation, human-normalized score (HNS), video recording, and checkpoint
  comparison examples when requested as diagnostics.
---

# Evaluate RL Agent

Follow [AGENTS.md](../../../AGENTS.md) and the
[evaluator documentation](../../../README.md#evaluate-a-saved-checkpoint).
Evaluate reference checkpoints through the repository's independent evaluator
under their declared protocol; stock SB3 or other-game scripts are diagnostics
or comparisons only.

## Repository Evaluation

The evaluator reads `checkpoint.zip` via `training.checkpoint` in
`manifest.json`, measures unclipped extrinsic return without life-loss
termination, and records game-over versus time-limit termination. Write every
receipt to a **new** output file path.

1. Deterministic evaluation:

   ```sh
   uv run --frozen python -m atari_rl evaluate \
     --run-dir runs/gate0-legacy-1 --episodes 1 \
     --action-mode deterministic --output runs/gate0-legacy-1/reevaluation.json
   ```

2. Stochastic epsilon-greedy evaluation (label separately from deterministic
   results):

   ```sh
   uv run --frozen python -m atari_rl evaluate \
     --run-dir runs/gate0-legacy-1 --episodes 1 \
     --action-mode stochastic --output runs/gate0-legacy-1/reevaluation-stochastic.json
   ```

3. Optional bounded attention diagnostics (requires the `diagnostics` extra;
   write output directory and receipt outside the original run directory):

   ```sh
   uv run --locked --extra diagnostics python -m atari_rl evaluate \
     --run-dir runs/gate0-legacy-1 --output runs/attention-eval.json \
     --attention-output runs/attention-maps --attention-at 0:0 \
     --attention-scale all --attention-heads 0,3
   ```

   Pass `--attention-dispatch` to compare actual dispatch for one sample.

## Validation

- The evaluator exits `0` and writes the requested JSON receipt containing the
  counter schema version 1 window, unclipped episode returns, and termination
  reasons.
- Confirm the output path was newly created and matches the declared
  `--action-mode` and protocol (`legacy` vs `modern`).
- When capturing attention, inspect the generated index JSON for unreached
  samples or over-budget captures (each dense weight call and retained CPU map
  has a 64 MiB ceiling).

## Generic SB3 Reference

For standalone `evaluate_policy`, human-normalized score (HNS), `RecordVideo`,
and multi-checkpoint plotting scripts (diagnostics/comparisons only), see
[generic-sb3-evaluation.md](./references/generic-sb3-evaluation.md).
