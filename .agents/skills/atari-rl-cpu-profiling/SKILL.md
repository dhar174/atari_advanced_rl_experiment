---
name: atari-rl-cpu-profiling
description: >-
  Profiles and validates CPU PyTorch runs in this repository, covering
  `profile.json`, `operators.json`, `--attention-dispatch` receipts,
  TensorBoard `counters/whole_training/` and `counters/steady_state/` metrics
  (with `time/fps` suppressed), and SB3-free recurrent smoke checks. Use when
  profiling Assault reference runs, inspecting attention dispatch, verifying
  counter math, or preparing R13/R15 baselines.
---

# CPU PyTorch Profiling & Telemetry Contract

Follow [AGENTS.md](../../../AGENTS.md),
[README.md](../../../README.md#profile-the-pinned-training-run), and
[reports/04_EXPERIMENTS_AND_ACCEPTANCE.md](../../../reports/04_EXPERIMENTS_AND_ACCEPTANCE.md).
CPU Assault reference profiles and reduced recurrent checks **never** establish
CUDA kernel speedups, peak GPU VRAM headroom, or full P1 acceptance.

## Environment & Dependencies

- Authoritative lock (includes `tensorboard==2.21.0`, `matplotlib==3.11.2`,
  `seaborn==0.13.2`): `uv sync --locked --extra diagnostics`.
- Pinned mirror: [requirements.txt](./requirements.txt).

## Pinned Reference Profile, Operators & TensorBoard Counters

1. Run a bounded CPU profile with operator tracing and TensorBoard counters:

   ```sh
   uv run --locked --extra diagnostics python -m atari_rl run \
     --config configs/assault.toml --protocol legacy --budget smoke --seed 42 \
     --profile --profile-operators --tensorboard --output runs/profile-smoke
   ```

   Defaults: `--profile-warmup-rollouts 2`, `--profile-rollouts 6`,
   `--profile-min-headroom-percent 20`. Operator tracing requires one lane,
   `train_freq <= 4`, one update, and `batch_size <= 32`.

2. Capture bounded attention heatmaps and single-sample dispatch comparison
   (outputs must be outside `--run-dir`; 64 MiB ceiling, up to 8 samples;
   `--attention-dispatch` requires exactly one `--attention-at` sample):

   ```sh
   uv run --locked --extra diagnostics python -m atari_rl evaluate \
     --run-dir runs/profile-smoke --output runs/attention-eval.json \
     --attention-output runs/attention-maps --attention-at 0:0 \
     --attention-scale all --attention-heads 0,3 --attention-dispatch
   ```

3. Verify `profile.json`, `operators.json`, `attention.json`,
   `attention-dispatch.json`, and TensorBoard scalar contracts:

   ```sh
   uv run --locked --extra diagnostics python .agents/skills/atari-rl-cpu-profiling/scripts/verify_profile_contract.py \
     --run-dir runs/profile-smoke --require-operators \
     --attention-index runs/attention-maps/attention.json \
     --tb-dir runs/profile-smoke --require-tb
   ```

   Without `--extra diagnostics`, omit `--tb-dir --require-tb` (the verifier
   reports TensorBoard as `skipped` when `tensorboard` is not installed).

## Native Recurrent / C7-C10 CPU Diagnostics (SB3-Free)

For CPU checks of the native recurrent QR-DQN model without importing SB3
(labeled strictly as synthetic diagnostics, not Atari score evidence):

```sh
out=$(mktemp -d)
uv run --frozen python tests/advanced_smoke.py save LSTM "$out/advanced.pt"
uv run --frozen python tests/advanced_smoke.py restore LSTM "$out/advanced.pt"
uv run --frozen python tests/recurrent_smoke.py save configs/recurrent_smoke.toml "$out/state.pt"
uv run --frozen python tests/recurrent_smoke.py restore configs/recurrent_smoke.toml "$out/state.pt"
```

## Contract Summary

- `profile.json` (`schema_version: 1`): linked via `training.profile` SHA-256;
  uses `perf_counter_ns`, excludes evaluation, lists all 24 `STAGES`, marks
  recurrent/quantile stages `not_applicable` on the feedforward reference and
  `host_to_device` `not_applicable` on CPU, and satisfies
  `unattributed_ns == wall_ns - sum(exclusive_ns)`.
- `operators.json` (`<= 2 MiB`): linked via `profile.operators` SHA-256;
  reports `device_timing_status: "not_applicable_on_cpu"` on CPU and canonical
  `self_attention_dispatch` backend labels.
- `attention.json` (`schema_version: 1`, `index_origin: 0`): `<= 64 MiB` dense
  and retained ceilings, `<= 8` samples, row-major token ordering, PNG SHA-256s,
  and optional `attention-dispatch.json` (`<= 2 MiB`, finite `output_agreement`).
- TensorBoard: logs named rates under `counters/whole_training/` and
  `counters/steady_state/` only; generic `time/fps` is suppressed by
  `LossLogger.record`.
- `verify_profile_contract.py` supports `--json` and exits non-zero on any
  contract violation.
