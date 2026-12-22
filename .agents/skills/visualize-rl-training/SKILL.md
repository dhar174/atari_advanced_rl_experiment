---
name: visualize-rl-training
description: >-
  Visualizes RL training metrics, counter-based telemetry, and bounded
  attention maps using TensorBoard and matplotlib. Use when inspecting
  `counters/whole_training/` or `counters/steady_state/` TensorBoard scalars,
  generating attention heatmaps from saved checkpoints, profiling runs, or
  plotting comparison curves from SB3 monitor logs.
---

# Visualize RL Training

Follow [AGENTS.md](../../../AGENTS.md). Label every plot with the actual
configuration, model width, and protocol (`legacy` vs `modern`) it represents.
Generic SB3 plots or reduced diagnostic runs do not establish that the full
recurrent design works.

## Repository Diagnostics Workflow

1. Install the optional locked diagnostics extra (`tensorboard`, `matplotlib`,
   `seaborn`):

   ```sh
   uv sync --locked --extra diagnostics
   ```

2. Record TensorBoard metrics during a reference run (writes named metrics
   under `counters/whole_training/` and `counters/steady_state/`, with no
   generic `time/fps`):

   ```sh
   uv run --frozen python -m atari_rl run \
     --config configs/assault.toml --protocol legacy --budget smoke --seed 42 \
     --tensorboard --output runs/assault-tb
   ```

   Launch TensorBoard against the run's log directory:

   ```sh
   uv run --locked --extra diagnostics tensorboard --logdir runs/assault-tb --port 6006
   ```

3. For bounded attention heatmaps from a completed checkpoint (write output
   outside the run directory; up to 8 `--attention-at` samples, 64 MiB ceiling):

   ```sh
   uv run --locked --extra diagnostics python -m atari_rl evaluate \
     --run-dir runs/assault-tb --output runs/attention-eval.json \
     --attention-output runs/attention-maps --attention-at 0:0 \
     --attention-scale all --attention-heads 0,3
   ```

   See [counter definitions](../../../README.md#training-and-evaluation-counters)
   and [attention visualization](../../../README.md#bounded-attention-visualization)
   for tensor layouts and index semantics. Note that attention heatmaps show one
   forward pass and do not establish action causality.

## Validation

- TensorBoard loads cleanly and displays `counters/whole_training/` and
  `counters/steady_state/` tags (verify values are finite).
- Attention evaluation exits `0` and writes its index JSON and heatmap files
  outside `--run-dir`; check the index for unreached samples or budget skips.
- Every exported figure states the exact run config, protocol, seed, and
  diagnostic/reference label.

## Generic SB3 Reference

For standalone SB3 TensorBoard tags, `DetailedMetricsCallback`, `monitor.csv`
smoothing, `EventAccumulator` plotting, and Q-value histogram scripts, see
[generic-sb3-visualization.md](./references/generic-sb3-visualization.md).
