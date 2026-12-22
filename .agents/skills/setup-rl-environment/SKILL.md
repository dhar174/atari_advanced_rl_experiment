---
name: setup-rl-environment
description: >-
  Sets up and verifies the pinned Python 3.11 RL development environment for this
  repository using uv, PyTorch CPU, Gymnasium, ALE Atari ROMs, and pytest. Use
  when bootstrapping a fresh machine or container, syncing locked dependencies,
  installing optional diagnostics (TensorBoard, matplotlib, seaborn), or
  troubleshooting ROM and environment setup issues.
---

# Set Up RL Environment

Follow [AGENTS.md](../../../AGENTS.md) and the
[pinned Assault reference instructions](../../../README.md#run-the-assault-reference).
Use the checked-in [.python-version](../../../.python-version),
[pyproject.toml](../../../pyproject.toml), and [uv.lock](../../../uv.lock) for
all repository work. Do not replace them with unpinned `pip` or conda configs.

## Steps

1. Sync the locked Linux x86-64 Python 3.11.17 CPU environment:

   ```sh
   uv sync --locked
   ```

   Include optional visualization dependencies (`tensorboard`, `matplotlib`,
   `seaborn`) only when running TensorBoard logging or attention plots:

   ```sh
   uv sync --locked --extra diagnostics
   ```

2. Run the fast non-Atari test suite:

   ```sh
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen pytest -m 'not atari' -ra
   ```

3. Run the real ALE/ROM protocol checks:

   ```sh
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen pytest -m atari -ra
   ```

4. To inspect the native PyTorch model construction checks and CPU diagnostic
   without SB3 imports:

   ```sh
   uv run --frozen pytest -q -ra tests/test_advanced_*.py
   ```

## Validation

- `uv sync --locked` exits `0` with Python `3.11.17` in `.venv`.
- Both pytest commands exit `0`; on CPU-only machines, CUDA-only tests in
  `tests/test_operators.py` and `tests/test_resource_telemetry.py` report as
  `SKIPPED`.
- Run `uv run --frozen pytest -ra` (no marker filter) when checking parity with
  [CPU correctness CI](../../../.github/workflows/cpu-correctness.yml).

## Generic SB3 Reference

For standalone, unpinned conda/venv/`pip`/CUDA/AutoROM examples and a generic
`validate_env.py` script (which do **not** replace `uv.lock` or certify the
custom agent), see [generic-sb3-setup.md](./references/generic-sb3-setup.md).
