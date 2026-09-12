# RL Verification Gates & Acceptance Protocol

This document defines the 4 mandatory verification gates for `atari_advanced_rl_experiment`, derived directly from `reports/04_EXPERIMENTS_AND_ACCEPTANCE.md`. No code change or experiment may be considered accepted without passing the applicable gate.

---

## Gate 0: Truthful Reference & Environment Manifest

**Objective**: Guarantee that baseline runs and comparison references are fully reproducible and accurately labeled.

- **Mandatory Requirements**:
  1. Generate `run_manifest.json` recording Git commit SHA, environment ID, wrapper ordering, frameskip, frame stack, sticky action probability, and ROM checksums.
  2. Record distinct random seeds for Python, NumPy, PyTorch, and each simulator instance.
  3. Maintain separate training and evaluation environments; never advance training actor state during evaluation.
  4. Explicitly distinguish between interrupted runs, warm restarts from weights, and complete evaluated runs.
- **Pass Condition**: A fresh-process, bounded reference experiment constructs the actual active DQN, logs a valid manifest and checkpoint, and evaluates on a separate evaluation environment.

---

## Gate 1: Adversarial Contract Tests & Toy Oracles

**Objective**: Mathematically prove subsystem correctness before launching expensive GPU training runs.

- **Mandatory Test Suites (`tests/contracts/`)**:
  1. **Shape Adversary Probe**: Test tensors with non-standard dimensions (`B=3, U=5, K=2, A=4, N=7`) and `B=1` to prove zero broadcasting bugs or dimension collapses.
  2. **Recurrent Chronological Oracle**: Verify on a cumulative-state toy environment that modifying future observations produces zero effect on earlier next-state targets.
  3. **Distributional Loss Oracle**: Verify vectorized/chunked pairwise quantile Huber loss against a slow, nested-loop mathematical reference and check autograd against finite differences.
  4. **True n-Step Arithmetic**: Validate reward accumulation across varying step horizons, discount factors, and terminal boundaries.
  5. **Replay Wraparound & Boundary Test**: Test a tiny circular buffer to prove overwritten frames are invalidated and no cross-episode sequence leakage occurs.
  6. **Optimizer Ownership Audit**: Assert that every online parameter belongs to the optimizer exactly once, and zero target or prior parameters receive gradients.
- **Pass Condition**: Full test suite passes deterministically in seconds on CPU/GPU without errors.

---

## Gate 2: Resource Feasibility & Numerics Profiling

**Objective**: Enforce hardware feasibility, memory safety, and training throughput.

- **Mandatory Measurements (`experiments/profiling/`)**:
  1. **Device Memory Headroom**: Profile peak allocated and reserved VRAM under batch size $B=64$ and horizon $u=80$. **Enforce $\ge 20\%$ working-memory headroom** on the target GPU.
  2. **Host RSS Stability**: Guarantee host RAM remains stable without memory leaks across 100,000+ transitions.
  3. **Granular Stage Latency**: Profile median (p50) and tail (p95) latencies across environment stepping, model inference, sequence sampling, and gradient updates.
  4. **Execution Rates**: Record real decisions/sec, learner updates/sec, and effective replay ratio.
  5. **Mixed Precision Stability**: Verify that AMP autocast runs without NaN/Inf gradients or loss scale collapse.
- **Pass Condition**: $\ge 20\%$ VRAM headroom, finite loss and gradients, bounded host RSS, and verified steady-state execution rates.

---

## Gate 3: Controlled Screening Experiments (X01–X12)

**Objective**: Attribute performance gains to specific architectural mechanisms through rigorous treatment comparisons.

- **Screening Game Suite**: Assault, Breakout, Pong, Seaquest, Qbert, Frostbite.
- **Experimental Protocol**:
  1. Run at least 3 independent seeds for early rejection; $\ge 5$ seeds for candidate evaluation.
  2. Predeclare horizon, evaluation cadence, and stopping criteria before training.
  3. Maintain identical wrapper protocols, observation spaces, and seed schedules across control and treatment arms.
  4. Rank configurations over a **Pareto frontier** considering:
     * Mean game return across seeds
     * Real environment interactions required to reach target return
     * GPU-hours and compute energy consumed
     * Inference latency and memory footprint
- **Pass Condition**: Documented Pareto improvement without silent regressions on core tasks.
