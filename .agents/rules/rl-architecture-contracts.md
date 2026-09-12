# RL Architecture & Tensor Contracts

This document codifies the mandatory architectural rules and tensor contracts for `atari_advanced_rl_experiment`, derived directly from `reports/01_NOTEBOOK_AUDIT.md` and `reports/03_ARCHITECTURE_SPEC_AND_ADRS.md`.

---

## 1. Zero Accidental Tensor Broadcasting

All tensor operations across encoders, memory, heads, and loss functions must adhere to strict, explicit dimensionality contracts. Never rely on implicit right-alignment or shape coincidences:

| Object | Canonical Shape | Invariants & Rules |
| :--- | :--- | :--- |
| **Observation Batch** | `[B, b+u+n, C, H, W]` | $C=4$, $H=84, W=84$. $b$: burn-in, $u$: learning steps, $n$: return horizon. Explicit padding. |
| **Recurrent Hidden State** | `(h, c)` each `[layers, B, H_mem]` | PyTorch LSTM layout. Never allow `[B, 1, H]` batch-layer axis swaps. |
| **Reset / Validity Masks** | `[B, b+u+n]` | Applied before observation enters memory. Zero memory across episode resets. |
| **Quantile Representations** | `[B, time, K, A, N]` | $K$: bootstrap heads, $A$: discrete actions, $N$: quantiles. Never collapse $K$ and $N$. |
| **Scalar Rewards** | `[B, u, 1, 1]` | Broadcast explicitly over heads ($K$) and quantiles ($N$). |
| **Pairwise Quantile Huber** | `[B, u, K, N_pred, N_target]` | Pair every predicted quantile with every target quantile. Never substitute elementwise loss. |

---

## 2. Replay Memory & Storage Invariants

1. **Frame-Addressed Purity**:
   - The primary storage ring must store unique uint8 frames `[H, W]`, never duplicated sequences or float representations.
   - Sequence reconstruction occurs on-the-fly during batch sampling.
2. **Budget Enforcement**:
   - Buffer memory must not exceed available host RAM: 200,000 frames require ~1.314 GiB; 1,000,000 frames require ~6.57 GiB.
   - Reject any design storing raw long sequences (e.g. the historical 636 GiB trap).
3. **Generation ID Invalidation**:
   - Every frame in the circular buffer must carry a generation ID. Sampled sequence windows must verify that no frame was overwritten during collection.

---

## 3. Recurrent Temporal & Causal Invariants

1. **Pre-Observation State Capture**:
   - The stored sequence state must be the hidden state **immediately preceding** the sequence's first observation, not the state after observation processing.
2. **No Future Target Contamination**:
   - Bootstrap value targets at step $t+n$ must use hidden states computed strictly from observations $\le t+n$. Never seed earlier targets with the final hidden state of the learning window.
3. **Burn-in Gradient Isolation**:
   - The initial $b$ burn-in steps must be evaluated in `torch.no_grad()`. Backpropagation through time operates exclusively over the $u$ learning steps.

---

## 4. Distributional Learning & Optimization Invariants

1. **True n-Step Accumulation**:
   - Accumulate actual intermediate rewards and discount factors: $R_t^{(n)} = \sum_{m=0}^{n-1} \gamma^m r_{t+m}$.
   - Terminate accumulation at true episode end; do not bootstrap across true terminals.
2. **Strict Optimizer Parameter Ownership**:
   - The optimizer must own online encoder, attention fusion, recurrent core, and online value heads.
   - Target network parameters and randomized fixed prior network parameters must have `requires_grad=False` and remain strictly excluded from optimizer param groups.
3. **Full-Network Target Synchronization**:
   - Target network synchronization (`tau` Polyak or periodic copy) must encompass the complete network (visual encoder, memory, and heads), not just heads.
4. **Mixed Precision (AMP) Safeguards**:
   - Forward passes may use `torch.autocast(fp16/bf16)`.
   - Bellman accumulation, priority calculations, and pairwise Huber loss reductions must execute in FP32.

---

## 5. Synthetic Imagination Quarantine

1. **Separate Store & Provenance**:
   - Imagined rollouts produced by world models must never be inserted into real environment replay.
   - All synthetic transitions must carry explicit provenance metadata tags.
2. **Detached Planning Teacher**:
   - Latent imagination operates as a detached action/value teacher; real-data Bellman loss remains the authoritative critic objective.
