# Architecture specification and proposed decisions

## Objective and status

**Status: proposed; implementation has not begun.** Build a recurrent, distributional, uncertainty-aware Atari agent that combines the notebook's visual methods with effective replay, predictive representation learning, and optional imagination. The design should improve return per real interaction and return per GPU-hour, while preserving reproducible evaluation and the ability to attribute improvements to particular interactions.

The proposed system has three cumulative configurations. These are planning targets, not claims of achieved performance:

| Configuration | Principal composition | Intended use |
|---|---|---|
| P1 — Correct recurrent ensemble | Coordinate/Fourier CNN + residual FiLM/SE + multiscale attention + recurrent core + dueling quantiles + Double Q + true n-step returns + NoisyNet + bootstrap masks/priors + sequence PER | Establish a valid, resource-bounded version of the intended notebook agent |
| P2 — Predictive polymethod agent | P1 + object/latent cross-scale attention + action-conditioned representation prediction + selective plasticity + adaptive replay + intrinsic/extrinsic value branches | Preferred research direction after P1 correctness; combine stronger perception, memory, and exploration |
| P3 — Imagination-assisted ensemble | P2 + stochastic latent dynamics + uncertainty-gated search + teacher-to-actor distillation + optional high-fidelity visual modeling | Higher-compute experimental branch for sample efficiency and long-horizon reasoning |

These configurations follow the [feature preservation rule](../README.md#feature-preservation). P1 must make every existing capability runnable, including dormant or broken modes. Moving recurrence out of a feedforward adapter changes ownership, not which recurrent modes are available. Resource controls must preserve the intended configuration and objective. Minimal models are diagnostic comparators only, and newer variants must leave P1 runnable.

## Proposed module boundaries

The following paths are a future layout specification; they have not been created.

| Proposed module | Owns | Must not own |
|---|---|---|
| `envs/protocol.py` | ALE version, wrappers, action repeat, sticky actions, terminal semantics, counters | Training losses or learner state |
| `models/vision.py` | Coordinate encoding, FiLM/SE/residual blocks, per-scale features | Environment stepping, replay |
| `models/fusion.py` | Local attention, global latent queries, scale identity, motion-conditioned routing | Episode lifecycle |
| `models/memory.py` | Causal LSTM/GRU and optional attention/SSM branch; state spec | Implicit global actor state |
| `models/value.py` | Dueling quantile ensemble, priors, action selection primitives | Optimizer schedules |
| `actors/collector.py` | Actor state, active head, noise seed, behavior probability, transition assembly | Learner gradients |
| `replay/frame_store.py` | Unique uint8 frames, episode links, generation IDs | Model-dependent permanent embeddings |
| `replay/sequence_index.py` | Valid windows, burn-in/lookahead, masks, priorities, sampling probabilities | Invented continuation across resets |
| `learners/targets.py` | Chronological target construction and return transformations | Collection side effects |
| `learners/update.py` | Loss reduction, optimizer groups, target schedules, precision | Raw simulator APIs |
| `models/dynamics.py` | Action-conditioned latent predictions and calibration | Unmarked synthetic transitions in real replay |
| `evaluation/runner.py` | Independent evaluation state and protocol-consistent scores | Mutating training actor state |
| `experiments/` | Configuration, provenance, checkpoints, diagnostics | Hidden defaults depending on notebook execution order |

The notebook becomes an experiment console that selects configurations, explains methods, plots results, and launches bounded work. SB3 environment wrappers, callbacks, logging, and conventional DQN remain useful. The custom learner owns the temporal and distributional contracts that differ materially from ordinary QR-DQN.

```mermaid
flowchart TD
  A[Actors: state, head, noise, policy version] --> R[Episode-aware frame store]
  R --> S[Sequence sampler: masks and probabilities]
  S --> V[Online and target visual encoders]
  V --> F[Local attention and global latent queries]
  F --> M[Causal recurrent memory]
  M --> Q[Dueling quantile heads and randomized priors]
  Q --> L[Real-data distributional TD loss]
  F --> P[Action-conditioned predictive objectives]
  M --> D[Stochastic latent dynamics]
  D --> G[Calibrated short-horizon search]
  Q --> G
  G --> T[Detached planning teacher]
  D --> U[Optimizer and explicit target update]
  T --> U
  L --> U[Optimizer and explicit target update]
  P --> U
  U --> A
  U --> E[Independent evaluator and diagnostics]
```

## Tensor and state contracts

Use `B` for sampled sequences, `b` for burn-in length, `u` for learning steps, `n` for return horizon, `K` for bootstrap heads, `A` for actions, and `N` for quantiles. Never use the same name for attention heads and bootstrap heads.

| Object | Canonical form | Invariant |
|---|---|---|
| Stored frame | uint8 `[H,W]`, frame ID, episode ID, generation | Reconstruction never follows an overwritten or different-episode predecessor |
| Sample observations | `[B,b+u+n,C,H,W]` | Enough observations through the last learning target's `t+n`; padding is explicit |
| Sample transitions | `[B,b+u+n-1,...]` | Rewards/actions/end signals align with observation-to-next-observation transitions |
| Initial LSTM state | tuple of `[layers,B,H_mem]` | State before observation zero, tagged with generating policy version |
| Recurrent reset mask | `[B,b+u+n]` | Applied before the corresponding observation enters memory |
| Learning validity | `[B,u]` | Padding and burn-in contribute no value loss or priority |
| Bootstrap membership | `[B,u,K]` or episode/sequence mask expanded to that form | Head data membership is distinct from the acting head |
| All Q quantiles | `[B,time,K,A,N]` | Quantile and action dimensions cannot be inferred from coincidental sizes |
| Scalar reward return | `[B,u,1,1]` when broadcast over heads/quantiles | Never relies on implicit right-alignment of `[B,u]` |
| Importance weights | `[B,1,1]` after quantile reduction | Applied once per sequence, with normalization explicitly documented |
| Behavior metadata | policy version, head ID, noise ID; probability when known | Required before claiming off-policy trace correction |

Store termination and truncation separately. A time-limit truncation ordinarily stops the collected recurrent segment but permits value bootstrapping from its final observation. A true terminal sets continuation discount to zero. A training life-loss boundary may differ from game-over; its treatment must be part of the environment protocol and separate from reported full-game return.

### Chronologically correct recurrent target

For each sample, reconstruct the online and target histories independently. Burn-in refreshes hidden state without backpropagating through burn-in. Unroll observations in chronological order. The bootstrap at time `t+n` uses the hidden state produced by that history, never the hidden state after processing a later learning window.

For head `k`, let `D_t` be the product of valid continuation discounts up to its bootstrap point and `R_t` the correspondingly accumulated real rewards. Then:

`a*_t,k = argmax_a mean_j Z_online,k(history_(t+n), a, j)`

`y_t,k,j = R_t + D_t * Z_target,k(history_(t+n), a*_t,k, j)`

The effective horizon stops at true termination or an explicitly handled truncated segment. Padding is not additional experience. If a monotone value transform is used, apply its inverse before Bellman arithmetic and transform the resulting target consistently. Averaging transformed quantiles then inverting is not generally equal to the mean raw return; action selection and uncertainty should use the intended scale.

For fixed quantiles, use pairwise residuals `delta_(i,j)=y_j-z_i` and quantile Huber terms `abs(tau_i - I[delta_(i,j)<0]) * Huber(delta_(i,j))`. Average over the two quantile axes under a documented convention, then reduce masked learning times and masked heads. Normalize per sequence by its number of valid contributions and apply its IS weight. Reject sequences with no valid contributions. This is a proposed explicit reduction convention; matching a library that sums one axis requires matching its scale/learning-rate convention. [QR-DQN](https://arxiv.org/abs/1710.10044)

An exact pairwise tensor can be large: with B=64, u=80, K=10, N=200 it contains 2.048 billion elements, about **7.63 GiB in FP32** before autograd intermediates. Compute quantile/head chunks with mathematically equivalent reductions, or use a separately specified sampled IQN objective. Chunking preserves fixed-quantile semantics; changing N or the sampling distribution changes the estimator and requires its own comparison.

### Replay and memory budget

Capacity must be expressed in **unique transitions/frames**, with a separate count of valid sequence starts. A one-million-frame 84×84 uint8 store has **6.57 GiB** of image data; 200,000 frames have **1.314 GiB**. These capacities are not equivalent to 200,000 long sequences, which can span roughly 16 million decisions with stride 80. Report retained history explicitly when comparing storage schemes.

Use episode links to reconstruct stacks and sequence overlap. Include enough predecessor frames for a four-frame stack and enough successor frames for n-step targets. Reference counts or generation validation prevent a sampled window from reading overwritten ring entries. Sampled batch ownership must keep referenced data stable until the learner has copied it.

Pin bounded host staging buffers, asynchronously transfer uint8 data when supported, and normalize once at the encoder boundary. Do not cache features indefinitely while the encoder changes. An optional cache is keyed by encoder version and augmentation; target-feature caches have a separate invalidation rule. Recurrent hidden states are also stale representations and need burn-in/version tracking. Recommendations R12–R14.

Encoder microbatching alone does not guarantee lower backward memory if all microbatch activation graphs are retained. Combine microbatching with activation checkpointing or carefully equivalent gradient accumulation. Preserve recurrent backpropagation through the intended unroll; silently detaching every image block changes the learning algorithm. Target and burn-in work should not retain unnecessary graphs.

## Visual and temporal refinements

Retain the three feature scales. Introduce scale embeddings and relative spatial information at attention boundaries. Add a small bank of learned global/object queries that cross-attends to all scales; combine this output with the current per-scale pooled features through a residual gate. Use optional high-resolution motion tokens from frame differences. Keep a background/global path because static ladders, walls, and score-related cues can be decision-relevant.

A candidate with 32 latent queries attending to 600 image tokens uses 19,200 query-key pairs per head per cross-attention pass, versus 180,000 pairs across the three existing self-attention maps. This comparison excludes projections, local branches, extra passes, and latent self-attention. Adding cross-attention on top of unchanged branches increases work. Local attention plus latent exchange can be compared in a separate P2 variant while the complete original dense per-scale attention path remains runnable and tested. Profile at equal return quality. This is a transfer hypothesis from [Perceiver](https://arxiv.org/abs/2103.03206), not an Atari benchmark result.

Use a single explicitly owned LSTM as the initial temporal core. A later two-timescale design combines that fast recurrent core with sparse longer-context causal attention or a selective state-space branch, fused by a learned gate. A second core is justified only by measured long-delay tasks. Its cached state, reset behavior, and replay burn-in must be specified as carefully as the LSTM. [GTrXL](https://arxiv.org/abs/1910.06764) motivates stable gated temporal attention; a selective state-space hybrid is a more speculative alternative.

## Joint representation and value learning

The proposed objective is:

`L_total = L_Q_real + lambda_pred*L_action_predictive + lambda_dyn*L_dynamics + lambda_distill*L_teacher + lambda_reg*L_regularization`

The loss terms have separate parameter ownership and schedules. Start with real-data value learning and action-conditioned prediction. Future latent targets come from a stop-gradient EMA encoder. Sequence augmentation must be consistent across temporally adjacent frames and coordinate channels. Predicting motion after inconsistent random crops can teach augmentation artifacts instead of dynamics. [SPR](https://arxiv.org/abs/2007.05929), [TWISTER](https://arxiv.org/abs/2503.04416)

Measure gradient norms and cosine similarities at the shared encoder, dormant activations, latent variance/effective rank, and per-task learning progress. First tune term scales and update frequencies. Gradient projection or separate auxiliary adapters are alternatives if persistent destructive interference is measured; automatic gradient surgery on noisy PER batches is not presumed beneficial. Do not use an unbounded combination of losses with equal weights.

A conditional plasticity controller can monitor these statistics and choose among lower auxiliary pressure, adjusted replay ratio, selective ReDo, or small shrink-and-perturb updates. Protect fixed priors; track changes to optimizer moments and target networks. Representation resets invalidate actor/replay hidden-state assumptions and feature caches. Quarantine stale states or refresh them with burn-in. [ReDo](https://arxiv.org/abs/2302.12902), [BBF](https://arxiv.org/abs/2305.19452)

## Uncertainty, exploration, and imagination

Maintain two separately interpreted quantities: within-head return-distribution spread and between-head disagreement in expected return. Neither is a guaranteed calibrated uncertainty measure. Shared encoders, shared replay, noise, and priors influence disagreement. Evaluate uncertainty with independently held-out prediction errors and intervention tests.

Episode-level head selection supplies temporally consistent exploratory hypotheses. NoisyNet supplies learned stochastic variation within a hypothesis, using an explicit temporal noise schedule. Intrinsic novelty can use an action-conditioned prediction ensemble or an episodic embedding memory; scale and log intrinsic reward separately. An extrinsic-only value/evaluation branch prevents intrinsic reward from contaminating the reported game score. A meta-controller can select novelty weight, discount, and exploration mode based on training validation episodes, with held-out final evaluation untouched. [Bootstrapped DQN](https://arxiv.org/abs/1602.04621), [NoisyNet](https://arxiv.org/abs/1706.10295), [Agent57](https://arxiv.org/abs/2003.13350)

For P3, train a stochastic latent dynamics model on real sequences with reward and continuation predictions. Start short imagination at **2–5 steps as a proposed tuning range**, not a research-derived optimum. Expand candidate actions only when a calibrated model/ensemble gate permits. Rank plans using an explicit combination of expected extrinsic return, uncertainty penalty, and optional exploration bonus. Conservative evaluation and curiosity-driven training use different coefficients.

Keep imagined data in a separate provenance-labeled store or compute it on demand. A world model must never get credit for reducing real environment frames by relabeling synthetic transitions as real. First use planning as a detached action/value teacher; retain real-data Bellman targets as the authoritative critic objective. Admit synthetic TD only after rollout calibration, with a bounded mix weight and clear target semantics. [EfficientZero V2](https://arxiv.org/abs/2403.00564), [DreamerV3](https://arxiv.org/abs/2301.04104)

Do not average the ith quantile from several models and call it the quantile function of their mixture: quantile averaging generally represents a different distribution. To form a mixture target, sample returns from the components and refit/project the quantiles, or specify a deliberate Wasserstein barycenter. Distill action rankings or complete sampled distributions under a stated objective. A diffusion visual teacher is an optional fidelity tool for small-object dynamics, not a free upgrade to the actor's runtime. [DIAMOND](https://arxiv.org/abs/2405.12399)

## Proposed architecture decision records

Architectural alternatives below record trade-offs. Alternatives that omit an existing feature are comparator designs only and cannot replace a preserved configuration. This also applies when revisiting an ADR.

### ADR-001 — Own the recurrent learner; adapt SB3 at documented boundaries

**Decision proposed:** a modular custom learner, using SB3 for wrappers/logging/comparators, with an optional compatible adapter. **Alternatives:** repair everything inside the QR-DQN subclass; move immediately to a distributed external framework. **Reason:** the custom replay, recurrent chronology, head selection, and target distribution substantially differ from the parent assumptions. **Cost:** larger initial extraction and serialization work. **Revisit when:** a pinned external implementation demonstrably supports the exact contracts. **Acceptance:** online parameter coverage, correct collection signatures, independent target state, checkpoint reconstruction. R06.

### ADR-002 — Keep frame stacks and recurrence as complementary features

**Decision proposed:** retain four-frame visual stacks and the recurrent core in P1. **Alternatives:** recurrent single frames; feedforward stacks only; multirate frame history. **Reason:** stacks provide local motion while recurrence can capture longer context. **Cost:** redundant visual history and potentially correlated inputs. **Revisit when:** equal-compute experiments show the combination has no useful task-dependent benefit. **Acceptance:** tests distinguish channel stacks from temporal sequence axes. R07/R19.

### ADR-003 — Use frame-addressed storage and explicit sequence metadata

**Decision proposed:** compact real-frame ring plus sequence index, masks, versioned states, and priority tree. **Alternatives:** materialized sequences; chunked compressed episodes on disk. **Reason:** eliminate duplicated frame bytes without shortening the scientific sequence horizon. **Cost:** indexing and overwrite correctness become critical. **Acceptance:** reconstruction and wraparound invariants, exact capacity accounting, no cross-reset leakage. R12/R14.

### ADR-004 — Preserve fixed quantiles first; evaluate IQN/FQF as head variants

**Decision proposed:** correct QR objective and chunked exact computation for P1; interchangeable IQN/FQF implementations later. **Alternatives:** immediate categorical C51; a single expected-value critic. **Reason:** establishes the notebook's intended distributional semantics and provides a controlled reference. **Cost:** K×N² training work unless chunked; IQN/FQF add stochastic/learned fraction behavior. **Acceptance:** toy analytic targets and gradient checks, no confusion between return variance and epistemic confidence. R09/R21.

### ADR-005 — Separate three sources of stochasticity

**Decision proposed:** explicit bootstrap membership, actor head identity, and NoisyNet noise state, plus independently configured dropout. **Alternatives:** train only the behavior head; resample all stochastic mechanisms every frame. **Reason:** preserves deep exploration and makes comparisons interpretable. **Cost:** more metadata and diagnostic bookkeeping. **Acceptance:** deterministic mode reproducibility, nonzero head training exposure, controlled noise persistence. R11.

### ADR-006 — Combine global and local perception with conditional compute

**Decision proposed:** current multiscale residual processing plus latent/object cross-scale queries and optional motion routing. **Alternatives:** unchanged dense attention; replace all visual processing with a ViT; hard motion crops. **Reason:** preserves fine objects and static context while allowing broader interaction. **Cost:** routing can collapse or increase compute; tokens must stay causally aligned. **Acceptance:** small-object probes, equal-budget comparisons, measured route utilization. R16/R22/R23.

### ADR-007 — Add predictive learning before synthetic control targets

**Decision proposed:** representation prediction first, calibrated short imagination second, distributional planning distillation third. **Alternatives:** full Dreamer-style actor-critic replacement; immediate pixel-diffusion rollouts. **Reason:** retains the real-replay ensemble while gaining dense temporal supervision. **Cost:** auxiliary gradient interference and model calibration. **Acceptance:** no future leakage, noncollapsed latents, uncertainty predicts model error, real-data learning remains stable. R17/R24/R25.

### ADR-008 — Treat evaluation quality and compute as coequal outcomes

**Decision proposed:** rank methods by a Pareto frontier over score, real interactions, GPU-hours, inference latency, and failure rate. **Alternatives:** optimize only the highest score or only FPS. **Reason:** a complex combination can be valuable despite higher per-step cost, but that cost must be visible. **Acceptance:** fixed data and fixed compute comparisons, uncertainty intervals, complete failed-run accounting. R02/R27.

### ADR-009 — Use asynchronous actors only after synchrony is correct

**Decision proposed:** vectorized synchronous collection first; versioned asynchronous actors when profiling justifies them. **Alternatives:** distributed actors from the start; single actor forever. **Reason:** actor lag complicates recurrent burn-in, off-policy correction, and exploration attribution. **Cost:** bounded queues, snapshots, replay rate limiters, and cross-platform process management. **Acceptance:** bounded policy lag, per-actor seeds, no reset-state contamination, explicit actor/learner ratios. R20/R26.

### ADR-010 — Keep reset and robustness mechanisms selective and observable

**Decision proposed:** measure plasticity before applying localized resets, with per-module exclusions and state refresh. **Alternatives:** periodic full-network reset; never reset; simultaneous SAM/ReDo/shrink-and-perturb. **Reason:** combinations may support high replay but can erase recurrent memories or collapse ensemble diversity. **Acceptance:** recovery curves, retained prior identity, valid cached-state provenance, and evidence of improved learning at equal compute. R18.

## Migration acceptance sequence

First establish the active feedforward reference with a truthful manifest and evaluation, and inventory existing modes with their notebook provenance and regression tests. Next repair P1 contracts in a bounded environment and verify exact synthetic sequence targets. Then validate resource accounting and resume semantics with an end-to-end run of the full intended configuration. P1 acceptance requires passing evidence for each inventoried mode and the combined agent. P2 requires a stable P1 across the screening games. P3 requires calibrated real-data prediction. Every phase retains the prior complete configuration so failures in a new branch remain attributable. These are implementation prerequisites for future work, not additional work performed during this review.
