# Method merits, interactions, and research opportunities

## Research position

The strongest direction is a coherent combination of methods with explicit roles: local perception, positional grounding, global object interaction, temporal memory, return-distribution learning, epistemic exploration, prioritized experience, representation prediction, and calibrated imagination. Adding methods can help when they solve different bottlenecks; it can also create redundant stochasticity, conflicting targets, and unmanageable replay costs. The design goal is to make their cooperation measurable.

The literature review includes foundational work and primary research available through **September 10, 2026**, including a May 2026 revision of Simulus. It is a targeted architectural synthesis, not an exhaustive survey or a claim to establish the current universal Atari leaderboard. Published findings apply to the paper's environment, compute, and evaluation protocol. No source reviewed establishes the complete proposed combination in this repository.

Scores and engineering priorities are in [the recommendation register](00_REVIEW_AND_PRIORITIES.md); implementation findings are in [the notebook audit](01_NOTEBOOK_AUDIT.md). This document evaluates methods independently of whether their notebook implementation is correct.

## Every current method family

| Method and notebook evidence | Real merit | Refinement or alternative that retains its role | Interaction to test |
|---|---|---|---|
| Atari preprocessing, frame skip, four-frame stack — C11:L13–15 | Compresses observation cost and exposes short-term motion | Explicit protocol; retain stack plus memory; add multirate history or motion features as a separate branch | Action repeat changes control latency and temporal horizons; stacks and recurrence may complement one another |
| Coordinate/Fourier channels — C8:L3–139 | Supplies location information that ordinary convolution must otherwise infer | Repair all modes; learn spectral weights; combine absolute coordinates with relative attention offsets | Random shift/crop must transform coordinates consistently; high-frequency features can overfit fixed HUD positions |
| Dense/grouped spatial plus pointwise convolution — C8:L187–205 | Separates spatial and channel processing stages even when spatial groups=1 | Dense and grouped experts with a residual router; explicit dense/depthwise labels | Channel mixing retained by pointwise layers may compensate for grouped spatial processing, but FiLM costs remain |
| FiLM-style modulation — C8:L162–205 | Input-conditioned scale/bias can select useful visual evidence | Condition on previous recurrent state, task/discount identity, or uncertainty; initialize near identity | Current gamma is a sigmoid, restricting multiplicative amplification; SE supplies another multiplicative gate and can jointly suppress gradients |
| Squeeze-and-excitation — C8:L211–235 | Uses global context to recalibrate channels | Explicit bottleneck width; compare compact, expanded, and temporal-conditioned variants | Global pooling may miss tiny objects; pair with spatial/object queries rather than expecting channel gating to localize them |
| Residual connections — C8:L243–300 | Preserve feature and gradient routes across complex transforms | Learnable residual scales, identity-biased initialization, deeper staged blocks | Enable FiLM/SE and attention to specialize while maintaining a stable reference route |
| GroupNorm and LayerNorm — C8:L267–273, L330–339; C9:L33–48 | Avoid reliance on large iid minibatch statistics | Validate divisibility, measure feature scales, compare normalization placement and branch-specific gains | Changing reward/value scales is distinct from feature normalization; normalizing away motion magnitude can hurt |
| SiLU nonlinearities — C8/C9 | Smooth activation with nonzero negative-side response | Keep as reference; assess gate saturation and activation statistics before switching | ReLU-specific initialization is not proof of optimal SiLU/sigmoid behavior; plasticity changes should be measured |
| Spatial dropout and attention/MLP dropout — C8:L268–291, L319–328 | Regularizes a large encoder on correlated experience | Separate probabilities; sequence-consistent masks where needed; deterministic target/evaluation paths | Independent temporal dropout plus NoisyNet can create artificial dynamics and unstable TD priorities |
| Three attention branches — C8:L395–432 | Global interaction within each representation scale/depth | Preserve local processing; add scale-aware cross-attention and latent/object queries | Fine/coarse features only communicate after pooling now; learned queries may recover small-object relations |
| Mean pooling, concatenation, linear fusion — C8:L423–430 | Simple, stable aggregation with fixed output size | Retain pooled residual route alongside attention pooling or object-slot aggregation | Pure learned pooling can collapse; the pooled residual supplies context when object detection is uncertain |
| Optional LSTM/GRU encoder — C9:L65–98, L263–339 | Models partial observability beyond frame stacks | Fix hidden defaults and per-time output; choose a single memory owner | Stacking this RNN with the separate C7 LSTM requires deliberate two-timescale design, not two hidden-state conventions |
| SB3 features wrapper — C10 | Reuses a standard algorithm with the advanced visual stack | Document input/layout/normalization and keep feature width independent of attention width | Extra projection may be useful adaptation, but silent width expansion obscures fair compute comparisons |
| DQN replay, target net, clipping, epsilon exploration — C11 | A stable and useful comparator for the visual encoder | Reproducible reference with separate evaluation; preserve as comparator when advanced agent is activated | CNN overhead can dominate a basic learner; architecture effects cannot be attributed to dormant Rainbow features |
| Dueling value/advantage decomposition — C7:L117–143 | Shares state-value information across similar actions | Quantile-wise action centering; shared value trunk with independent head residuals | Per-head priors must be added consistently; excessive sharing can reduce epistemic diversity |
| QR-DQN distributional head — C7:L435–509 | Learns a return distribution, useful under stochastic outcomes | Correct pairwise loss; compare fixed QR with sampled IQN and adaptive FQF | More quantiles do not produce more independent epistemic hypotheses; head and quantile axes have different meanings |
| Double Q target — C7:L483–498 | Separates next-action selection from target evaluation | Chronologically aligned online/target histories; consider conservative head aggregation only as a separate objective | Selection from one head and evaluation from another changes exploration semantics and bias |
| n-step returns — C7:L499, example L555 | Trades short-horizon bootstrap bias for greater reward propagation | Actual reward accumulation with boundaries/lookahead; compare scheduled or mixed horizons | Longer horizons amplify off-policy mismatch and model error; history must extend through the target |
| Factorized NoisyLinear — C7:L46–86 | Learns where parameter stochasticity is useful | Explicit actor/learner/target noise scheduling and deterministic mode; per-head or branch-specific noise | Episode head selection and stepwise noise address different exploration timescales; uncontrolled noise can hide head collapse |
| Bootstrapped heads — C7:L92–146, L470–493 | Supports temporally extended exploration through alternate value hypotheses | Stable data masks, randomized fixed priors, shared trunk plus independent low-rank adapters | All heads on identical targets/shared features can agree for the wrong reason; exclusive behavior-head training underuses experience |
| Recurrent replay, stored hidden state, burn-in — C7:L164–258, L435–490 | Reconstructs useful long histories from replay while limiting recurrent work | Episode-aware sequence index, versioned states, causal burn-in, reset masks | Representation learning and parameter resets make stored hidden states stale; burn-in is a mitigation, not proof of equivalence |
| Sequence PER and beta annealing — C7:L201–258 | Focuses learning on informative histories | Valid-step priorities, uniform mixture, tree sampling, finite checks, learner/actor counter clarity | TD surprise, model novelty, and importance weights are distinct; one global priority can starve representation coverage |
| Target synchronization, optimizer, clipping — C7:L410–429, L515–518 | Limits instability in bootstrapped updates | Whole-network targets, explicit update units, target buffer policy, optimizer parameter ownership | EMA predictor targets, Bellman targets, and actor snapshots serve different purposes and should not share one implicit schedule |
| Attention maps and test helpers — C8:L347–391; C12–13 | Useful instrumentation and contract checks | Correct head dimension, bounded logging, real observation shapes, gradient/sequence checks | Attention weights alone are not a causal explanation; pair them with occlusion and action-change probes |

Coordinate and conditioning mechanisms are supported as general architectural concepts by [CoordConv](https://arxiv.org/abs/1807.03247), [FiLM](https://arxiv.org/abs/1709.07871), [SE](https://arxiv.org/abs/1709.01507), and [GroupNorm](https://arxiv.org/abs/1803.08494). These sources do not establish that this exact visual combination improves Atari. The value/exploration foundation comes from [Rainbow](https://arxiv.org/abs/1710.02298), [QR-DQN](https://arxiv.org/abs/1710.10044), [Bootstrapped DQN](https://arxiv.org/abs/1602.04621), and [R2D2](https://openreview.net/forum?id=r1lyTjAqYX). Here, “Rainbow-family” is more accurate than an exact reproduction of Rainbow: the notebook intends quantiles and recurrence beyond the original combination.

## Research directions ranked by relevance to this notebook

### 1. Predictive representations plus plasticity-aware replay

**Direct evidence:** SPR trains future latent prediction with an EMA target and augmentation; BBF demonstrates a strong value-based, sample-efficient Atari recipe combining larger networks with other training changes. ReDo addresses dormant features by selective recycling. These motivate using the notebook's representational capacity more effectively, rather than assuming that reducing the CNN is the only path to faster learning. [SPR, ICLR 2021](https://arxiv.org/abs/2007.05929), [BBF, ICML 2023](https://arxiv.org/abs/2305.19452), [ReDo, ICML 2023](https://arxiv.org/abs/2302.12902)

**Proposed transfer:** attach action-conditioned future-latent prediction to multiscale features and recurrent state. Increase replay in a measured sweep while tracking latent rank, activation dormancy, gradient conflict, and head diversity. Selectively repair plasticity where it degrades. Keep fixed priors and compare NoisyNet schedules; borrowing BBF components is not a reason to adopt every one of its design choices.

**Alternatives:** noncontrastive normalized prediction, contrastive prediction, reward/continuation prediction, or inverse dynamics as a narrower auxiliary task. A model that only predicts features can improve representation without generating synthetic control targets. **Risk:** increased reuse can overfit stale experience; resets can erase useful representations and invalidate stored recurrent state. **Impact hypothesis:** high sample-efficiency potential, medium confidence for transfer, likely increased learner compute. R17/R18.

### 2. Action-conditioned temporal objectives and modern world models

**Direct evidence:** STORM combines stochastic latents with Transformer sequence modeling for Atari100K. TWISTER adds action-conditioned contrastive predictive coding and reports improvements in that model-based setting. These are stronger grounds for a predictive temporal branch than simply making spatial attention wider. [STORM, NeurIPS 2023](https://arxiv.org/abs/2310.09615), [TWISTER, ICLR 2025](https://arxiv.org/abs/2503.04416)

**Proposed transfer:** preserve the LSTM value core and add a compact causal latent predictor. Use the actual action sequence to predict future latent states. Train against stopped target features with episode masks. Only after calibration should its states seed imagination. Compare LSTM dynamics, causal Transformer dynamics, and a hybrid that carries fast recurrent state plus slower attention memory.

**Risk:** reconstructing backgrounds can dominate small moving objects; contrastive negatives can separate semantically equivalent states; action conditioning can leak future information if sequences are misaligned. **Impact hypothesis:** high upside for scarce-data and partially observed tasks, uncertain transfer to long-run score per GPU-hour. R17/R19/R24.

### 3. Simulus and combinations of world-model improvements

The current paper at arXiv:2502.11537 is **Simulus: Combining Improvements in Sample-Efficient World Model Agents**, revised **May 10, 2026**. Earlier versions were associated with M³; citing the old title and results as the current revision would be misleading. It combines modular tokenization, epistemic intrinsic motivation, prioritized world-model replay, and reward/return regression as classification. Its authors report benefits from the combined components across Atari100K and other benchmarks. [Version 4 primary paper](https://arxiv.org/html/2502.11537v4)

This is unusually close to the desired philosophy of constructive method combinations. A transfer experiment can combine multiscale visual tokens, a separate dynamics-priority sampler, and an epistemic exploration branch while retaining real-data distributional Q learning. Its reported planning-free world-model results do not validate this Q-learning hybrid or establish superiority under the notebook's protocol. R14/R17/R24.

### 4. Distributional ensembles with meaningful uncertainty

[Randomized Prior Functions](https://arxiv.org/abs/1806.03335) provides a principled reason to retain fixed prior diversity alongside trained ensemble components. [IQN](https://arxiv.org/abs/1806.06923) makes the quantile function implicit; [FQF](https://arxiv.org/abs/1911.02140) learns quantile fractions as well as values. These provide alternatives to simply multiplying K and N until resources are exhausted.

**Proposed transfer:** independent head adapters and priors on a shared perceptual trunk; stratified quantile samples or an adaptive fraction head; calibration diagnostics separating within-head distribution spread from between-head mean disagreement. A head-specific FiLM modulation can create diverse feature use without duplicating the entire CNN.

**Risk:** shared features create correlated blind spots. A disagreement bonus can reward unlearnable noise; quantile spread is not epistemic novelty. Fixed priors and learned uncertainty coefficients require sensitivity analysis. **Impact hypothesis:** medium-to-high exploration and representation benefit, high uncertainty on universal score gain. R11/R21.

### 5. Motion-aware, object-aware, and cross-scale perception

[DyMoDreamer, 2025 preprint](https://arxiv.org/abs/2509.24804) uses differential observations and dynamic modulation in a world model. Its motion focus is relevant to the notebook's FiLM and multiscale branches. Transfer the mechanism as a **soft motion-conditioned branch**, retaining static context. Fine object features should inform coarse scene queries and vice versa.

[Perceiver](https://arxiv.org/abs/2103.03206) motivates latent cross-attention as a flexible exchange mechanism. Add object/latent queries, spatial coordinates, and scale identity, then gate their contribution to the existing pooled route. Compare deterministic motion features with learned temporal differences. Measure object retention using held-out synthetic small-object probes, not only reconstruction loss.

Annotation-assisted object-centric world models are a separate alternative. They can be useful if labeled masks are permitted, but they change the data assumptions. An unsupervised slot/soft-query branch is the default recommendation here. Do not use privileged RAM/object labels for training and then report a pixels-only benchmark. **Impact hypothesis:** promising for tiny-object and multi-object tasks, but more uncertain for static navigation cues. R16/R23.

### 6. Dreamer-style latent imagination and EfficientZero-style planning

[DreamerV3](https://arxiv.org/abs/2301.04104) demonstrates broad latent-imagination learning, including Atari settings; [EfficientZero V2](https://arxiv.org/abs/2403.00564) demonstrates a search-based low-data approach. These are different algorithm families and budgets, not interchangeable additions with guaranteed gains.

**Proposed transfer:** train a stochastic dynamics branch on real experience; use short, calibrated latent plans as a detached teacher for the recurrent quantile ensemble. Bootstrap plans using head-specific value estimates and quantify disagreement. Increase horizon only where multi-step prediction remains reliable. Distill useful action preferences into the existing actor so planning is not required on every interaction.

**Alternatives:** value-expansion auxiliary targets, search reanalysis of old states, or a separate Dreamer-style actor trained from shared representation. An actor-critic branch adds an optimization objective and should be treated as a substantial new subsystem. **Risk:** the planner exploits model errors; target averaging can combine incompatible distributions; uncertainty can be miscalibrated. **Impact hypothesis:** very high ceiling for real-data efficiency, low-to-medium confidence in the complete hybrid, substantial compute. R24.

### 7. Diffusion as a high-fidelity teacher

[DIAMOND, NeurIPS 2024](https://arxiv.org/abs/2405.12399) uses diffusion for world modeling and highlights the importance of visual detail in Atari. It provides a reason to investigate high-fidelity dynamics when compressed latents miss tiny objects, rather than treating pixel detail as irrelevant.

**Proposed transfer:** a separately budgeted visual teacher evaluates small-object trajectory fidelity, supplies auxiliary training targets, or assists a subset of ambiguous planning states. Retain the recurrent value actor and compact latent model. A teacher can distill features or action preferences without placing iterative denoising on every actor step.

**Alternatives:** token world model, stochastic low-dimensional latent, or high-resolution residual prediction. **Risk:** training and sampling costs can erase wall-clock gains; visually convincing frames can still be control-inaccurate. **Impact hypothesis:** high potential on selected visual failure modes, low confidence as a universal optimization. R25.

### 8. Long-horizon exploration and robust multi-policy learning

[Never Give Up](https://arxiv.org/abs/2002.06038) and [Agent57](https://arxiv.org/abs/2003.13350) motivate separating intrinsic and extrinsic learning and selecting among exploration settings. [Human-level Atari 200x faster / MEME](https://arxiv.org/abs/2209.07550) studies a combination of stability, scale normalization, architecture, and policy distillation improvements. Its title refers to experience efficiency relative to its reference, not a promised GPU speedup here.

**Proposed transfer:** conditioned intrinsic/extrinsic quantile heads, episode-level exploration meta-control, value-scale-aware priorities, and a slowly distilled policy for stable acting. For increasingly off-policy n-step replay, investigate corrected traces only after storing behavior metadata and specifying the actual distributional target. Scalar Retrace-style coefficients cannot be pasted into a quantile loss and assumed theoretically valid.

**Risk:** multiple policies and reward scales can distort priorities; aggressive off-policy corrections can erase the benefit of long returns; novelty can consume scarce interactions on irrelevant states. **Impact hypothesis:** strongest on sparse and long-horizon tasks, weak evidence of benefit on every dense-reward game. R11/R26.

## Compatibility and synergy matrix

| Combination | Why it could outperform either alone | Principal incompatibility | Concrete diagnostic |
|---|---|---|---|
| Fourier coordinates × random-shift augmentation | Stable location-aware representations with robust visual features | Coordinates become inconsistent with shifted content | Shift pixels and coordinate grid together; measure action stability away from boundaries |
| FiLM × SE × residual gates | Spatially varying modulation plus global channel context | Multiple sigmoid paths saturate and suppress gradients | Gate distributions, branch gradient norms, identity-route contribution |
| Multiscale attention × motion tokens × object queries | Resolves tiny objects in global context | Motion dominates static decision cues | Static-object and moving-object probes, route coverage, per-game performance |
| Frame stacks × LSTM × slow temporal attention | Short motion, medium memory, long context | Redundant history and inconsistent reset semantics | Delayed-cue tasks, memory-reset tests, equal-compute horizon sweeps |
| Quantiles × bootstrap priors × NoisyNet | Return risk plus hypothesis diversity plus adaptive action perturbation | Confusing noise variance with epistemic information | Fixed-noise uncertainty measurements and independent head training exposure |
| PER × auxiliary future prediction | Important reward sequences get richer supervision | Priority concentration reduces representation coverage | Separate dynamics/value samplers, uniform fraction, effective sample size |
| High replay × plasticity control × target stabilization | Reuses rare experience without permanently inactive features | Resets invalidate hidden state, targets, and optimizer moments | Reset recovery curves and stale-state age audits |
| Intrinsic/extrinsic heads × exploration meta-controller | Chooses exploration depth by task/training stage | Intrinsic scales distort reported score and priority | Extrinsic-only evaluation, component rewards, per-mode selection frequency |
| World model × distributional ensemble × short search | Plans with both return variability and model uncertainty | Shared representation hides model blind spots | Held-out rollout calibration and real-versus-imagined return error |
| Diffusion teacher × compact actor | Rich visual supervision with bounded acting latency | Teacher compute dominates total budget | End-to-end GPU-hours including teacher and distillation |
| Asynchronous actors × versioned recurrent replay | Scales data diversity and learner utilization | Actor lag and representation drift corrupt histories | Policy version gap, burn-in residual discrepancy, queue age |

The matrix defines hypotheses to test, not additive expected gains. A useful experiment estimates the interaction between A and B while holding the rest of the complete configuration fixed. If methods interfere, investigate scheduling, normalization, and ownership. A diagnostic ablation or a negative result is not grounds for removing an existing capability under the [feature preservation rule](../README.md#feature-preservation).

## Comparing research regimes fairly

| Research setting | Main evidence | Transfer constraint |
|---|---|---|
| Atari100K, commonly 26 games and 100K agent decisions | SPR, BBF, STORM, TWISTER, EfficientZero V2, DIAMOND, Simulus | Usually about 400K emulator frames at repeat four; sticky-action and other protocol details still need matching |
| Longer/full Atari suites | Rainbow, R2D2, Agent57, MEME, DreamerV3 and some extensions of low-data agents | Much larger data/compute regimes; not a like-for-like reference for the notebook's interrupted run |
| Planning-free actor at evaluation | Value-based agents and several learned-world-model actors | Training in imagination still consumes compute even without test-time search |
| Search/planning agents | EfficientZero-style methods | Include inference search budget; separate equal-interaction and equal-wall-clock comparisons |
| General perception/conditioning papers | CoordConv, SE, FiLM, GroupNorm, Perceiver | Architectural evidence transfers only as a hypothesis about Atari learning |
| Annotation-assisted/object-centric systems | Separate future research track | Extra annotations or privileged states must be disclosed; not directly comparable to pixels-only learning |

“Human normalized” mean, median, IQM, and percentage of games above human level are different statistics. A 100K aggregate does not mean every game reaches human level. Training throughput, sample efficiency, and peak return can move in opposite directions. The proposed research program reports all three rather than inferring one from another.
