# Atari notebook review and recommendation priorities

The notebook contains a promising visual encoder and an ambitious recurrent Rainbow-family design, but its saved experiment runs **standard DQN on Assault**. The custom recurrent agent is not instantiated and has multiple construction and learning-contract defects. The highest-value direction is to repair and activate the intended combination, make its replay and execution feasible, then add predictive representations, controlled plasticity, richer cross-scale interaction, and calibrated imagination.

No notebook or implementation code was changed for this review. All architecture decisions below are proposed. Local forward/shape probes and source checks support implementation findings; no new Atari training, reward benchmark, or GPU performance benchmark was run.

The [feature preservation rule](../README.md#feature-preservation) governs the roadmap. The first milestone inventories existing capabilities and modes, including dormant or broken ones. The acceptance target is the complete repaired design, not a passing subset.

## Report map

1. [Notebook audit](01_NOTEBOOK_AUDIT.md) — every-cell coverage, active versus dormant paths, evidence locations, correctness defects, and resource arithmetic.
2. [Method merits and current research](02_METHODS_AND_RESEARCH.md) — evaluation of each method family, alternatives, interaction matrix, and 2023–2026 research.
3. [Architecture specification and ADRs](03_ARCHITECTURE_SPEC_AND_ADRS.md) — tensor/state contracts, proposed modules, three cumulative agent configurations, and ten proposed decisions.
4. [Experiments and acceptance criteria](04_EXPERIMENTS_AND_ACCEPTANCE.md) — verification gates, fair comparisons, interaction experiments, measurement, and compute planning.
5. [Evidence and sources](05_EVIDENCE_AND_SOURCES.md) — notebook fingerprint, probe results, limits, and primary-source bibliography.

## Key evidence

- The final saved training log reaches **132,402 timesteps**, rolling reward **331**, and **26 reported FPS**, then ends in `KeyboardInterrupt`. This is not held-out evaluation.
- A bounded probe of the active inner CNN returns **[1,512]** and counts **6,516,788 parameters**. It does not validate the complete learner.
- SE “reduction_factor=16” produces an expanded bottleneck, with **338,864 SE parameters**. Correcting that convention saves about **5.18% of the inner CNN parameters**, not an equivalent amount of runtime by implication.
- The commented custom replay configuration needs **636.11 GiB of observation bytes alone**, because it stores 200,000 complete long sequences.
- Coordinate alternatives, recurrent-state layouts, target broadcasting, and attention-map assumptions have specific observed failures; see the audit for exact scope.

## Scoring rubric

**E — ease of implementation:** higher is easier. 9–10: isolated configuration/documentation or a small local repair, usually under a day; 7–8: bounded component work, roughly 1–3 engineering days; 5–6: several interacting components, roughly 3–7 days; 3–4: a substantial subsystem, roughly 1–3 weeks; 1–2: a research-heavy or multi-subsystem effort, several weeks or more. These are broad estimates for an experienced RL engineer, excluding training/tuning time. Prerequisites and shared work mean row estimates cannot be added mechanically.

**D — amount of architectural change:** higher changes more. 1–2: metadata/instrumentation; 3–4: existing component/interface changes; 5–6: multiple model or learning components; 7–8: replay, lifecycle, or temporal ownership redesign; 9–10: a new major learning/planning architecture. This measures distance from the current notebook implementation, including its dormant code, rather than counting changed lines.

**I — predicted impact/importance:** higher is more consequential. 1–3: narrow/local benefit; 4–6: useful situational benefit; 7–8: substantial practical or learning upside; 9: potentially transformative research or validity improvement; 10: foundational correctness/feasibility blocker. The **type** column identifies the outcome being scored. A correctness score of 10 means the intended method cannot be evaluated meaningfully without it; it does not mean ten times the game score. For research ideas, I is a judgment of potential practical importance, qualified by confidence and the stated downside.

**Confidence** measures confidence in the stated consequence, not a numerical probability of higher reward. High confidence in a memory calculation is different from confidence in a learning improvement. No percentage reward gains or device speedups are predicted without evidence. Scores are ordinal, not additive.

## Master recommendation register

| ID | Recommendation | E ↑ | D ↑ | I ↑ | Confidence | Impact type |
|---|---|---:|---:|---:|---|---|
| R01 | Truthful run identity, pinned environment, and manifest | 9 | 1 | 7 | High | Validity |
| R02 | Independent evaluation and meaningful contract tests | 7 | 3 | 9 | High | Validity |
| R03 | Repair configuration, optional modes, and initialization | 8 | 3 | 7 | High | Correctness |
| R04 | Profile the full path and repair diagnostics | 8 | 2 | 6 | High | Efficiency |
| R05 | Complete checkpoints and explicit resume semantics | 6 | 4 | 8 | High | Validity |
| R06 | Own recurrent learner and documented SB3 adapters | 3 | 8 | 10 | High | Correctness |
| R07 | Correct actor state, boundaries, and sequence metadata | 4 | 6 | 10 | High | Correctness |
| R08 | Chronologically aligned online/target recurrence | 5 | 5 | 10 | High | Correctness |
| R09 | True n-step returns and pairwise quantile loss | 5 | 5 | 10 | High | Correctness |
| R10 | Whole-network targets, optimizer coverage, and train modes | 6 | 4 | 10 | High | Correctness |
| R11 | Bootstrap masks/priors and coordinated exploration noise | 5 | 5 | 8 | Medium | Learning |
| R12 | Frame-addressed replay and bounded sequence indexing | 3 | 7 | 10 | High | Efficiency |
| R13 | Bounded encoder and exact quantile/head chunk execution | 4 | 5 | 9 | High | Efficiency |
| R14 | Robust PER, priority trees, and coverage-aware sampling | 5 | 4 | 8 | Medium | Efficiency/Learning |
| R15 | Measured mixed precision, kernel dispatch, and compilation | 6 | 3 | 7 | Medium | Efficiency |
| R16 | Cross-scale latent/object attention with pooled residual | 4 | 5 | 8 | Medium | Learning/Efficiency |
| R17 | Action-conditioned predictive representation objectives | 4 | 6 | 9 | Medium | Learning |
| R18 | Adaptive replay ratio and selective plasticity control | 3 | 6 | 8 | Medium | Learning |
| R19 | Fast recurrent memory plus gated long-context branch | 2 | 7 | 7 | Low | Learning |
| R20 | Batched/vectorized actors and staged async collection | 5 | 4 | 7 | Medium | Efficiency |
| R21 | IQN/FQF variants and structured ensemble adapters | 4 | 5 | 7 | Medium | Learning/Efficiency |
| R22 | Conditional dense/grouped convolution and temporal FiLM/SE | 5 | 4 | 7 | Medium | Learning/Efficiency |
| R23 | Soft motion/object branch with static-context retention | 3 | 6 | 8 | Low–medium | Learning |
| R24 | Calibrated latent imagination and distributional planning teacher | 2 | 9 | 9 | Low–medium | Learning |
| R25 | Diffusion visual teacher and selective distillation | 1 | 9 | 6 | Low | Learning |
| R26 | Multi-policy value-scale control and off-policy trace research | 2 | 7 | 8 | Low–medium | Learning |
| R27 | Interaction-aware experiments and multiobjective selection | 5 | 3 | 9 | High | Validity |

## 1. Ordered by ease of implementation

Descending E; ties use higher I, then lower D. Prerequisites still govern execution.

| Rank | ID | Recommendation | E | D | I |
|---:|---|---|---:|---:|---:|
| 1 | R01 | Truthful run identity, pinned environment, and manifest | 9 | 1 | 7 |
| 2 | R03 | Repair configuration, optional modes, and initialization | 8 | 3 | 7 |
| 3 | R04 | Profile the full path and repair diagnostics | 8 | 2 | 6 |
| 4 | R02 | Independent evaluation and meaningful contract tests | 7 | 3 | 9 |
| 5 | R10 | Whole-network targets, optimizer coverage, and train modes | 6 | 4 | 10 |
| 6 | R05 | Complete checkpoints and explicit resume semantics | 6 | 4 | 8 |
| 7 | R15 | Measured mixed precision, kernel dispatch, and compilation | 6 | 3 | 7 |
| 8 | R08 | Chronologically aligned online/target recurrence | 5 | 5 | 10 |
| 9 | R09 | True n-step returns and pairwise quantile loss | 5 | 5 | 10 |
| 10 | R27 | Interaction-aware experiments and multiobjective selection | 5 | 3 | 9 |
| 11 | R14 | Robust PER, priority trees, and coverage-aware sampling | 5 | 4 | 8 |
| 12 | R11 | Bootstrap masks/priors and coordinated exploration noise | 5 | 5 | 8 |
| 13 | R20 | Batched/vectorized actors and staged async collection | 5 | 4 | 7 |
| 14 | R22 | Conditional dense/grouped convolution and temporal FiLM/SE | 5 | 4 | 7 |
| 15 | R07 | Correct actor state, boundaries, and sequence metadata | 4 | 6 | 10 |
| 16 | R13 | Bounded encoder and exact quantile/head chunk execution | 4 | 5 | 9 |
| 17 | R17 | Action-conditioned predictive representation objectives | 4 | 6 | 9 |
| 18 | R16 | Cross-scale latent/object attention with pooled residual | 4 | 5 | 8 |
| 19 | R21 | IQN/FQF variants and structured ensemble adapters | 4 | 5 | 7 |
| 20 | R12 | Frame-addressed replay and bounded sequence indexing | 3 | 7 | 10 |
| 21 | R06 | Own recurrent learner and documented SB3 adapters | 3 | 8 | 10 |
| 22 | R18 | Adaptive replay ratio and selective plasticity control | 3 | 6 | 8 |
| 23 | R23 | Soft motion/object branch with static-context retention | 3 | 6 | 8 |
| 24 | R24 | Calibrated latent imagination and distributional planning teacher | 2 | 9 | 9 |
| 25 | R26 | Multi-policy value-scale control and off-policy trace research | 2 | 7 | 8 |
| 26 | R19 | Fast recurrent memory plus gated long-context branch | 2 | 7 | 7 |
| 27 | R25 | Diffusion visual teacher and selective distillation | 1 | 9 | 6 |

## 2. Ordered by least architectural change

Ascending D; ties use higher I, then higher E. Low change is not automatically the preferred research endpoint.

| Rank | ID | Recommendation | D | E | I |
|---:|---|---|---:|---:|---:|
| 1 | R01 | Truthful run identity, pinned environment, and manifest | 1 | 9 | 7 |
| 2 | R04 | Profile the full path and repair diagnostics | 2 | 8 | 6 |
| 3 | R02 | Independent evaluation and meaningful contract tests | 3 | 7 | 9 |
| 4 | R27 | Interaction-aware experiments and multiobjective selection | 3 | 5 | 9 |
| 5 | R03 | Repair configuration, optional modes, and initialization | 3 | 8 | 7 |
| 6 | R15 | Measured mixed precision, kernel dispatch, and compilation | 3 | 6 | 7 |
| 7 | R10 | Whole-network targets, optimizer coverage, and train modes | 4 | 6 | 10 |
| 8 | R05 | Complete checkpoints and explicit resume semantics | 4 | 6 | 8 |
| 9 | R14 | Robust PER, priority trees, and coverage-aware sampling | 4 | 5 | 8 |
| 10 | R20 | Batched/vectorized actors and staged async collection | 4 | 5 | 7 |
| 11 | R22 | Conditional dense/grouped convolution and temporal FiLM/SE | 4 | 5 | 7 |
| 12 | R08 | Chronologically aligned online/target recurrence | 5 | 5 | 10 |
| 13 | R09 | True n-step returns and pairwise quantile loss | 5 | 5 | 10 |
| 14 | R13 | Bounded encoder and exact quantile/head chunk execution | 5 | 4 | 9 |
| 15 | R11 | Bootstrap masks/priors and coordinated exploration noise | 5 | 5 | 8 |
| 16 | R16 | Cross-scale latent/object attention with pooled residual | 5 | 4 | 8 |
| 17 | R21 | IQN/FQF variants and structured ensemble adapters | 5 | 4 | 7 |
| 18 | R07 | Correct actor state, boundaries, and sequence metadata | 6 | 4 | 10 |
| 19 | R17 | Action-conditioned predictive representation objectives | 6 | 4 | 9 |
| 20 | R18 | Adaptive replay ratio and selective plasticity control | 6 | 3 | 8 |
| 21 | R23 | Soft motion/object branch with static-context retention | 6 | 3 | 8 |
| 22 | R12 | Frame-addressed replay and bounded sequence indexing | 7 | 3 | 10 |
| 23 | R26 | Multi-policy value-scale control and off-policy trace research | 7 | 2 | 8 |
| 24 | R19 | Fast recurrent memory plus gated long-context branch | 7 | 2 | 7 |
| 25 | R06 | Own recurrent learner and documented SB3 adapters | 8 | 3 | 10 |
| 26 | R24 | Calibrated latent imagination and distributional planning teacher | 9 | 2 | 9 |
| 27 | R25 | Diffusion visual teacher and selective distillation | 9 | 1 | 6 |

## 3. Ordered by predicted impact

Descending I; ties use higher E, then lower D. This view includes both enabling fixes and research upside; use the impact type and confidence before comparing them.

| Rank | ID | Recommendation | I | Confidence | E | D |
|---:|---|---|---:|---|---:|---:|
| 1 | R10 | Whole-network targets, optimizer coverage, and train modes | 10 | High | 6 | 4 |
| 2 | R08 | Chronologically aligned online/target recurrence | 10 | High | 5 | 5 |
| 3 | R09 | True n-step returns and pairwise quantile loss | 10 | High | 5 | 5 |
| 4 | R07 | Correct actor state, boundaries, and sequence metadata | 10 | High | 4 | 6 |
| 5 | R12 | Frame-addressed replay and bounded sequence indexing | 10 | High | 3 | 7 |
| 6 | R06 | Own recurrent learner and documented SB3 adapters | 10 | High | 3 | 8 |
| 7 | R02 | Independent evaluation and meaningful contract tests | 9 | High | 7 | 3 |
| 8 | R27 | Interaction-aware experiments and multiobjective selection | 9 | High | 5 | 3 |
| 9 | R13 | Bounded encoder and exact quantile/head chunk execution | 9 | High | 4 | 5 |
| 10 | R17 | Action-conditioned predictive representation objectives | 9 | Medium | 4 | 6 |
| 11 | R24 | Calibrated latent imagination and distributional planning teacher | 9 | Low–medium | 2 | 9 |
| 12 | R05 | Complete checkpoints and explicit resume semantics | 8 | High | 6 | 4 |
| 13 | R14 | Robust PER, priority trees, and coverage-aware sampling | 8 | Medium | 5 | 4 |
| 14 | R11 | Bootstrap masks/priors and coordinated exploration noise | 8 | Medium | 5 | 5 |
| 15 | R16 | Cross-scale latent/object attention with pooled residual | 8 | Medium | 4 | 5 |
| 16 | R18 | Adaptive replay ratio and selective plasticity control | 8 | Medium | 3 | 6 |
| 17 | R23 | Soft motion/object branch with static-context retention | 8 | Low–medium | 3 | 6 |
| 18 | R26 | Multi-policy value-scale control and off-policy trace research | 8 | Low–medium | 2 | 7 |
| 19 | R01 | Truthful run identity, pinned environment, and manifest | 7 | High | 9 | 1 |
| 20 | R03 | Repair configuration, optional modes, and initialization | 7 | High | 8 | 3 |
| 21 | R15 | Measured mixed precision, kernel dispatch, and compilation | 7 | Medium | 6 | 3 |
| 22 | R20 | Batched/vectorized actors and staged async collection | 7 | Medium | 5 | 4 |
| 23 | R22 | Conditional dense/grouped convolution and temporal FiLM/SE | 7 | Medium | 5 | 4 |
| 24 | R21 | IQN/FQF variants and structured ensemble adapters | 7 | Medium | 4 | 5 |
| 25 | R19 | Fast recurrent memory plus gated long-context branch | 7 | Low | 2 | 7 |
| 26 | R04 | Profile the full path and repair diagnostics | 6 | High | 8 | 2 |
| 27 | R25 | Diffusion visual teacher and selective distillation | 6 | Low | 1 | 9 |

## Predicted consequences and evidence

Audit references A/B point to findings in report 01; paper names and design sections are expanded in reports 02–05. Each row describes what its impact score actually means.

| ID | Expected consequence and principal limitation | Evidence / rationale |
|---|---|---|
| R01 | Make results reproducible and separate active DQN from intended recurrent experiments; no direct reward gain claimed. | A01/A08 |
| R02 | Prevents false success and protocol mistakes; enables trustworthy comparisons rather than directly raising game score. | A07; C12–13 |
| R03 | Activates currently broken options and removes accidental parameter inflation; learning effects of corrected initialization remain uncertain. | A02/A04; mode table |
| R04 | Identifies whether encoder, replay, target, or actors dominate; instrumentation itself is an enabling step with small overhead. | A05/A06 |
| R05 | Reduces lost experiment work and permits repeatable continuation; exact simulator resume may require extra support. | A08; B01 |
| R06 | Removes construction, optimizer, and lifecycle blockers; essential to activate the intended agent, not a forecast score multiplier. | B01/B02 |
| R07 | Prevents stale observations, post-state storage, reset leakage, and invalid hidden axes; makes temporal learning meaningful. | B03–B05 |
| R08 | Eliminates future-context contamination of early targets; necessary for any defensible recurrent learning result. | B06 |
| R09 | Restores the advertised learning objective and resolves shape failures; raises pairwise compute, requiring exact chunking. | B07/B08 |
| R10 | Ensures the intended parameters learn and target parameters follow a known schedule; avoids silent nonlearning. | B02/B09/B10 |
| R11 | May improve deep exploration and calibrated diversity; can hurt dense-reward efficiency if noise or priors dominate. | B10; method review |
| R12 | Makes long-history storage feasible without materializing every stack/window; substantial indexing complexity replaces duplicated bytes. | B11 |
| R13 | Controls activation and pairwise-loss memory while preserving sequence semantics; may trade extra recomputation for feasible batches. | B11; tensor spec |
| R14 | Reduces sampling overhead and priority collapse; separate value/dynamics priorities can improve coverage but need bias accounting. | B12 |
| R15 | Potentially improves throughput without changing method families; gains depend on hardware/backend and numerical stability. | A06 |
| R16 | May preserve small-object information and enable fine/coarse interaction; can add cost unless dense passes are reorganized. | A05/A06 |
| R17 | Strong sample-efficiency potential by supplying temporal supervision; extra updates and gradient interference can offset wall-clock benefit. | SPR/BBF/TWISTER |
| R18 | May sustain useful learning from replay and large encoders; resets can disrupt memory, targets, and uncertainty. | BBF/ReDo/PLASTIC |
| R19 | Potential benefit on long-delay/partial-observation tasks; considerable replay-state and compute cost with uncertain general benefit. | GTrXL; temporal spec |
| R20 | Improves device utilization if actor batch-one work is limiting; more actors can reduce replay per transition unless schedules change. | A06; ADR-009 |
| R21 | Can allocate quantile/ensemble capacity more effectively; introduces estimator changes and uncertainty-calibration work. | QR/IQN/FQF/priors |
| R22 | Retains channel/spatial conditioning with more intentional compute; routing or bottleneck changes may sacrifice useful capacity. | A02/A03 |
| R23 | May improve moving/tiny-object representation; motion is not synonymous with relevance, and added supervision changes benchmark assumptions. | DyMoDreamer; visual spec |
| R24 | Very high sample-efficiency ceiling; model exploitation, extra compute, and target incompatibility make realized benefit uncertain. | DreamerV3/EZV2/Simulus |
| R25 | Potential high-fidelity gains for specific visual failures; high training cost gives weaker expected overall value than latent prediction first. | DIAMOND |
| R26 | May improve sparse/long-horizon tasks and stale replay; requires behavior metadata and a derived distributional correction. | Agent57/MEME |
| R27 | Finds useful combinations and exposes tradeoffs; costs experiment budget but prevents selecting a noisy or compute-incomparable winner. | evaluation spec |

## Recommended implementation order and dependencies

| Stage | Recommendations | Entry condition | Result to establish |
|---|---|---|---|
| Establish trustworthy reference | R01–R05, R27 | Existing notebook fingerprint preserved | Reproducible active-DQN reference, feature-to-test inventory, correct evaluation, valid input tests, useful profile |
| Repair complete intended learner | R06–R11 | Pinned interfaces and bounded test environment | Correct recurrent distributional bootstrapped learning; no future/reset leakage |
| Make the full method feasible | R12–R15 | Correct tensors, target semantics, and capacity units | Full intended configuration runs end to end with bounded RAM/VRAM, exact chunked loss, and practical replay throughput |
| Strengthen the central combination | R16–R18, R20–R23 | P1 passes correctness and multi-seed screening | Better use of large visual model, replay, exploration, and temporal supervision |
| Explore long-horizon and model-based branches | R19, R24–R26 | Predictive calibration, robust evaluation, adequate compute | Measured value from long memory, latent planning, or visual teachers |

R07/R08/R09/R10 are coordinated parts of one correctness repair; completing only one does not produce a valid advanced agent. R12/R13 are required before attempting the commented large configuration. R15 follows profiling, and R20 must preserve update ratios when actor count changes. R18 requires reliable learning/plasticity diagnostics. R24 depends on R17 plus calibrated model error; R25 depends on a demonstrated visual-fidelity bottleneck, rather than novelty alone.

## Preferred target and alternatives

**Preferred:** P2 in the architecture specification: recurrent distributional bootstrap ensemble, the full refined visual stack, action-conditioned predictive learning, controlled replay/plasticity, and explicit exploration roles. It offers the best balance of innovative combinations, relevance to the notebook, and testable implementation.

**Higher ceiling:** P3 adds stochastic latent planning and distillation, with a diffusion teacher as a later optional branch. Its sample-efficiency upside is larger and its uncertainty/cost are also larger.

**Lower migration alternative:** repair the custom SB3 subclass in place with pinned hooks, custom persistence, and explicit network ownership. This keeps more notebook structure but leaves more coupling to base-library internals; its future maintenance cost is higher. A smaller vanilla model is a comparator only. It cannot replace P1 or satisfy its acceptance gates.

## Limits of this review

The historical package set, exact emulator protocol, completed checkpoints, and multi-seed evaluation results are not available. The notebook's T4 metadata is not a verified current hardware inventory. CPU probes used the installed local packages, which differ from notebook comments. Performance arithmetic is labeled as calculation; no throughput improvement or reward improvement has been measured. New research combinations are hypotheses with explicit acceptance experiments, not reproduced results.

