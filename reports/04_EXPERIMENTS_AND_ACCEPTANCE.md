# Experimental program and acceptance criteria

## Outcome definitions

The principal outcome is improvement in game return at a stated real-interaction and compute budget. Supporting outcomes are sample efficiency, learner/actor throughput, inference latency, peak RAM/VRAM, failure rate, and robustness across seeds/games. The optimization objective is a Pareto frontier across these outcomes, not a single weighted score chosen after seeing results.

No experiments in this document have been run. The checks below are proposed acceptance criteria for implementation. Existing evidence consists of notebook inspection and the bounded probes listed in [the evidence report](05_EVIDENCE_AND_SOURCES.md).

The [feature preservation rule](../README.md#feature-preservation) is a release requirement. A reduced reference, toy fixture, or ablation can establish a specific result but cannot establish that the full existing design works.

## Gate 0 — Reconstruct a truthful reference

Archive the existing notebook hash, its saved outputs, and the active configuration. Pin a compatible SB3/sb3-contrib/PyTorch/Gymnasium/ALE set. Record ROM provenance/checksums where available, environment ID, wrapper order, no-op starts, action repeat, max pooling, grayscale/resize, frame stack, sticky actions, reward clipping, life-loss handling, maximum episode duration, and action set.

Keep a historical-protocol reproduction and a modern standardized protocol as separate experiments. Changing from a legacy environment ID to a modern ALE ID can change defaults. Do not infer protocol equivalence from the game name. Do not silently combine emulator frameskip and wrapper repeat to multiply action repetition twice. [ALE documentation](https://ale.farama.org/environments/), [Gymnasium Atari preprocessing](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing)

Seed Python/NumPy/PyTorch, action spaces, and each environment with distinct recorded streams. Record actual package versions and hardware, not only install commands. Freeze the code/configuration used by each run. A manifest must distinguish an interrupted run, a valid resumed run, and a warm restart from weights.

**Pass condition:** a fresh-process, bounded reference experiment constructs the actual active DQN with the correct observation layout, writes a manifest/checkpoint, and evaluates on a separate environment with finite outputs. Record an inventory of active and dormant capabilities and modes, with notebook locations, intended behavior, and planned regression tests. Completion of this gate does not establish research superiority or satisfy P1 acceptance.

## Gate 1 — Prove the intended learner's contracts

Use toy environments and small tensors before Atari. These tests target real failure modes; they should not merely reproduce implementation expressions.

| Test | Adversarial setup | Required outcome | Related recommendation |
|---|---|---|---|
| Existing feature coverage | Exercise each inventoried active and dormant mode in a valid configuration | Each mode has a passing behavior test, including modes that were broken in the notebook | R01/R02/R03/R06 |
| Construction/optimizer ownership | Small custom policy and replay; enumerate parameter identities | Every intended online parameter belongs to the optimizer exactly once; target/prior parameters excluded; adapter signatures work | R06/R10 |
| One-step gradient effect | Known nonzero synthetic loss | Intended encoder/core/head parameters change; untouched target parameters do not; no NaN/Inf | R06/R09/R10 |
| Pixel normalization | All-zero, all-255, and patterned uint8 images | Values reach the encoder at the specified scale exactly once; HWC/CHW rules explicit | R03/R06 |
| Shape adversaries | Unequal B=3, U=5, K=2, A=4, N=7; batch one separately | Canonical shapes, no accidental broadcasting, correct masks | R07/R09 |
| Recurrent chronological oracle | Hand-computable cumulative-state toy recurrent core | Each next-state target depends only on its actual prefix; modifying future observations does not change earlier targets | R08 |
| Rollout/replay equivalence | Frozen parameters/noise, identical observation/action sequence | Stepwise actor outputs equal sequential replay outputs to a declared numerical tolerance | R07/R08 |
| Pre-state ownership | Observation uniquely increments toy state | Stored state precedes the first observation; action collection does not advance it twice | R07 |
| Terminal/truncated boundaries | Terminate at every possible sequence position; include autoreset sentinel | No reset observation used as terminal; no recurrence leakage; true terminal zeroes bootstrap; truncation follows explicit final-state rule | R07/R09 |
| Warm-up history | Random actions before learning starts | Hidden state processes observations despite random action selection | R07 |
| Actual n-step return | Rewards [1,2,3], gamma=0.5, bootstrap value=8 | Three-step target is 1+1+0.75+1=3.75; terminating after reward 2 yields 2.0 | R09 |
| Pairwise quantile oracle | Small known predicted/target quantiles | Agreement with an independently written nested-sum definition; finite-difference gradient spot check | R09 |
| Chunk equivalence | Full tensor versus quantile/head/encoder chunk versions, controlled RNG | Same objective and gradients within stated tolerance; no masked-value contribution | R13 |
| Bootstrap membership | Distinct head masks and fixed priors | Only included heads receive sample gradients; priors unchanged; each head has adequate data exposure | R11 |
| Deterministic behavior | Repeat observations/states after different training mode calls | Mean-parameter deterministic output reproducible; noise schedule explicitly restored | R10/R11 |
| Target scheduling | Known online perturbation, tau=0/1 and intermediate tau | Correct entire-network interpolation at the specified counter; buffer/noise policy independently verified | R10 |
| Replay wraparound | Tiny ring, overwritten predecessors/successors, mixed episode lengths | Invalid windows unavailable; all sampled references current; stacks/lookahead reconstruct correctly | R12 |
| PER pathologies | Zero/NaN/extreme priorities, duplicate indices, tiny buffer | Clear rejection/sanitization policy; finite positive probabilities; deterministic duplicate reduction | R14 |
| Replay distribution | Known small priority set, many draws | Empirical frequencies consistent with specified mixture; IS weights computed from that same probability | R14 |
| Memory causality | Long-context attention/SSM branch with reset masks | No future or prior-episode information reaches a prediction; streaming and replay states agree | R19 |
| Checkpoint roundtrip | Save all supported states; resume next update on same fixed batch | Parameters, optimizer, counters, RNG and replay semantics match; exact simulator resume claimed only if tested | R05 |

**Pass condition:** the full P1 agent passes the applicable tests and completes a short toy-task learning run. A passing forward pass alone is insufficient. Preserve unsuccessful test evidence until corrected. A broken or untested existing optional mode remains an open blocker, not an unsupported exception. Mutually exclusive modes have separate tests. Tests for future additions apply when those additions are introduced.

## Gate 2 — Establish resource feasibility and numerics

Profile separate stages: environment stepping, actor preprocessing, actor encoder, recurrent core, value heads, sequence sampling, host-to-device transfer, learner encoder, online/target recurrence, pairwise loss, backward, optimizer, and logging. Record p50/p95 latency, warm-up/compile time, real decisions per second, learner updates per second, peak allocated/reserved GPU memory, host RSS, and replay bytes.

Run profiles after warm-up and over meaningful steady-state windows. The notebook's pre-learning FPS and cumulative post-learning FPS are not comparable measurements of encoder efficiency. Sampling, training, and exploration behavior change during that run. The last 26 FPS value is a useful historical observation, not an attribution of a bottleneck.

Try optimizations in this order: bounded data staging, unnecessary graph removal, exact chunking/checkpointing, measured image memory format, autocast with FP32-sensitive reductions, and compilation of stable-shape compute. The current attention already disables weight recording in its default path; verify dispatch before claiming a fused-kernel gain. [PyTorch MHA](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MultiheadAttention.html)

FP16 versus BF16 must follow actual device support. Do not prescribe BF16 or a particular FlashAttention backend because the notebook metadata says T4. Keep Bellman accumulation, priority arithmetic, and delicate quantile reductions in FP32 initially. Validate gradients and action agreement against an FP32 reference. Use loss scaling as appropriate for FP16; detect overflow rather than interpreting skipped updates as productive learning.

### Counter and replay-ratio definitions

- **Real agent decisions:** action selections applied to one environment; sum across actors.
- **Vector steps:** a batch step over all environments; not the same as real decisions.
- **Emulator frames:** actual frames advanced; nominal repeat four gives about four frames per decision but boundaries and wrappers require explicit accounting.
- **Optimizer updates per decision:** G / D for G gradient updates after D real decisions.
- **Sampled transitions per decision:** G×batch_size / D for feedforward training.
- **Sampled valid learning positions per decision:** G×B×u_valid / D for sequence training; report whether counting a position once or once per trained head.
- **Burn-in and imagined work:** report separately; neither is newly acquired real experience.

For the active one-environment setup, one gradient update per four decisions gives 0.25 updates/decision and batch 32 gives eight sampled transitions/decision. With 16 environments, four vector steps and one update give only 1/64 updates/decision. Holding numerical `train_freq=4` constant therefore does not hold reuse constant. With B=64 and u=80, a single update processes 5,120 learning positions before masking, not 64 transitions.

### Planning compute without invented speedups

Let G be games, S seeds, D decisions per run, and r measured complete-system decisions/second. Approximate training wall time is `G*S*D/r`, adjusted for parallelism and overhead. Evaluation, tuning failures, teacher training, and compilation belong in the total budget.

At the historical 26 decisions/second, six games × five seeds × 100,000 decisions would be about **32.1 aggregate hours**. This is only arithmetic using the incomplete feedforward run's cumulative rate; it is not a P1/P2/P3 forecast. It also excludes evaluation and assumes a constant rate, which is unverified. Measure each candidate before committing a campaign budget.

**Pass condition:** run the full intended P1 configuration end to end at its declared target steady-state shape. Exercise collection, sequence replay, recurrent distributional updates with exploration intact, checkpointing, and independent evaluation. Record finite loss/gradients, bounded host memory and queue size, wall-clock work, and the proposed 20% working-memory headroom on the chosen device. Reducing model capacity, heads, quantiles, or unroll length, or disabling an existing feature, cannot satisfy the full-design gate. The 20% threshold is a proposed operational target, not a literature constant.

## Gate 3 — Screen complete combinations

Use a development suite spanning several bottlenecks. A proposed initial suite is Assault, Breakout, Pong, Seaquest, Qbert, and Frostbite; this is a hypothesis-driven selection, not a representative substitute for the full benchmark. Add a sparse-reward stress task such as Montezuma's Revenge and a controlled partial-observability/delayed-cue task as separately labeled tests. Do not overinterpret all-zero sparse-task runs at very small budgets.

Run at least three independent seeds for early rejection, then at least five for candidate comparison, increasing replication when intervals remain wide. These counts are planning floors, not guarantees of statistical power. Seed distributions and effect sizes determine the required final sample size. Predeclare horizons, evaluation cadence, number of full episodes per evaluation, and stopping rules before training.

| Experiment | Complete treatment comparison | Main question | Acceptance evidence |
|---|---|---|---|
| X01 | Standard DQN + conventional encoder versus standard DQN + current/repaired custom encoder | Does visual complexity help before changing the learner? | Equal-data and equal-compute score curves, with model sizes and throughput |
| X02 | Custom encoder + valid feedforward Rainbow-family agent versus complete P1 | Does recurrence/bootstrap composition help? | Memory-task gain plus no unexplained protocol differences |
| X03 | P1 with compact/intentionally expanded/conditioned SE and dense/grouped residual variants | How should conditioning capacity be allocated? | Gate behavior, small-object performance, return per GPU-hour |
| X04 | P1 versus P1 + latent cross-scale queries | Does early cross-scale interaction beat only late fusion? | Object-retention probes and paired game/seed effects |
| X05 | P1 + representation prediction, P1 + higher replay/plasticity, and P1 + both | Do dense temporal supervision and reuse reinforce one another? | Interaction estimate, latent quality, recovery after plasticity interventions |
| X06 | Bootstrap priors/masks × coordinated NoisyNet schedules | Are exploration mechanisms complementary? | Head diversity, exploratory visitation, equal-budget return; deterministic evaluation fixed |
| X07 | P2 with QR, IQN, or FQF under matched resource budgets | Is distributional capacity more effectively allocated? | Distributional loss/calibration and learning outcomes, not just mean Q magnitude |
| X08 | P2 + slow attention/SSM memory | Is long context worth its state/compute cost? | Delayed-cue success and causal-state equivalence |
| X09 | P2 + soft motion/object branch | Do dynamics cues preserve tiny objects without suppressing static context? | Motion/static probes and per-game failure analysis |
| X10 | P2 + model auxiliary only versus + short planning teacher | Does control benefit beyond representation learning? | Real-data returns and calibrated model error versus horizon |
| X11 | Latent teacher versus latent + diffusion visual teacher | Is high-fidelity modeling the limiting factor? | Improved visual/control fidelity and net GPU-hour benefit including teacher |
| X12 | Complete synchronous configuration versus versioned asynchronous actors | Is collection or learning the practical bottleneck? | Matched reuse ratio, bounded lag, throughput and score consistency |

Explicitly labeled diagnostic comparisons may turn off a component to identify its contribution. They do not replace the complete configuration or count toward its acceptance. When an interaction is harmful, investigate scheduling, normalization, masks, or parameter sharing without removing the existing capability.

## Gate 4 — Quantify interactions and avoid winner selection bias

For two binary components A and B, estimate `interaction = score(A+B) - score(A) - score(B) + score(neither)` on a consistent normalized metric and matched budgets. Include uncertainty; correlated seeds/tasks and nonlinear aggregate metrics complicate interpretation. Also report raw per-game changes. For many methods, use a fractional factorial or carefully chosen pairwise design, then confirm interactions in full configurations. A full 2^K sweep is unnecessary and usually infeasible.

Use Bayesian or multi-fidelity search only within a declared development budget. Early learning curves can disadvantage methods whose exploration or world-model training pays off later; provide a minimum development horizon before pruning. Freeze finalists before evaluating on held-out seeds/games. Do not tune priors, reward normalization, novelty weights, or score aggregation on the final test set.

Report return distributions, learning-curve area under the same real-decision grid, time-to-predeclared score thresholds, aggregate IQM with stratified bootstrap intervals, and performance profiles/probability of improvement where appropriate. Avoid averaging raw Atari scores across games. Human normalization should use a named fixed reference table; document near-zero denominators, negative values, and any clipping rather than silently modifying them. [Statistical Precipice / rliable](https://arxiv.org/abs/2108.13264)

Failed, divergent, or interrupted runs remain in the experimental accounting. A hardware interruption can be rerun under a predeclared policy, but a learning divergence is an outcome. Report best, typical, and worst behavior; do not select the best checkpoint using test episodes and then treat those episodes as unbiased evaluation.

**Suggested promotion rule:** a candidate should show a practically useful benefit on a prespecified outcome with an uncertainty interval that supports it, remain within its declared compute envelope, and have no unexplained catastrophic regressions. If intervals are wide, classify the result as inconclusive. A new method with useful task-specific gains can remain an optional expert/branch even when it is not the universal default.

## Gate 5 — Validate imagination before trusting it

Hold out real trajectories by episode and policy version. Measure one- and multi-step latent/reward/continuation prediction, action-conditioned error, small-object trajectory error, and eventual real-return error. Assess whether disagreement predicts those errors; raw ensemble variance alone is insufficient. Plot calibration separately by game and rollout horizon.

Compare zero imagination, fixed short horizon, and uncertainty-gated horizon. Include a corrupted-model intervention: the gate should reduce reliance on a deliberately degraded predictor. Keep real and synthetic sample counters separate. For a planning teacher, compare its chosen action to real-environment outcomes under a fixed evaluation budget; include its planning latency and training cost.

The first acceptable use of a model can be better representation or a teacher with bounded influence. It need not immediately replace Bellman targets. Any synthetic value target requires a documented projection/mixing rule for quantile distributions and an explicit maximum weight. Endogenously generated uncertainty can be gamed by shared models, so monitor disagreement collapse and out-of-distribution states.

## Required run artifacts for future implementation

| Artifact | Minimum contents |
|---|---|
| Manifest | Code/notebook hash, config, dependency versions, hardware, seeds, protocol, counters, start/end status |
| Metrics | Per-game/seed evaluation, training losses, update ratios, actor lag, memory, latency, error and failure events |
| Checkpoint | Online/target networks, optimizer/scaler, prior parameters, RNG, schedules, sampler state, replay metadata or declared replay recovery |
| Evaluation record | Independent env seed/protocol, full-game extrinsic returns, action-selection mode, episode lengths, checkpoint identity |
| Research record | Hypothesis, dependencies, budgets, comparison arms, acceptance rule, result and uncertainty, follow-up decision |
| Architecture record | Chosen ADR variant, deviations, feature inventory with regression evidence, unresolved mode blockers, state/schema version |

The current report proposes these artifacts; it has not created training configurations or checkpoint files. Implementation should begin with the coordinated P1 correctness work, followed by resource feasibility and the P2 interaction experiments.
