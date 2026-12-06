# Distributional value and exploration review

**Reviewed upstream main** `02690c50b49d859f55e6b7d581b4bad915d214a5`
**Notebook SHA-256** `b675160ef42cbc38bb6bf77fc7b899eb21a8fc27f293d2d3720a40cd08688a31`

## Conclusion

The active path is ordinary SB3 DQN, not quantile DQN. Two active input-contract defects can produce misleading evaluation receipts or degenerate stochastic policies with noncanonical inputs. Separately, the dormant quantile ensemble has P1 correctness blockers. Its dueling centering and intended lane-specific head selection are worth preserving. Neither the active feedforward smoke nor the repository's synthetic Gate 1 guards establishes native P1 integration.

The repository-specific `train-atari-agent` and `rl-hyperparameter-tuning` skills guided the comparison to the pinned Assault profile. No generic algorithms, sweeps, larger training runs, or changes to the notebook were used.

## Active reference findings

### VAL-01 · P2 · The evaluator accepts an incompatible action space

`src/atari_rl/evaluation.py:251–285,315–343` loads the model without an environment, checks image shape and model options, then builds the evaluation environment and starts predicting. The normal SB3 load check for environment spaces is conditional on passing an environment. Neither a file digest nor matching image shapes checks the action space. Training records the action meanings in its effective protocol (`src/atari_rl/training.py:190–201`), but evaluation does not compare their ordered meanings before rollout. A mismatched action may be legal numerically and still exclude valid actions or denote a different action.

**Observed.** With the pinned SB3 2.7.1 code, a genuine in-memory reference DQN archive with `Discrete(2)` was evaluated by the real `evaluate_checkpoint` path against a one-step `Discrete(7)` fixture. The SB3 space validator rejected this pair, but the evaluator produced action `0` and a `completed` receipt. The fixture substituted only manifest/checkpoint I/O, the actual environment, and the final receipt write. It used SHA-256-checked in-memory ZIP bytes and the real width, normalization, and prediction paths. This is not an observed mismatch in the canonical ALE run.

**Repair and acceptance.** Compare the checkpoint's observation/action spaces with the freshly created environment before the first prediction, inside the environment-close guard. Compare ordered action meanings with the training protocol when the archive supplies them. Test that the incompatible two-versus-seven case fails even when its chosen action is legal, that differing order with equal cardinality is rejected when both action lists are known, and that both matching Assault profiles still pass. Treat absent legacy action meanings as unavailable evidence, not a verified match.

### VAL-02 · P2 · The runner accepts invalid epsilon probabilities

`src/atari_rl/config.py:92–107` does not validate the exploration probabilities from the input TOML and `src/atari_rl/training.py:48–56` forwards them to SB3. The stochastic evaluator similarly reports the checkpoint's `exploration_rate` without checking it (`src/atari_rl/evaluation.py:333–362`). A value above one always takes the random branch, and a negative value never takes it, despite the run being labeled stochastic. The pinned settings `1.0 → 0.01` are valid.

**Observed.** An in-memory TOML with initial epsilon `1.5` and final epsilon `-0.2` passed the real resolver and built the reference DQN. Its schedule returned both invalid endpoints. Seed-42 stochastic predictions from a toy greedy-action-6 fixture were `[0,5,4,3]` at `1.5` and `[6,6,6,6]` at `-0.2`. No training ran.

**Repair and acceptance.** Reject nonfinite, boolean, and out-of-range epsilon endpoints before construction without silently clamping an experiment. Apply the same probability contract to the saved effective epsilon before stochastic evaluation. Check both inclusive endpoints `0` and `1` with a seeded policy fixture, reject a finite value on either side of the interval and non-finite values, and verify deterministic mode still bypasses epsilon. Keep deterministic and stochastic results separate in the receipts.

## Dormant native P1 blockers

### VAL-03 · P1 · The C7 policy does not own the graph its actor and optimizer expect

`AtariCNN_EX.ipynb C7:L264–279,L313–326,L537–544` defines `_build_q_net` on a QR-DQN policy, passes a dueling option through parent kwargs, and expects an algorithm `np_random` generator. Locked sb3-contrib 2.7.1's QRDQN policy instead calls `make_quantile_net` from `_build`, optimizes `quantile_net.parameters()`, and has no `dueling` kwarg. A tiny untrained locked QRDQN instance and class-signature inspection confirmed the factory and RNG mismatch. `_build_q_net` cannot register the custom recurrent/head parameters in the base optimizer. Warm-up bypasses `predict` in the pinned off-policy collector, so attaching head and state progression only to a later predict call leaves the replay prefix inconsistent even after construction is repaired.

**Repair and acceptance.** Implement an explicit native owner for the online encoder/core/value graph, the frozen target graph and priors, and a separately seeded lane-level actor generator. Keep `use_rnn=false` on the independent reference. Test positive gradient/parameter changes for intended online components, exclusion of all target and prior parameters by identity, and exactly one history/head ownership update per observation during random warm-up as well as policy-driven collection. Do not treat constructing a standalone head as passing this gate.

### VAL-04 · P1 · A deterministic request can still use parameter noise

`C7:L58–86,L274–290,L332–385` combines the module training flag and `apply_noise` with OR. A deterministic call sets only `apply_noise=False`, leaving train-mode noise active. Stochastic prediction resamples on every call, couples it to the model-wide ambient RNG, and changes shared module flags. The copied target starts with sampled noise buffers and is not given its own refresh policy. The base QR-DQN mode setter covers its own quantile graph, not the custom added head graph. An independent scalar reconstruction of the OR condition gave `13.5` for train mode with noise requested off vs the mean-only `7.0` in eval mode.

**Repair and acceptance.** Separate `noise_mode` and explicit resampling from dropout/training mode. Address online learner, actor action, target, and evaluation noise independently. Use separate seeded generators or carry sample identities, define the actor resample boundary, and do not synchronize noise samples as trainable weights. Verify identical mean-only outputs after different preceding train/eval and stochastic calls, unchanged samples between permitted refreshes, changed stochastic outputs after an explicit refresh, and independently tested target behavior. Test episode head persistence separately from noise persistence.

### VAL-05 · P1 · Behavior-head identity cannot substitute for bootstrap membership or fixed priors

`C7:L152–160,L217–229,L470–493` stores only the first behavior head of a sequence and trains that one head for every learning position. It has no independent membership mask or frozen-prior branch. A collected reward can be valid training data for multiple hypotheses, and a behavior-head change at a reset cannot be expressed by the first head ID. The apparent ensemble can underexpose heads, and diversity cannot be attributed to priors that have not been implemented. The distinction is specified in `reports/03_ARCHITECTURE_SPEC_AND_ADRS.md:61–77,127–137,159–161`.

**Repair and acceptance.** Make one head assignment per real actor episode and preserve its ID as behavior metadata. Select that head for acting. Separately store head membership and make its learning contribution explicit at `[B,U,K]` after expanding any sequence mask. Check at least one multi-head membership and a mixed-head batch where action selection differs from aggregate value. Specify the no-member policy and test it without misreporting the effective sampling distribution. Freeze prior parameters, exclude them from optimizer groups, round-trip their outputs/state, and distinguish a fixed function of frozen features from fixed weights receiving changing online features. Report per-head data exposure rather than extrapolating from aggregate loss.

### VAL-06 · P1 · The quantile objective pairs only corresponding indices

`C7:L470–505` is intentionally head-specific for action choice, but forms a diagonal `smooth_l1_loss(q_a, td_target)` rather than all predicted/target quantile pairs. The extra singleton axes on `taus` do not construct pairs. With predicted `[0,2]`, target `[1,4]`, `tau=[0.25,0.75]` and `kappa=1`, the independent mean over all pairs is `0.5625` versus `0.625` for the diagonal. `tests/test_gate1.py:38–42` validates only a reference helper with one target quantile, not the production loss.

**Repair and acceptance.** Gather the same head's target quantiles at the action maximizing its corresponding **online** quantile mean. Keep chronological alignment and true n-step continuation independent of head choice. Implement exact residuals over `[B,U,K,N_pred,N_target]`, apply valid-time and membership masks and one importance weight per sequence, and state the reduction. Test both equal and unequal quantile counts, unequal batch/time/head/action sizes and `B=1`, masking and independent gradients. Compare chunked and unchunked exact calculations before increasing throughput. For the proposed `64×80×10×200×200` FP32 workload, one fully materialized pair tensor alone would be 7.629 GiB, not a measured memory peak.

## What to preserve and verify next

- `C7:L135–146` centers dueling advantages over **actions**, preserving each quantile's value when averaged over the action dimension. The nondueling path directly emits action-by-quantile outputs. `C7:L361–372` has a valid lane-specific gather contract when given `[B,1,K,A,N]`. A shape witness with `B=3,U=5,K=2,A=4,N=7` selected actions `[3,0,3]` with assigned heads versus `[0,0,0]` with ensemble mean. Tied greedy values use the first action index. Test one and all-head forms, valid head indices, ties, and both dueling modes separately at the real interface.
- The pinned profile has one scalar Q per action, CPU mode, seven ALE action meanings, `n_steps=1` and no recurrence. The configured `model.num_heads=8` is the attention head count, not a value ensemble. Its stochastic evaluation is checkpoint epsilon-greedy, not NoisyNet. The toy evaluation tests at `tests/test_evaluation.py:58–61` check the flag passed to a stub, not the real stochastic branch. Keep a seeded real-model epsilon check distinct from ALE-dependent results.
- The evidence is compatible with the existing historical audit. The C7 Breakout score is not a measured baseline. C11 ran the ordinary feedforward Assault DQN, and the tracked historical receipt has neither a completed checkpoint nor an independent evaluation. Do not use the saved rolling training reward to rank new exploration modes.

## Evidence and scope

Read the notebook source only (C7 and C11), the active `training.py`, `evaluation.py`, `config.py`, `protocol.py`, `artifacts.py`, `counters.py` and CLI, `configs/assault.toml`, `pyproject.toml`, `docs/feature-inventory.md`, README, repository instructions and the specialist brief, the two assigned skill files, reports `01` through `05` as relevant, and the Gate 1, reference, and evaluation tests. Checked the installed pinned SB3 DQN/off-policy and sb3-contrib QRDQN source. No mem0ry4ai search tool was exposed.

After verifying `receipts/01-locked-sync.json` recorded exit 0, three bounded `checkout/.venv/bin/python -B -` here-doc probes returned exit 0 with no error output. Their observed outputs are reported above. They were the in-memory two-action checkpoint paired with a seven-action toy environment, independent shape and scalar witnesses, and the in-memory TOML plus locked QRDQN interface probe. No notebook code was executed, no training or ROM evaluation was run, and no shared suite was rerun by this specialist. The two toy environments do not establish a baseline score, throughput, or full P1 acceptance.

Pinned sources for cross-checking include the [architecture contracts](https://github.com/dhar174/atari_advanced_rl_experiment/blob/02690c50b49d859f55e6b7d581b4bad915d214a5/reports/03_ARCHITECTURE_SPEC_AND_ADRS.md#L61-L79), the [Gate 1 criteria](https://github.com/dhar174/atari_advanced_rl_experiment/blob/02690c50b49d859f55e6b7d581b4bad915d214a5/reports/04_EXPERIMENTS_AND_ACCEPTANCE.md#L21-L49), and the [historical receipt](https://github.com/dhar174/atari_advanced_rl_experiment/blob/02690c50b49d859f55e6b7d581b4bad915d214a5/docs/historical-assault.json#L39-L56).
