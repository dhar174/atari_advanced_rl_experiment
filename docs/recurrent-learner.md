# Native recurrent learner

[Issue #27](https://github.com/dhar174/atari_advanced_rl_experiment/issues/27)
implements the lifecycle in [ADR-001](../reports/03_ARCHITECTURE_SPEC_AND_ADRS.md#adr-001--own-the-recurrent-learner-adapt-sb3-at-documented-boundaries).
The CPU diagnostic exercises component ownership and state reconstruction.
Its score measures the fraction of synthetic decisions selecting action zero.
It provides no evidence of Atari performance or full P1 correctness.

## Run the diagnostic

From the repository root in the pinned Linux environment, run both commands
with the same new temporary directory.

```sh
out=$(mktemp -d)
uv run --frozen python tests/recurrent_smoke.py save configs/recurrent_smoke.toml "$out/state.pt"
uv run --frozen python tests/recurrent_smoke.py restore configs/recurrent_smoke.toml "$out/state.pt"
```

Each interpreter blocks SB3 and SB3-contrib imports. The first snapshots after
two Adam updates and writes that snapshot with the third step's batch, loss,
evaluation score and full resulting state. The second rebuilds from the TOML,
checks every restored field and compares that same third step exactly.
The suite runs both cells. To select GRU manually, append `gru` to both commands
and use a new output directory. The save command refuses to overwrite a file.

## Ownership and data flow

```text
collector → complete sequences → replay → sampler → batch
                                                    ├─ frozen target → injected targets
                                                    └─ online model + targets → injected loss
                                                                                ↓
                                                      counters and schedule ← Adam
independent evaluator ← online model in evaluation mode
```

[RecurrentLearner](../src/atari_rl/learners/recurrent_learner.py) receives its
components explicitly. The caller drives the loop. The optional SB3 adapters
sit outside this loop. No parent algorithm
chooses a target, loss, exploration rule or replay order.

| Method | Contract |
|---|---|
| `collect(n)` | Ask the collector for one sequence and decision count at a time. Count only successful insertions. Return total decisions. |
| `can_update()` | Require a full batch and an eligible sequence count. Readiness has no side effects. |
| `sample_batch()` | Validate the batch and disjoint boolean learning and burn-in masks. Count sampled transitions and masked positions independently. |
| `update(batch)` | Detach targets and minimize the injected scalar loss. Require finite gradients for every trainable parameter under the diagnostic's dense policy. The default active policy permits unused branches but requires at least one online gradient. Advance schedule and counters after a successful optimizer step. |
| `evaluate(n)` | Pass the inference model and budget to an independent evaluator. Restore prior model modes even on failure. |
| `state_dict()` | Copy owned state at a completed lifecycle boundary. |
| `RecurrentLearner.load_state_dict(state, build=build)` | Call a zero-argument factory that creates fresh components. Return a new learner only after validating and loading every required section. |

An optional metrics callback receives the event name and scalar loss or score.
Schedule units are complete sequences. An update is eligible after crossing
learning start and each configured interval thereafter. An update consumes
the latest crossed boundary. Skipping boundaries never banks extra updates.

## Native sequence replay

[The replay module](../src/atari_rl/replay.py) provides a fixed-size CPU FIFO
and an independent uniform sampler. A `SequenceSpec` declares capacity in
complete sequences, the number of action positions, observation shape and
dtype, and the discrete action count. The spec also declares whether rows
carry a successor observation and transition metadata.

| Batch field | Shape and meaning |
|---|---|
| Observations | `[B,O,...]` with `O=T` for the diagnostic or `O=T+1` with a successor. The observation dtype is preserved. |
| Actions | `[B,T]` int64 indices, where `T` is the number of action positions in each row. |
| Learning and burn-in masks | Separate bool tensors of shape `[B,T]`. Each row needs a learning position. Omit both masks to mark every position for learning. |
| Rewards, termination, and truncation | When declared, all three are `[B,T]` and require a successor. Reward is float32 and each end flag is bool. |

The FIFO copies inputs and returns owned tensors on reads, sampling, and
snapshots. The sampler draws distinct rows using a private CPU generator and
advances it only after validating the assembled batch.
The learner snapshot records replay schema version, spec and ordered rows
separately from generator state. Both components validate incoming state
before replacing live state. The diagnostics can also load their earlier
unversioned replay rows using the saved learner configuration.

The CPU FIFO accepts caller-assembled rows. R07 will define episode and
pre-state semantics. Frame-addressed sequences, generation-safe identifiers,
head membership, sampling probabilities, and importance weights retain their
later roadmap owners. The Assault runner keeps its existing SB3 replay and
checkpoint path.

## SB3 service adapters

[Issue #30](https://github.com/dhar174/atari_advanced_rl_experiment/issues/30)
defines the service boundary against SB3 and SB3-contrib 2.7.1.

| Service | Boundary |
|---|---|
| Collection | [`SB3VecEnvAdapter`](../src/atari_rl/adapters/sb3_env.py) borrows an existing synchronous VecEnv with a Box observation space and zero-based Discrete actions. Its spec supplies lane count, observation shape and dtype, and action count. |
| Run events | [`ObservedRun`](../src/atari_rl/learners/events.py) delegates to the native learner and gives each observer immutable counter and scalar snapshots. It leaves target, replay, schedule, and callback decisions with their current owners. |
| Logging | [`SB3LogSink`](../src/atari_rl/adapters/sb3_logging.py) borrows a dedicated `Logger`. It records each event and dumps at `real_agent_decisions`. A separate replay occupancy gauge reports complete sequences. The caller chooses the output formats and closes the logger. |
| Baselines | DQN and QR-DQN keep their own algorithms, models, and replay. The existing Assault runner and independent evaluator retain their own environment construction and policies. |

Call `reset(seed=42)` to seed before resetting and get the observation batch
and per-lane reset info. The adapter follows pinned SB3 stock wrappers that
delegate reset without populating their own lists. It treats other wrappers as
owners of their public reset metadata. When `VecNormalize` supplies the
observation output, the adapter reports its effective float32 dtype for
normalized fields. `step(actions)` takes a one-dimensional integer NumPy array with one
action per lane. It preserves the observation order, dtype, and layout in both
the step batch and the final observations. It copies the results so later
steps cannot rewrite them.

For finished lanes the main batch contains the autoreset observation. The
separate final observation comes from `terminal_observation`. Its value is
`None` when unavailable. `autoreset_infos` contains reset metadata for
finished lanes and `None` for active lanes. End flags are decoded from
`done` and `TimeLimit.truncated` under SB3's convention. A simultaneous
Gymnasium termination and truncation arrives as a termination. Invalid action
batches fail before stepping. Invalid returned data fails after the backend
step with no implicit retry. Floating-point observations must be finite.
R07 owns how the collector uses these fields for
recurrent reset and replay.

```python
from atari_rl.adapters.sb3_logging import SB3LogSink
from atari_rl.learners.events import ObservedRun

with ObservedRun(learner, observers=(SB3LogSink(logger),)) as run:
    run.collect(collection_budget)
    if run.can_update():
        run.update(run.sample_batch())
    run.evaluate(evaluation_budget)
    run.checkpoint(write_checkpoint)
```

Events are emitted after successful calls and at run start and end. The
checkpoint writer is caller-supplied. The wrapper also accepts measured profile
and gradient scalars through `report` after measurement. Counters absent from
the learner or caller evidence are omitted. A failed observer raises
`ObserverError` at the event boundary after any completed learner work. On
failure, the run attempts to notify every terminal observer and preserves the
original exception if end reporting also fails. Native callbacks receive only
the snapshot. SB3 `BaseCallback` stays with stock baselines because it requires
a live SB3 algorithm.

The adapter tests use actual SB3 VecEnv wrappers and a real logger, plus a
bounded native update with an independently stepped evaluation environment.
The stock baseline tests are short CPU comparisons. Reproduce these checks
with `uv run --frozen pytest -q -ra tests/test_sb3_vec_env_adapter.py tests/test_sb3_service_integration.py`.

## Actor-step ownership

The [native collector](../src/atari_rl/actors/collector.py) takes the current
observation batch, lane identities, and explicit recurrent state. It snapshots
the current observation and pre-state before running one batched forward. The
action selector consumes that forward's output. The collector steps the
environment once and hands all lane records to the supplied replay sink in
one call. A future sequence assembler can start each sequence from the first
record's pre-state.

The returned observations and post-state are for the live caller. Each stored
lane record owns detached copies. Its state retains a singleton batch axis
for both GRU tensors and LSTM pairs. The observation fields have the
per-lane shape, with the environment's returned observation and any final
observation in separate fields. Replay may need the final observation
on a finished lane, while the returned observation can belong to a new
episode.

The caller owns model mode, action policy, and reset timing. If a step or
publication fails after the environment may have advanced, the caller must
re-establish observation and state alignment before retrying. The sink
receives the complete batch and owns its publication semantics.

## Recurrent target chronology

The [alignment builder](../src/atari_rl/learners/targets.py) exposes the R08
chronology contract. It accepts a learner-side description
of one observation timeline, with separate masks for real observations,
reset, burn-in, and candidate bootstrap positions. Burn-in is a prefix of
each lane's real observations. Explicit learning indices
are relative to that timeline. Models supply their own initial state and
return all-head quantiles in `[batch,time,heads,actions,quantiles]` order.

Both model streams see the same valid observations in time order. Each
stream uses its own reset template. The learner's R08 path reconstructs each
sampled lane back to a replayed reset; saved actor pre-state is not used as
either learner stream's seed. Burn-in and the target stream run without
gradient tracking. The online learning stream retains gradients through its
valid history after burn-in.

For each learning position, the builder aligns the bootstrap outputs using
the requested horizon. A valid candidate has a real, eligible observation
and a continuous valid path from the learning position. A reset in that
path cuts the candidate. Invalid bootstrap slots have index `-1`, a false
validity bit, and zero-filled outputs. The output retains both model
timelines, online learning quantiles, and detached bootstrap quantiles.
Termination and truncation remain available for the R09 discount rules.

To opt in, construct `RecurrentLearner` with a native `RecurrentReplayStore`,
`RecurrentUniformSampler`, and a `chronology_objective(prepared, alignment)`
callback. Supply either this callback or the legacy `targets` and `loss` pair.
The callback returns a scalar diagnostic loss; the existing update lifecycle
validates it and applies the optimizer step. The learner sets online train and
target evaluation modes for the update and restores the previous modes.
Exploration and noise policy remain caller-owned. The callback is a runtime
dependency: a restore factory must supply the same opt-in and objective. Replay,
sampler, and checkpoint versions are unchanged; Python callbacks are not saved.
When autocast is active for the observation device, the paired alignment uses
the same dtype with the autocast weight cache disabled for that traversal.
This prevents a no-gradient burn-in cast from being reused for learning; the
caller's autocast and cache settings are restored before the objective runs.

`chronology_readiness()` reports the number of eligible rows, required batch
size, and exclusions such as `missing_reset_anchor` or `decision_gap`. A
scheduled `can_update()` is false when there are too few eligible rows, and a
direct `sample_batch()` reports that it is waiting. Conflicting overlapping
observations or boundary claims raise a validation error with their lane and
decision identity. Overlaps compare real observation values, reset claims,
transition boundary flags, and successor availability. Window-relative masks,
actor pre-state, and behavior provenance are not used to establish continuity.
Waiting and failed preparation leave the sampler generator, sample counters,
and schedule intact.
The sampler draws uniformly without replacement among eligible FIFO positions.
It commits the private generator only after the owned raw batch and chronology
have been validated. An already prepared draw stays usable if subsequent FIFO
eviction removes its anchor; live eligibility is checked at draw time.

The returned `PreparedRecurrentBatch` retains its `raw` replay batch and an
owned `chronology`. `extension` shifts raw time slots into the prepared
timeline, and `prefix_lengths` records the reconstructed observations per
lane. Original learning, burn-in, and sampled-transition counters continue to
describe the raw batch. For each active learning time `t`,
`bootstrap_candidates` records the arithmetic candidate `t + window.horizon`;
the alignment reports `bootstrap_indices == -1` and `bootstrap_valid == False`
when that candidate is unavailable or crosses a reset. Only valid indices are
gathered. Raw actions, rewards, termination, and truncation remain available
to the later target policy.

These reduced-model diagnostics exercise the R08 chronology contract for Gate 1.
R09 owns Bellman action selection, discounts, n-step returns, and quantile loss;
R10 owns target synchronization. Full P1 acceptance still needs those later
contracts and their integration evidence.

## Diagnostic choices and limitations

The [fixture](../src/atari_rl/learners/diagnostic.py) builds two independent
FP32 networks from the [smoke configuration](../configs/recurrent_smoke.toml).
Each processes sinusoidal observations shaped `[batch, time, features]` through a
projection, LSTM or GRU and action projection. Each sequence starts from zero
memory. The collector chooses greedy actions. The bounded store evicts whole
sequences and the seeded sampler draws without replacement. Every position
is valid in the default batch.

The frozen target's prediction plus one supplies a known regression target.
The diagnostic minimizes mean squared error on the selected actions, giving
an initial loss of one. There is no automatic target synchronization.

State version 1 follows R05's separation of identity, effective settings,
online and target weights, Adam moments, counters and optional sections.
It captures complete diagnostic replay, sampler generator and schedule
progress. The learner checks ordered Adam parameter names, restores the current
learning rate, and validates AMSGrad maxima when enabled. The dense policy
requires all slots at the completed step. The active policy permits partial
slots and individual step counts. The collector derives its next input from
the sequence counter. The FIFO checks occupancy and fixed-length decision counts.
Scaler and fixed prior are inapplicable. Environment state, global RNG,
external services and live computation graphs are excluded. This is an
in-memory reconstruction hook with a test serialization example. The
Assault checkpoint loader, manifest and recovery CLI use their existing format.

The [feature inventory](feature-inventory.md) retains ADV-01 through ADV-05.
Issue #31 covers the remaining vision and memory wrapper contracts.
R07–R11 cover actor chronology, recurrent targets,
n-step quantile learning, final optimizer and target policies, and exploration.
See [Gate 1](../reports/04_EXPERIMENTS_AND_ACCEPTANCE.md) for the remaining
integration evidence.


## Native replay collection and recovery

For segment-local collection, construct the learner with a
`RecurrentReplayStore` and `RecurrentUniformSampler` and attach a
`RecurrentActorSession` with `attach_actor_collection(actor, select_actions)`.
Give the session the online model's forward and initial-state functions.
`collect(n)` takes `n` vector ticks in this mode. A successful tick counts one
decision per lane, and the collected sequence counter advances by the number
of rows the FIFO accepted. Sampling counts real transition slots, including
reused context and lookahead where present. Learning and burn-in positions
have separate counters. Update readiness still uses published sequences.

Each row has `T = burn_in + learning + horizon - 1` transition slots and
`T + 1` observation slots. Boundary flushes preserve the final observation
when available, and resets start a new segment. Padding has its own validity
mask. The FIFO and sampler keep the row metadata and canonical pre-state.

Call `drain_collection()` before checkpointing to publish short tails. The
learner's existing checkpoint hook saves the versioned FIFO and private
sampler RNG. Restore into an unattached learner. For more collection, attach
a fresh environment and actor session with distinct actor IDs or a fresh
episode namespace. Live actor carry, simulator state, and behavior RNG are
outside this checkpoint. The earlier fixed-row collector and replay versions
retain their original interfaces.


## Masked recurrent readout

Use `readout_replay(model, batch, seed=...)` for a sampled native timeline.
The readout returns per-observation features or predictions, one final valid
output per row, and the final recurrent state. Reset applies before the marked
observation. Padded slots leave carry unchanged. Burn-in advances carry
without building a gradient path into learning positions. The caller selects
learning positions from the replay mask and can address lookahead observations
independently. Final readout uses the same forward pass as the sequence outputs.
`ChronologyBatch.from_replay(batch)` maps learning slots to timeline indices
and carries forward endpoint availability and boundary flags. Bellman
bootstrap decisions belong to the target policy.

A standalone mid-segment readout needs an explicit pre-state for its first
valid observation. The saved actor pre-state is suitable for the frozen-online
parity check; the paired learner uses reset-anchored replay instead. The CPU
parity tests freeze model behavior and compare per-observation state and output
through actor collection, window assembly, FIFO sampling, and replay readout.
