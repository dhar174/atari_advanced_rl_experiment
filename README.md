# atari_advanced_rl_experiment

This project develops the advanced Atari agent defined in [the notebook](AtariCNN_EX.ipynb). The saved run is an interrupted feedforward SB3 DQN run on Assault. It is the historical reference, not a run of the full recurrent design.

## Feature preservation

**Repair the existing design without removing features.** Preserve and make runnable the intended capabilities and configuration modes already present in the notebook, including dormant or broken ones. Refactoring, correcting faulty behavior, and replacing implementation machinery are allowed when the capability remains available and its intended behavior is tested. Do not drop, silently disable, or relabel an existing mode as unsupported to pass a test or fit a resource budget.

Before refactoring, inventory each existing capability and mode with its notebook location, intended behavior, and planned regression test. Cover each mode in a valid configuration. Mutually exclusive modes need separate tests, not simultaneous activation. Keep the active feedforward path as a reproducible reference and use reduced models only as explicitly labeled diagnostics or comparisons.

P1 is complete only when each inventoried mode has passing evidence and the full intended recurrent agent runs end to end with the visual stack, recurrence, distributional ensemble, bootstrapped exploration, NoisyNet, and prioritized sequence replay intact. Demonstrate feasibility at the declared target configuration without shortening its unroll or reducing its heads, quantiles, or model capacity to pass the gate. Later variants must leave the complete P1 configuration runnable.

Start with the [roadmap](reports/00_REVIEW_AND_PRIORITIES.md), [architecture specification](reports/03_ARCHITECTURE_SPEC_AND_ADRS.md), and [acceptance gates](reports/04_EXPERIMENTS_AND_ACCEPTANCE.md).

The [12-specialist repository review](reports/repository-review-02690c5/README.md) includes prioritized findings, a coverage ledger, and verified test and smoke-run evidence.

The [native recurrent learner diagnostic](docs/recurrent-learner.md) exercises
synthetic CPU collection, sampling, gradient updates and fresh-process state
reconstruction independently of the Assault runner.

## Native advanced model

[The construction fixture](configs/advanced_model.toml) builds the C7 model
directly in PyTorch. It uses the C10 visual defaults (256 attention channels,
four attention heads and 512 output features), a 512-wide LSTM and ten
dueling ensemble members. Four actions follow the notebook's Breakout
example. The 200 quantiles come from the pinned QR-DQN default. Set the
action count explicitly when using a different environment.

```python
import torch
from atari_rl.models import AdvancedModelConfig, build_model_pair

config = AdvancedModelConfig.read("configs/advanced_model.toml")
online, target = build_model_pair(config)
frames = torch.zeros(1, 2, *config.chw, dtype=torch.uint8)
with torch.no_grad():
    online.eval()
    quantiles, state = online(frames)
    last = quantiles[:, -1]  # [batch, ensemble, action, quantile]
    next_q, state = online(frames[:, 0], state=state, head_idx=0)
```

The model calls `prepare_atari_pixels` once for raw uint8 or explicitly
declared unit float32 pixels. Only the feedforward CNN and projection flatten
batch and time. The memory core returns every timestep. BCHW input keeps a
time axis of length one. All-head output is [B,T,K,A,N] and a selected head
returns [B,T,A,N]. The ensemble size is independent of visual attention heads.
Set `value.hidden_dims = []` to connect recurrent features directly to the
ensemble heads. Attention capture can select the original batch and timestep.

Omit state to expand fixed or learned templates, or pass `initial_state(B)`
or a previous return value. Each tensor is [layers,B,hidden] in the feature
dtype and device. Under autocast the recurrent backend also accepts caller
state in its supported floating-point types. LSTM uses (h,c) and GRU uses h. Callers own the state
and decide where to detach it. The model caches no actor history.

Training uses stored factorized noise. Call `reset_noise()` before the next
forward, once backward has finished for every forward using the old noise.
Evaluation uses mean weights. The per-call `noisy` override
controls just the noisy layers, so use `eval()` to disable visual dropout.
The model pair starts with equal tensors and independent storage. The native
learner controls target mode and gradients. Its state hooks accept
`config.model_spec` and `dataclasses.asdict(config)`. Use
`AdvancedModelConfig.from_dict` to rebuild settings before loading tensors.

Run `uv run --frozen pytest -q -ra tests/test_advanced_*.py` for construction
and reconstruction checks. [The CPU diagnostic](tests/advanced_smoke.py)
blocks SB3 imports, exercises the full configuration on one frame, then
uses smaller widths and synthetic image sequences for two Adam steps.
It disables dropout and retains sampled noise in the checkpoint so the
next update can be compared exactly without a global RNG snapshot.
The objective is synthetic regression. Actor chronology, replay design,
distributional targets, optimizer policy, bootstrap membership and exploration
remain separate roadmap work. These checks establish no Atari score or P1
resource claim.

## Run the Assault reference

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and use the checked-in Python version and dependency lock.

```sh
uv sync --locked
uv run --frozen pytest -m 'not atari'
uv run --frozen pytest -m atari
```

Run the three Gate 0 checks from the repository root. Each output directory must be new. Each command trains for 64 decisions, saves a checkpoint, and launches a fresh evaluator for one full episode at the declared ALE cap.

```sh
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-1
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --output runs/gate0-legacy-2
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol modern --budget smoke --seed 42 --output runs/gate0-modern-1
```

Both use the same pinned Assault ROM. The legacy registration uses no sticky actions, while modern ALE uses 0.25. Neither is a claim of exact historical reproduction. The original longer training budget is selectable as `--budget reference`. The short smoke budget does not measure learning quality. Custom decision horizons must be multiples of `train_freq`, and `noop_max = 0` disables random no-op starts in both phases.

Training keeps SB3's reward clipping and life-loss termination. Evaluation measures unclipped extrinsic return without ending episodes at life loss, and records whether the episode ended at game over or the protocol time limit. Both phases pool only frames from the current action repeat. This prevents DQN from bootstrapping on stale observations if ALE hits the time limit before a repeat finishes.

### Profile the pinned training run

Use a new output directory and opt in explicitly:

```sh
uv run --frozen python -m atari_rl run --config configs/assault.toml --protocol legacy --budget smoke --seed 42 --profile --output runs/stage-profile-legacy
```

`--profile-warmup-rollouts` defaults to two update-bearing rollout cycles.
`--profile-rollouts` defaults to six measured cycles. A cycle includes SB3
collection and its subsequent learner work. Short runs record actual coverage.
The profiler separates setup, pre-learning collection, profiling warm-up,
steady state, unmeasured training after the window, and finalization. Profiling
does not extend the budget. Independent evaluation is outside the profile.

`profile.json` is linked by digest from `training.profile` in the manifest.
Each phase has start/end counters and a wall interval. Steady-state decision,
vector step, optimizer update, and sampled transition rates use that same
interval. Stage call counts are counts of instrumented operations, not
necessarily decisions. Random actions can skip network inference, and a DQN
target sync calls Polyak update for both parameters and running statistics.
Target forward passes are counted separately. Replay-to-Torch conversion is
CPU work in the pinned runner, not host-to-device transport. Recurrent and
quantile stages are not applicable to the feedforward reference.

Latency percentiles are nearest-rank over observed calls. Inclusive time
includes nested stages like replay tensor conversion. Sum exclusive totals
to avoid double counting. Unattributed time includes work outside timed
calls, such as loop orchestration, target arithmetic, and timer overhead.
Installation and teardown of the timing wrappers are outside the measured
steady-state window. Environment steps include the wrapper stack and any
autoreset work. The report is a measured CPU diagnostic, not a throughput
comparison or an operator trace. Use longer, repeatable windows before
making optimization decisions. Profiling is off by default.

#### Read the resource summary

The same `--profile` run measures memory. The `resources` section of
`profile.json` reports online and target model storage, initialized optimizer
storage, replay backing arrays, and the largest materialized replay sample
observed in the profiled windows. Replay capacity is in **transitions**.
Physical slots count written transition metadata and are reported separately
from sampleable transitions for SB3's shared observation layout. Array and
tensor backing bytes describe storage, not resident RAM or hypothetical
attention allocations.

Process RSS samples come from Linux procfs. Each window reports its sampled
maximum, while the kernel high-water mark is labeled as process-lifetime.
Before/after readings for the first occurrence of each measured stage per
rollout are snapshots, not attribution of a transient peak to that operation.
Probe time is reported separately as `memory_probe`. Its aggregate has no
latency percentiles and the phase wall interval still includes it.

The pinned runner is CPU-only. For an actual CUDA model, the sampler reports
allocator and driver readings for that device and resets allocator peaks
once per profiling warm-up or steady-state window, not at nested stages.
A failed reset records the operation and error in `cuda_peak_reset_reason`
and omits that window's peak values.
The minimum observed steady-state headroom is reported separately for host
available RAM, each readable finite cgroup v2 budget, and CUDA driver memory
where applicable. Each budget reports its observed and expected sample counts.
A budget with some missing readings is labeled `insufficient_coverage` and
retains its minimum observed value. Host-wide free memory alone is not a
process guarantee.
A mount above the process cgroup namespace is labeled ancestor-only rather
than treated as evidence of the leaf's limit.
`--profile-min-headroom-percent` sets the reporting target and defaults to
20. It does not stop training or change the batch size. Unmeasured or
inapplicable storage is not counted as zero.

### Bounded operator and attention-dispatch profiling

Add `--profile-operators` to `run --profile` to trace the first complete
measured collection-plus-update cycle after warm-up. The trace accepts one
environment lane, at most four vector steps, one update, and a batch of at
most 32. The run still completes normally. The stage profile links
`operators.json` by checksum and marks the timings as operator-instrumented.
Use a separate stage-only run to measure clean wall-clock throughput.

The artifact records the runtime, device and backend settings, the actual
attention inputs and requested weight mode, and observed operator events.
It ranks self time and signed profiler allocation deltas, which are not
peak allocator or process-memory measurements. It preserves a bounded event
excerpt and dispatch evidence rather than exporting a full unbounded trace.
CUDA timing and kernel evidence are available only when observed on a
supported CUDA run. The pinned Assault runner is CPU-only.

Add `--attention-dispatch` to the attention evaluation command below with
one selected observation. Its attention index links a paired trace of the
same checkpoint input with ordinary no-weights attention and with the
requested capture. It records retained bytes and output agreement without
changing evaluation actions. The same operator in both modes is a valid
result. Backend flags and operator names alone do not establish a speedup
or that a GPU kernel actually ran.

### Training and evaluation counters

The training manifest, stage profile, and separate evaluation receipt use
counter schema version 1. Each reported window states its start and end
counters, actual deltas, monotonic wall interval in nanoseconds, and effective
environment and learner settings. Whole training is the `model.learn` call.
It includes collection warm-up and excludes model setup, checkpoint I/O,
and evaluation. Steady state is the existing post-warm-up profile window.
Evaluation counts only its own rollout and excludes loading and diagnostics.

- A **real agent decision** applies one action to one training environment.
  A **vector step** advances the batch of environments once. The pinned
  reference has one lane, but the counters are not interchangeable.
- **Emulator frames** come from ALE lifetime deltas, including actual reset
  and shortened-repeat work, and are never estimated from nominal repeat.
  Reset actions do not count as policy decisions.
- **Optimizer updates** count completed steps. Profiled replay samples count
  observed batch rows. Successful, unprofiled runs on pinned uniform
  fixed-size one-step or n-step replay derive samples from completed updates
  and realized batch size. Failed unprofiled sampling counts are unavailable.
- Dense DQN has one **valid learning position** per sampled transition and
  no burn-in. A sequence learner would count valid loss positions after
  masking, once per position, and count burn-in separately. Neither is new
  environment experience. Evaluation decisions are recorded separately.

Report named per-second rates and reuse ratios per real training decision.
For example, one update per four vector steps is 0.25 updates per real
decision with one lane and 0.015625 with 16 lanes. Metrics do not change
the update cadence. Null rates identify an unavailable or zero denominator
or a non-applicable counter. TensorBoard uses named metrics under
`counters/whole_training/` and `counters/steady_state/`, with no generic
`time/fps`. Historical notebook FPS remains historical, not a steady-state
or encoder measurement.

### Bounded attention visualization

Normal training and evaluation request no attention weights. To inspect a
saved checkpoint, install the diagnostics extra and run independently of the
original run. The artifact directory and new receipt must be outside it.

```sh
uv run --locked --extra diagnostics python -m atari_rl evaluate \
  --run-dir runs/assault-legacy-smoke --output runs/attention-eval.json \
  --attention-output runs/attention-maps --attention-at 0:0 \
  --attention-scale all --attention-heads 0,3
```

Episode, step, and head indices are zero-based. Defaults are episode 0,
step 0, all three scales, and averaged heads. Select at most eight samples
using repeated `--attention-at`. Unreached samples and over-budget captures
are reported in the index. The normal rollout selects all actions, and
only the requested observations are forwarded again for diagnostics.

PyTorch returns `[batch, query, key]` for averaged weights and
`[batch, head, query, key]` for per-head weights. Each figure plots a single
sample as query-by-key matrices. Its index records the checkpoint digest,
observation hash, episode and step, scale, requested heads, and the
branch's feature-map geometry. Token `row * width + column` describes both
axes for that branch. Weights are diagnostic views of this particular
forward pass and do not establish that a region caused an action.

The dense weight estimate per call and retained CPU maps have separate
64 MiB ceilings. These limits are not measurements of peak memory. The
Python `capture_attention` scope can select a batch/time row and lower
the budgets or capture frequency. `record_attention=True` on a standalone
block still supports `visualize_attention()` and `pop_attention_maps()`
and keeps only the latest in-budget per-head capture.

### Atari image normalization

Environment observations and replay images are CHW `uint8` pixels in `[0, 255]`. The visual encoder receives `float32` pixels in `[0, 1]`, with no change to channel, batch, or time layout.

- **SB3 DQN** uses a `uint8` observation space and `normalize_images=True` for both Q-networks. SB3 does the conversion, and the extractor validates the prepared floats without scaling them again. The independent evaluator checks that saved checkpoints use this contract. New run and evaluation records declare the owner and encodings. Prior v1 records with no declaration default to this same SB3 contract.
- **Native actor and replay learner** will both call `atari_rl.preprocessing.prepare_atari_pixels(..., encoding="raw_uint8")` once before the visual encoder. The helper also accepts explicitly prepared `unit_float32` tensors without scaling. It does not infer encodings or rearrange axes. The native learner is not wired up yet.

The standalone extractor can size from a `float32` observation space explicitly bounded by `[0, 1]` without rescaling its sample. The reference DQN runner still requires the raw `uint8` observation space.

When wiring the native learner, replace the two direct divisions in the historical notebook's cell 7 (lines 344 and 436 of its source) with this shared boundary. The notebook itself is unchanged.

### Coordinate encoding

The `[model]` settings `coord_mode`, `coord_num_freq`, and `coord_normalize` default to `"sinusoidal"`, `4`, and `true`. Use the same run command with a config that changes these settings to select another encoding.

| Mode | Positional channels |
| --- | --- |
| `sinusoidal` | Four per frequency band, ordered as sine of x, sine of y, cosine of x, cosine of y |
| `learnable` | 16 channels from the coordinate MLP and its learned residual |
| `radial` | Two channels, scaled radius and angle |
| `linear` | Two channels, x and y |

`coord_num_freq` must be a positive integer and only affects `sinusoidal`. Its fixed bands are `exp(linspace(0, 4, coord_num_freq))`. `coord_normalize` applies L2 normalization across the positional channels at each pixel. It does not scale the image channels. The visual stem still outputs 48 channels in every mode.

Manifests and evaluation receipts record the effective coordinate settings and channel count. Evaluation checks that both saved Q-networks match the manifest, including the restored band values for sinusoidal mode. Older v1 runs without these settings retain the original four-band normalized sinusoidal path.

### Squeeze-and-excitation capacity

The `[model]` settings choose the hidden width of each existing SE gate. They
do not change the visual feature shape or the gate operation.
To run a comparison, copy [the pinned Assault TOML](configs/assault.toml),
edit its existing `[model]` table, and pass the copy to `--config`.
Replace the existing `se_mode` line when selecting compact mode.

| Settings | Hidden widths for blocks 1–3 | SE parameters per extractor |
| --- | --- | ---: |
| `se_mode = "expanded"` (default) | 768, 1024, 1024 | 338,864 |
| `se_mode = "compact"` with ratio 16 (default for compact) | 3, 4, 4 | 1,499 |
| `se_hidden_channels = [7, 11, 19]` (example override) | 7, 11, 19 | 4,725 |

Expanded mode uses 16 times the input channels. Compact mode uses
`max(1, channels // se_reduction_ratio)`. The ratio is only accepted in
compact mode. An explicit list of three positive integer widths overrides
either mode's derived widths and is recorded as `explicit`. Any supplied
ratio must still be valid. Compact and explicit settings are labeled capacity
comparisons, not replacements for the historical reference.

`se_capacity` in the manifest config and evaluation receipt reports the
effective mode, ratio if used, and the per-block and total parameter counts.
The evaluator checks the saved settings and realized capacity in both Q-networks.
Older v1 runs without SE settings still load as expanded. Use the matching
configuration for a saved checkpoint. Weights are not resized across capacities.

For direct Python callers of `SEBlock` or `ResidualGatedBlock`, rename the old
multiplicative keyword `reduction_factor` to `channel_multiplier`. Positional
multiplier calls retain their old meaning.

### Model widths and normalization groups

`d_model` controls the visual and attention width, `ff_dim` the attention
MLP width, and `features_dim` the output feature width. The native encoder's
`rnn_hidden_size` is independent when recurrence is enabled. These widths
and `num_heads` must be positive integers and belong in `[model]` in TOML.
Only `d_model` has to be divisible by `num_heads`. The native final projection
and the SB3 output projection remain in place. SB3 no longer increases
`d_model` when `features_dim` is larger.

Each scale projection's GroupNorm uses the largest divisor of `d_model` up
to four. For example, widths 3, 10, and 13 use 3, 2, and 1 groups. Stem and
residual normalization are unchanged. The encoder exposes
`width_diagnostics()`. New manifests record these values under
`training.model_widths`, and the evaluator checks both Q-networks and
reports restored dimensions under `model_widths`.

Use the repository evaluator for older run archives whose SB3 wrapper
silently expanded `d_model`. It restores the expanded graph only when both
saved Q-networks prove that layout, reports the original
`requested_d_model` separately even if new builds would reject that value,
and does not change the archive. Use `DQN.load` normally for new checkpoints
and for older checkpoints where the wrapper did not expand the width.

### Dropout roles

Configure these probabilities in `[model]` or pass the same keyword
arguments to the Python encoder or SB3 extractor. Values range from 0
(no effect) to 1 (drop everything at that site during training).

| Setting | Training path | Default |
| --- | --- | --- |
| `spatial_dropout` | Channel dropout after stem normalization and activation, before the first residual block | `0.0` to retain historical training behavior |
| `residual_dropout` | Channel dropout inside all three residual branches, excluding shortcuts | `0.1` |
| `attention_dropout` | Attention weights at all three scales | `p_dropout` |
| `attention_mlp_dropout` | Feed-forward activations at all three attention scales | `p_dropout` |
| `coord_mlp_dropout` | Three dropout layers in the learnable coordinate MLP, in order | `[0.1, 0.2, 0.1]` only in learnable mode |

`p_dropout` remains the positional shorthand for both attention roles and
defaults to `0.1`. Either role can override it independently. It does not
set the stem, residual, or coordinate probabilities. The shorthand also
retains the historical boolean endpoints. Set `spatial_dropout` explicitly
to enable the previously unused stem path. To disable every ordinary dropout
site, set all four scalar roles to zero, plus `coord_mlp_dropout = [0, 0, 0]`
if using learnable coordinates.

Ordinary dropout is inactive in eval mode. The native LSTM and GRU are
single-layer cells without a separate recurrent dropout setting. Their
visual encoder processes folded batch and time axes, so dropout samples
across frames rather than sharing one mask for a sequence. This does not
change NoisyNet.

`dropout_diagnostics()` shows realized values. New manifests record resolved
settings in `config.dropout` and actual settings in `training.dropout`.
The evaluator checks both Q-networks and reports `dropout` in its receipt.
Older run archives infer these values from their saved model settings,
including the inactive stem path.

### Initialization profiles

`[model].init_profile = "role_aware"` is the default for new models. Each
parameter has one owning policy. Ordinary convolutions and linear layers
retain Kaiming-normal weights. Sigmoid gates, FiLM gamma and beta, SE output
gates, and packed attention projections retain Xavier-normal weights and zero
biases. Norm affine parameters start at one and zero. LSTM and GRU input and
recurrent weights use Xavier-uniform and orthogonal initialization, respectively,
with zero biases. Constructor-owned coordinate parameters, recurrent initial
state, the wrapper projection, and SB3 Q-head are left alone.

The same vision initializer also supports optional Embedding and Transformer
encoder modules. A trainable embedding uses Xavier-normal weights and keeps
its normalized padding row at zero. Frozen embeddings are left unchanged.
Packed and split attention projections and optional learned key/value biases
use Xavier-normal weights. Projection offsets start at zero when present.
The Transformer attention child owns its attention parameters, and the
existing Linear and LayerNorm rules cover its other parameters. These paths
do not add modules to the pinned Assault model.

For a labeled initialization comparison, copy the pinned Assault TOML and
set `init_profile = "near_identity_gates"` in its existing `[model]` table.
Only the modulation paths change. Sigmoid gate weights use Xavier gain 0.1
and bias `log(9)` so their initial output is near 0.9. FiLM beta also uses
gain 0.1 but keeps a zero bias. The gate formulas and residual shortcut are
unchanged. This is an experiment, not a claim of better Atari learning.

Before rollout, `training.initialization` in the manifest records the profile,
representative weights, and observed gates on three fixed inputs. It reports
the fraction at or below 0.01 or at or above 0.99 as saturation. New evaluation
receipts record the restored profile. Older v1 checkpoints without it are
reported as `legacy_overwrite` and their saved weights are loaded unchanged.
That provenance label is not selectable for new training. Fresh seeded
weights are not expected to match the old overwrite behavior.

### Native LSTM and GRU state

`atari_rl.vision.AtariVisualEncoder` accepts prepared unit-range Atari pixels
with shape `[B,C,H,W]` or `[B,T,C,H,W]` and returns `[B,D]` or `[B,T,D]`.
`C` contains the stacked frames for one observation. `T` counts observations
at successive decision steps. SB3 uses this visual encoder and its own final
projection and returns a single `[B,D]` tensor from `forward`.

`atari_rl.models.memory.MemoryCore` accepts visual feature sequences `[B,T,F]`
and explicit optional state. It returns `[B,T,H]` and the final state.
`atari_rl.models.StatefulAtariExtractor` combines the fused visual features,
memory, and the notebook's post-memory projections. Configure `raw_uint8`
(the default) or `unit_float32` to declare the input encoding. A BCHW input
produces a sequence of length one. Use `extractor(pixels, state)` for all
`[B,T,D]` features and `extractor.final_features(pixels, state)` for the
`[B,D]` final-step readout. Both calls return the new state after one pass.
Use `extractor.initial_state(batch_size)` to obtain an explicit initial state,
or omit state to use the configured fixed buffers or learned parameters.
The caller decides when state is detached or reset.

Existing direct Python callers can construct `AtariCNN_Final(use_rnn=True,
rnn_type="LSTM")` or select `"GRU"`. Pass prepared frame stacks as
`[batch, time, channels, height, width]` or omit the time axis for a single
step. The result is `(final_features, final_state)`. Features come from the
last step and have shape `[batch, features_dim]`. State is an `(h, c)` tuple
for LSTM or one `h` tensor for GRU, with each tensor shaped
`[layers, batch, hidden_size]`.

Omit `hidden` or pass `hidden=None` to start each batch item from the same
seed. The default seeds are fixed zero buffers. With `learnable_init=True`
they are zero-initialized parameters that receive gradients when used. To
continue a sequence, pass its returned state as `hidden` on the next call.
Supplied state must match the current batch, device, and normally the
recurrent input dtype. When autocast lowers the recurrent input precision,
the encoder passes float16, bfloat16, or float32 state through to PyTorch
without coercing it. Supplied state is detached before recurrence, so
gradients do not cross calls. The compatibility entry point returns only the
final-step features and does not store state between calls.

For stateful extraction, use `StatefulAtariExtractor`. Actor and replay
chronology, episode boundaries, and burn-in are R07 work.

### Evaluate a saved checkpoint

The evaluator reads the SB3 `checkpoint.zip` through `training.checkpoint` in `manifest.json`. A failed or interrupted evaluation can be rerun from the saved checkpoint with a fresh output filename.

```sh
uv run --frozen python -m atari_rl evaluate --run-dir runs/gate0-legacy-1 --episodes 1 --action-mode deterministic --output runs/gate0-legacy-1/reevaluation.json
```

Use `--action-mode stochastic` for a separately labeled seeded epsilon-greedy evaluation. For TensorBoard, install with `uv sync --locked --extra diagnostics` and add `--tensorboard` to the run command.

### Reconstruct learner state

Add `--save-learner-state` to the `run` command to also write `learner-state.pt`.
The default run saves `checkpoint.zip` for evaluation. If the requested
learner-state write fails, `run` exits with an error and records it in
`training.learner_checkpoint_error`. The standalone `evaluate` command can still
load `checkpoint.zip` from the completed training phase.

On success, the manifest's `training.learner_checkpoint` entry records the
relative path, SHA-256, checkpoint version, checkpoint ID, and originating run
ID. Version 1 records
the model specification, effective configuration, separate online and target
network states, Adam state, and the learner's decision, vector step, update,
and episode counters.

```python
from atari_rl.learner_checkpoint import load_learner_checkpoint

restored = load_learner_checkpoint("runs/gate0-legacy-1")
try:
    print(restored.sections)
finally:
    restored.model.get_env().close()
```

The loader verifies the checkpoint and constructs a fresh CPU DQN and environment
before restoring the recorded state. The FP32 Assault adapter reports AMP scaler
and fixed priors as `not_applicable`. Supplied optional state dictionaries are
reported as `available` and returned separately as `scaler_state` and
`fixed_prior_state`. Replay, sampler, RNG, and schedule state report
`not_captured`. This API reconstructs the recorded learner state for inspection
and comparison. Continuation semantics are tracked separately.

### Save and restore replay

Pass `--save-replay-state` together with `--save-learner-state` to save a version
2 learner artifact and its digest-linked `replay-state.npz` companion. This
supports the pinned CPU DQN's single-environment, one-step uniform replay.
The companion records occupied slots, the ring cursor, and separate done and
timeout flags. Replay sampling uses the process-global NumPy RNG. Version 2
declares that RNG state is `not_captured`.

`load_learner_checkpoint` restores advertised replay by default. A version 1
checkpoint still loads for learner-state inspection. Pass
`replay_mode="preserve"` to require saved replay, or `replay_mode="empty"` to
deliberately recover with an empty buffer without reading the companion. The
returned `sections` reports `restored` or `empty_recovery` for replay and the
sampler. Missing or corrupt companions raise an error when restoring replay.

### Save CPU RNG and schedule state

Pass `--save-continuation-state` with `--save-learner-state` to write a version 3
learner checkpoint. Add `--save-replay-state` to preserve the replay buffer as
well. Version 3 records Python, NumPy, Torch CPU, and action-space RNG state,
SB3's training horizon and schedule position, and checkpoint-boundary counters.

Loading version 3 restores the new learner's schedule and action-space state.
Use `load_learner_checkpoint(run_dir, restore_rng=True)` to install the recorded
process-global streams after reconstruction. Use this option in a dedicated
process when comparing subsequent draws. Inspection leaves the caller's
streams at their original positions. Version 1 and 2 support inspection and
report an error if process-global RNG restoration is requested. The pinned
adapter runs on CPU, and emulator RNG and trajectory continuity remain separate
from learner-state restoration.

### Periodic recovery checkpoints

Use `--checkpoint-every-decisions N` or `--checkpoint-every-updates N` to save
version 3 learner state with replay during training. Each trigger is evaluated
after a complete stock SB3 rollout and its associated optimizer updates.
Intervals count real agent decisions or completed optimizer steps, respectively.
If one rollout crosses several thresholds, it produces one checkpoint at its
actual boundary. The final SB3 ZIP remains the input to independent evaluation.

```sh
uv run --frozen python -m atari_rl run \
  --config configs/assault.toml --protocol legacy --budget smoke --seed 42 \
  --checkpoint-every-decisions 16 --checkpoint-keep 3 --checkpoint-on-interrupt \
  --output "$RUN_DIR"
```

Each recovery directory has a manifest, a learner file and a replay file. The
writer flushes and verifies those components before publishing the directory and
replacing `checkpoints/latest.json`. The durability contract assumes a local
Linux filesystem (including the WSL Linux filesystem) with functioning
same-filesystem rename and directory `fsync`. Use the Linux filesystem for
recovery output on WSL. Cloud sync, network mounts and Windows-mounted paths
have no tested durability guarantee.

Each save attempt is recorded in `checkpoint-events.jsonl`. The run manifest
summarizes the publication results and any errors. Training continues by default.
Use `--checkpoint-failure-policy abort` to stop on a persistence failure. With
`--checkpoint-on-interrupt`, the first Ctrl-C requests a save at the next safe
boundary and exits with code 130. A second Ctrl-C may interrupt immediately.
An interruption inside a partial cycle preserves the previous checkpoint.
Interrupted runs record their status and leave evaluation pending. The run and
profile receipts include checkpoint I/O time.

Retention defaults to three validated points, plus temporary space for the next
bundle. Corrupt candidates encountered during retention are kept for diagnosis.
With 100,000 occupied rows, the reference replay's two observation arrays
alone use about 5.65 GB per recovery point. Choose the cadence, retention and
disk budget together.

### Restart or resume a run

```sh
uv run --frozen python -m atari_rl resume \
  --from "$RUN_DIR/checkpoints/latest.json" --mode learner_resume \
  --output "$NEW_RUN_DIR"
```

| Mode | Behavior |
| --- | --- |
| `learner_resume` | Requires a version 3 checkpoint and intact replay. Restores both networks, Adam, learner RNG, replay, schedules and counters. Resets the environment and trains the remaining decisions of the saved horizon. A completed horizon requires an explicit weight restart for further training. |
| `weights_restart` | Loads online weights from a compatible version 1–3 learner artifact and initializes the target from them. Starts a new budget with fresh Adam, replay, RNG and counters. |
| `exact_simulator_resume` | Rejected for both Assault protocols. |

`--from` accepts the latest pointer, an explicit published checkpoint directory,
or a run directory with a final learner artifact. If the pointer or its replay
is corrupt, select a specific older checkpoint directory. The new manifest records
the parent identity, requested and achieved mode, replay policy and environment
reset. Cumulative learner totals support checkpoint and evaluator validation,
and R04 throughput measures work performed by the new process.

Exact simulator continuation would require a verified roundtrip of ALE and its
RNG, the environment RNG, action-repeat and no-op behavior, time limits,
life-loss and autoreset bookkeeping, the last observation and the complete
frame stack. A recurrent or vectorized implementation also needs each actor's
hidden state, lane state, and applicable bootstrap head or exploration-noise
state. The CPU Gate 1 roundtrip compares the next fixed-batch and replay-sampled
updates in a fresh process. Its control uses the same learner inputs across
the boundary.

See the [historical run receipt](docs/historical-assault.json) and [feature inventory](docs/feature-inventory.md). This runner and the synthetic contracts do not certify the full recurrent agent.
