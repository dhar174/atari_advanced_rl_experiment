# Notebook implementation and correctness audit

## Scope and evidence conventions

This review covers every cell of `AtariCNN_EX.ipynb` at Git commit `d016fd93451cb2d089ff82f43c2f9d799c89294e`. Its SHA-256 is `b675160ef42cbc38bb6bf77fc7b899eb21a8fc27f293d2d3720a40cd08688a31`. The notebook contains 13 cells and 1,556 source lines, including comments and its single markdown cell. The repository initially contained the notebook and a one-line README, with no dependency lock, experiment configuration, checkpoint, or separate test suite.

References such as **C7:L435–509** mean one-based notebook cell number and one-based line numbers in that cell's joined source, not execution count or physical JSON line. Saved outputs are historical evidence. They are not a fresh execution of the notebook. Small CPU probes evaluated selected existing class definitions in memory; no environment, training loop, install cell, or save cell was executed. See [verification and sources](05_EVIDENCE_AND_SOURCES.md) for exact scope and limitations.

Evidence labels:

- **Observed:** present in saved output or reproduced by a bounded local probe.
- **Static:** follows directly from the current source and tensor/dataflow contracts.
- **API:** checked against official library contracts; the historical runtime remains incompletely specified.
- **Hypothesis:** plausible learning or performance consequence requiring a controlled experiment.

## What actually runs

```mermaid
flowchart LR
  E[AssaultNoFrameskip-v4] --> W[Atari wrappers and four-frame stack]
  W --> X[SB3 image transpose and preprocessing]
  X --> C[Coordinate convolution]
  C --> R[Three residual FiLM and SE blocks]
  R --> S[Three spatial attention branches]
  S --> P[Mean pooling and concatenation]
  P --> F[512-dimensional feature projection]
  F --> D[Standard SB3 DQN]
  D --> E
  Z[Cell 7 recurrent Rainbow QR-DQN definitions] -. not instantiated .-> D
```

Cell 11 instantiates `stable_baselines3.DQN`, with `use_rnn=False`, on **Assault**, not the custom `R2D2RainbowQRDQN` and not Breakout. Its replay capacity is 100,000 transitions, batch size 32, train frequency four, learning rate 0.0001, and requested horizon 1,000,000 SB3 timesteps. Environment seed 42 is supplied, but the model constructor has no seed. SB3 describes this DQN as vanilla DQN, without Double DQN, dueling, or PER extensions. Defining advanced classes earlier does not activate them. [Official DQN documentation](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html)

The last saved log reports 132,402 timesteps, 4,955 elapsed seconds, 26 reported FPS, 30,600 updates, and rolling episode reward 331, followed by `KeyboardInterrupt`. These are training statistics for one incomplete historical run. They do not establish held-out evaluation quality, recurrent learning, or a completed checkpoint. The subsequent `model.save` line is after the interrupted `learn` call; this saved execution does not demonstrate that it ran.

The claim in C7:L1–18 of a functioning combination and a score above 800K on Breakout at 20M frames has no supporting run artifact in this repository. Treat it as an unsupported claim requiring provenance, not as an optimization baseline. The cited earlier “Analysis-1” and “Analysis-2” documents are also absent.

## Cell coverage

| Cell | Contents | Review conclusion |
|---|---|---|
| 1 | apt and pip setup | Colab/Linux assumptions; broad and partly unbounded dependency constraints |
| 2 | legacy `atari-py` installation | Separate legacy dependency from the `ale_py` environment path; its necessity is not demonstrated |
| 3–4 | headless display | Legitimate rendering support, but environment-specific lifecycle and cleanup need explicit ownership |
| 5 | imports and deprecated xFormers component | Saved warning; active attention uses PyTorch, so this import creates an unrelated failure dependency |
| 6 | standalone beta schedule | References undefined global `BETA_START` and `BETA_FRAMES`; inactive duplicate of the buffer method |
| 7 | custom recurrent distributional agent | Substantial integration, replay, recurrence, target, and loss defects; inactive in the saved experiment |
| 8 | coordinate, modulation, SE, residual, attention components | Active sinusoidal/CNN route works in a small probe; several alternative modes and diagnostics are broken |
| 9 | combined CNN and optional recurrence | Active feedforward model is viable; initialization/configuration and optional recurrent contract need repair |
| 10 | SB3 feature wrapper | Feedforward wrapper used; recurrent construction is incompatible with its shape probe |
| 11 | environment, DQN training, save, play | Incomplete historical training; play loop uses the wrong vector-environment return convention |
| 12 | feature extractor test definition | Nonrepresentative five-dimensional observation space; function definition alone is not a passed test |
| 13 | test calls | Saved simple forward succeeds; feature test raises `ValueError`; raw source also has leading indentation |

## Findings affecting the active experiment

### A01 — The experiment identity and performance claims disagree

**Evidence:** C7:L1–18, L524–566; C11:L13–48 and saved output. **Observed/static.**

Name each experiment from its instantiated algorithm, environment protocol, feature stack, and seed. Maintain distinct baseline and advanced configurations. Preserve the advanced definitions as research assets, but qualify their readiness accurately. Add a run manifest recording source hash, package versions, wrapper configuration, counters, completed horizon, and evaluation results. Recommendation **R01**.

### A02 — Squeeze-and-excitation expands where the interface suggests reduction

**Evidence:** C8:L222–226 and L243–275. `ResidualGatedBlock` passes `reduction_factor=16`; `SEBlock` computes `int(channels * reduction_factor)`. Thus its three bottlenecks have 768, 1,024, and 1,024 channels for 48, 64, and 64 input channels. **Static and observed parameter count.**

The SE modules contain **338,864 parameters**. A conventional divisor of 16 would yield 3, 4, and 4 channels and **1,499 parameters**, a difference of 337,365. The active inner CNN has **6,516,788 parameters**, so this change alone would save approximately **5.18%** of its parameters, not 99% of the entire model or a comparable runtime factor. SE operates after spatial pooling, so its parameter excess is not necessarily the dominant FLOP cost.

Make `se_reduction_ratio` and `se_hidden_channels` unambiguous. Compare a corrected compact SE, an intentionally expanded SE, and a conditional low-rank SE at matched total compute. Expanded gating could have merit; the problem is its accidental specification. Keep channel conditioning in every principal candidate. Recommendations **R03**, **R22**. [SE paper](https://arxiv.org/abs/1709.01507)

### A03 — “Depthwise” is a name, not the active computation

**Evidence:** C8:L187–205, L264–272; C9:L36–42. All three residual blocks use `groups=1`. Their spatial convolutions are ordinary dense channel-mixing convolutions followed by pointwise convolutions. **Static; local object inspection confirms groups=1.**

This is computationally heavier than genuine depthwise separable convolution, but it is not inherently an algorithmic error. A 3×3 64-to-64 spatial convolution uses 36,864 weights versus 576 for a depthwise spatial convolution; the following pointwise and modulation paths still cost compute. Compare dense, grouped, and depthwise paths with a learned residual mixture. Retain a dense route for cross-channel interactions and high-value states. Recommendation **R22**.

### A04 — Initialization overwrites its own specialized choices

**Evidence:** C9:L103–196 and L215–223. The traversal initializes custom parent modules, then visits their child convolutions or linear layers and initializes them again. A `pass` at L170 does not skip the remaining statements. Gate Xavier initialization is overwritten by the generic convolution initialization; attention output projection can likewise be revisited. **Static.**

Assign initialization to each owning module exactly once. Use identity-biased modulation and residual gates as explicit experiments, not assumptions that ReLU initialization is optimal for SiLU and sigmoid paths. Verify initialized statistics and gate saturation. Recommendation **R03**.

### A05 — Attention is within scales, followed by late fusion

**Evidence:** C8:L395–432; C9:L297–320. The three branches attend independently and mean-pool before concatenation. For 84×84 input, feature maps have spatial sizes 20×20, 10×10, and 10×10: 400, 100, and 100 tokens. The last two are different representation depths/receptive fields, not different spatial resolutions. **Static.**

Mean pooling can dilute small objects and cannot perform query-specific cross-scale matching after spatial identity is pooled away. That is a hypothesis about learning quality, not proof that the current pooling is ineffective. Add object/latent queries with scale-aware cross-attention and preserve local attention branches. Coordinate features already supply position information; do not describe this architecture as having no positional signal. Recommendations **R16**, **R23**.

### A06 — Cost is concentrated in wide token processing, not just attention scores

**Evidence:** C9:L46–61; C11:L21–24. At width 512 and feedforward width 512, the three attention branches process 600 tokens per image. Counting matrix multiplications only, `4*N*d² + 2*N*d*ff + 2*sum(N_s²)*d` is about **1.128 billion multiply-accumulates per image**. This excludes convolution, normalization, nonlinearities, pooling, backward passes, and target evaluation. **Analytical estimate, not a measured profiler trace.**

The hypothetical dense FP32 attention score matrices for batch 32 and eight heads occupy 184,320,000 bytes, about **175.8 MiB**. The code already passes `need_weights=False` by default, which allows PyTorch's optimized attention path. Therefore this dense score estimate is not evidence that those matrices are materialized at runtime. Profile actual backend dispatch and device memory before recommending a kernel replacement. Recommendations **R04**, **R15**, **R16**. [PyTorch MHA contract](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MultiheadAttention.html)

### A07 — Evaluation uses Gymnasium's convention on an SB3 VecEnv

**Evidence:** C11:L53–60. `env` is a `VecFrameStack`, whose `step` returns `(obs, rewards, dones, infos)`, not five Gymnasium values. **API/static.**

Use a separate evaluation environment, its actual vector interface, terminal observations, full-episode score accounting, and an explicit recurrent state if applicable. Do not reuse or advance training actor state during evaluation. This play loop is after the interruption and has not been shown to run. Recommendation **R02**. [SB3 vector environment contract](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html)

### A08 — Reproducibility and failure recovery are incomplete

**Evidence:** C1:L1–2; C2:L1; C5:L12; C11:L2, L14, L29–51. The installation ranges do not reconstruct the historical environment; model randomness is not explicitly seeded; no periodic checkpoint or independent evaluation callback is present. **Static.**

Pin a tested dependency set, record GPU/backend details, and keep rendering dependencies optional to the training path. Persist optimizer, target, replay position/content or an explicit replay-recovery policy, exploration schedules, and RNG states. Full simulator-state resume requires additional support; loading weights alone is a warm restart. Recommendations **R01**, **R05**.

## Findings blocking the dormant recurrent combination

These findings are not explanations of the saved standard-DQN learning curve. They apply to the custom agent if activated.

### B01 — Replay does not satisfy the SB3 buffer interface

**Evidence:** C7:L164–179, L233; official/local `BaseBuffer` contract. **API.**

`RecurrentPER` leaves abstract `_get_samples` unimplemented; its constructor uses `action_dim` instead of the expected action-space contract and does not accept collector-supplied options such as `n_envs`. Its superclass call places `device` where `action_space` belongs and passes `handle_timeout_termination` to `BaseBuffer`, which does not accept that argument. `_advance()` is not a `BaseBuffer` method. Local SB3 2.8.0 introspection verifies the abstract method, constructor signature, and absent method. A sample override does not by itself implement the abstract method.

Implement one documented adapter contract with explicit capacity units and pointer management. Validate construction before allocating a large array. Standard SB3 replay loading also expects a `ReplayBuffer`, so a direct `BaseBuffer` subclass needs deliberate persistence support. Recommendations **R05**, **R06**.

### B02 — The policy overrides the wrong construction boundary

**Evidence:** C7:L264–279; the QR-DQN policy's `_build`/`make_quantile_net` contract. **API.**

The custom `_build_q_net` is not the QR-DQN policy factory. Consequently the base build does not establish the proposed `lstm` and `heads`. The code also assumes a policy-level feature extractor and `dueling` attribute, neither supplied by the displayed custom constructor. The commented example's `dueling=True` reaches a base constructor that does not define this option. Construction/optimizer ownership must cover the custom online encoder, recurrent core, and heads; target parameters must not receive optimizer updates. Recommendation **R06**. [QR-DQN policy source](https://sb3-contrib.readthedocs.io/en/master/_modules/sb3_contrib/qrdqn/policies.html)

The versioned v2.7.0 policy creates its optimizer from `quantile_net.parameters()`. Merely creating extra LSTM/head attributes will not place them in that optimizer. Calls at C7:L358, L453, L464, and L479 also omit the extractor argument required by `BaseModel.extract_features`. After fixing that API mismatch, the explicit division by 255 in C7:L344/L436 would duplicate SB3 image normalization if its default preprocessing is retained. Select exactly one normalization boundary. [Versioned policy source](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/v2.7.0/sb3_contrib/qrdqn/policies.py), [SB3 BaseModel source](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/v2.7.0/stable_baselines3/common/policies.py)

### B03 — Transition collection violates temporal ownership

**Evidence:** C7:L332–405. **Static/API.**

`predict` overwrites `_hidden_states` with the state after processing the observation; `_store_transition` then stores that state as the sequence's initial state. Replay needs the state immediately before the first stored observation. The override also never advances `_last_obs`, so the parent collector's expected transition state is not maintained. Its `_store_transition` signature omits the replay-buffer argument passed by the SB3 collector. `self.np_random` is referenced without being established as this algorithm's RNG.

Define an actor-step record containing pre-observation state, chosen head, action, observation, and post-observation state, then commit the transition after stepping the environment. Explicitly handle the random-action warm-up period: recurrent state still needs to process observations even when actions are random. Recommendation **R07**.

### B04 — Episode and autoreset boundaries are not preserved

**Evidence:** C7:L204–229, L347–352, L390–404. **Static/API.**

The sequence assembler clears on `done` only when the sequence is exactly full. A terminal event earlier in a sequence permits later observations from a new episode to enter the same sequence. No validity, recurrent-reset, or truncation-bootstrap masks accompany the sample. The standard off-policy collector does not provide the recurrent episode-start handling assumed here. The override ignores `infos` and the final observation supplied by VecEnv at autoreset. Only the first head identity is stored, even if a correctly reset actor later changes head within that window.

Either flush/pad at reset or retain reset masks at every step; both are valid designs. Distinguish true termination, time-limit truncation, life-loss pseudo-terminals, and segment end. Each has a different role in recurrent reset, score accounting, and bootstrapping. Preserve the actual terminal observation. Recommendation **R07**.

### B05 — Hidden-state batch axes are reversed

**Evidence:** C7:L189–190, L250–255, L441–442. **Static and observed shape probe.**

Sampling returns `[B,1,H]`; PyTorch LSTM expects `[layers,B,H]`, here `[1,B,H]`. A batch-one probe can miss this error. Store a clear canonical layout and convert explicitly at the boundary; test with unequal batch, time, and hidden dimensions. Recommendation **R07**.

### B06 — Next-state unrolling uses future context for earlier targets

**Evidence:** C7:L445–490. **Static.**

After processing the whole learning window, the code initializes a second, shifted window with the final hidden state of that first window. Therefore the target for its earliest transition is conditioned on observations later in the sampled sequence. This is not the appropriate recurrent history for that next state. Online and target streams are both affected.

Burn in each stream from its own history, then unroll the chronological observation sequence once per stream, keeping per-timestep outputs. Pair `Z_t` and `Z_(t+n)` by indexing aligned histories. Never seed the first next-state prediction with the final state of the complete learning window. Recommendation **R08**.

### B07 — The return is not an n-step return

**Evidence:** C7:L448–450 and L499. **Static and observed broadcast probe.**

The code takes one immediate reward and multiplies the bootstrap by `gamma**n_steps`; it neither sums n rewards nor looks ahead n transitions. Additionally `[B,T]` rewards/dones do not broadcast correctly with `[B,T,N]` quantiles for ordinary unequal dimensions. Retain lookahead observations and rewards beyond the learning window, accumulate discounted rewards until the correct boundary, and expand scalar dimensions explicitly. Recommendation **R09**.

### B08 — The loss is not pairwise quantile regression

**Evidence:** C7:L501–508. **Static.**

Elementwise Huber loss pairs quantile i only with target quantile i. QR-DQN instead compares each predicted quantile with every target quantile. The four-dimensional `taus` tensor also introduces unintended broadcasting against the three-dimensional residual rather than constructing the required pairwise difference. Under some coincidences of dimensions, an invalid reduction can silently run; under others importance-weight multiplication fails.

Use a documented `[B,U,K,N_pred,N_target]` pairwise contract, valid-time masks, bootstrap-head masks, and one correctly broadcast sequence importance weight. Chunk exact pairwise computation if memory requires it; do not substitute an elementwise objective for computational convenience. Recommendation **R09**. [Quantile regression paper](https://arxiv.org/abs/1710.10044)

### B09 — Target update coverage and scheduling are incomplete

**Evidence:** C7:L274–279, L453–490, L515–518. **Static/API.**

There is no separate target encoder in the displayed custom path. The feature extraction for online and target streams uses the same extractor. The custom update function covers only recurrent layers and heads, and it is not the target-update hook invoked by the base QR-DQN `_on_step`. An identically named helper is not sufficient integration. Target inference can therefore be incoherent even after shape bugs are fixed.

Own two complete networks, including encoder and any persistent buffers, and invoke updates on an explicit counter. Assert no target gradients. Do not accidentally smooth NoisyNet noise samples with learned parameters: target parameter updates and noise-state refresh are separate policies. Recommendation **R10**.

The helper also uses `tau = tau or self.tau`, so an explicit `tau=0` is replaced with the configured value. Distinguish `None` from zero when implementing a controllable update rule; boundary-value tests should cover both.

### B10 — Noise, train mode, and deep exploration lack a unified contract

**Evidence:** C7:L80–86, L289–290, L332–386, L410–429, L470–493. **Static.**

`apply_noise=False` does not disable noise while `self.training=True`. A flag named deterministic therefore cannot guarantee deterministic outputs independently of mode. `train` does not explicitly set learner mode, update the scheduled learning rate, or increment the usual update counter. Noise is reset during action prediction, not with a stated optimizer-step or temporal-consistency schedule. Target noise starts from a copy and is not deliberately refreshed. Only the behavior head is trained for each sample, which is not a bootstrap data mask.

The custom clipping call is unconditional, while the checked QR-DQN API permits `max_grad_norm=None`. That configuration needs a guard. Mode changes also need to reach the custom modules: the base policy's mode helper is written for its own quantile network, not arbitrary added submodules. [Versioned QR-DQN algorithm](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/v2.7.0/sb3_contrib/qrdqn/qrdqn.py)


Keep NoisyNet and bootstrapped exploration, but give each a distinct responsibility: persistent episode-level hypothesis selection, controlled within-policy noise, and explicit head data membership. Add fixed randomized priors and per-head sampling diagnostics if diversity collapses. Evaluate mean-parameter deterministic policy and a separately labeled stochastic policy. Recommendations **R10**, **R11**.

### B11 — Replay storage is orders of magnitude beyond the implied budget

**Evidence:** C7:L173–190; commented C7:L550, L559–560. **Analytical.**

The commented configuration allocates 200,000 **sequences**, each containing 121 observations with four 84×84 uint8 planes: **683,020,800,000 bytes = 636.11 GiB for observations alone**. This is not a measured allocation or the active DQN buffer. NumPy virtual allocation behavior does not make eventual physical storage affordable. Actions, rewards, masks, hidden states, and overhead add to it.

For comparison, the active standard buffer's separate observation and next-observation arrays are approximately **5.257 GiB**, before other arrays. A raw batch of 64 long sequences is about 208.4 MiB uint8 or 833.8 MiB after FP32 conversion, before network activations. Flattening `B*U=5,120` images into the large CNN is consequently a severe feasibility concern.

Store unique frames/transitions in an episode-aware ring and represent sequences as references with generation IDs. Reconstruct frame stacks, overlap, and burn-in on sampling. Budget encoder microbatches independently from recurrent unroll length. Recommendations **R12**, **R13**.

### B12 — PER needs sequence validity, numerical safeguards, and better sampling cost

**Evidence:** C7:L231–258. **Static.**

Every sample computes a full priority array and uses `np.random.choice`; this is linear work in the number of stored sequences. Priorities lack explicit finite/positive validation. Repeated sampled indices can receive overwrite-order-dependent updates. New sequences receive priority 1 before the ring becomes full, even if current informative sequences have much larger priorities. The current mean absolute residual is neither the corrected pairwise loss nor an explicit R2D2-style mixture of maximum and mean time-step error.

Use a sum/min tree or measured equivalent, sequence-level priorities over valid learning steps only, a small uniform mixture, stable duplicate aggregation, and a versioned priority definition. Track effective sample size and priority concentration. Finite-batch max-normalized IS weights are a stability choice and should not be called exact unbiased correction. Recommendation **R14**. [PER](https://arxiv.org/abs/1511.05952), [R2D2](https://openreview.net/forum?id=r1lyTjAqYX)

## Alternative modes and diagnostics

| Finding | Evidence and implication | Proposed refinement |
|---|---|---|
| Learnable coordinates fail | C8:L48–50, L91–96: a 2-value coordinate enters a Linear expecting 16; reproduced | Give the residual a 2-to-16 projection, or apply it to the encoded vector; retain learned spatial encoding (R03) |
| Radial coordinates fail | C8:L17 and L109–112: convolution expects 16 positional channels but radial encoding emits two; reproduced | Derive channel count from the selected encoder or project radial features to the declared size (R03) |
| Raw linear coordinates are unreachable | C8:L31 excludes `linear`, while L123–124 names and implements raw Cartesian coordinates | Expose the existing branch as a valid, tested two-channel mode, separate from the learned and Fourier modes (R03) |
| Frequency count is not general | C8:L101–107 emits `4*num_freq` channels, truncates above 16, underfills below four frequencies; two-frequency failure reproduced | Validate or derive dimensions; make spectral bandwidth an explicit experiment (R03) |
| Optional RNN rejects its default hidden state | C9:L273–279 rejects `None` before L326 can initialize it; reproduced | Initialize before type validation, return a documented sequence contract (R03/R07) |
| Learned recurrent start states cannot be reached through the default call | C9:L67–80 defines fixed buffers and learned `h0`/`c0`, but L273–279 rejects the default state before L326–332 can expand either variant | Preserve fixed and learned start-state modes for LSTM and GRU, and verify that only the learned state is trainable (R03/R06) |
| Wrapper cannot initialize recurrent mode | C10:L47–50 calls the CNN without hidden state and assumes tensor `.shape`; recurrent output is a tuple | Separate feedforward extractor from temporal core, with an explicit adapter (R06) |
| Recurrent extractor keeps only last step | C9:L333–339; incompatible with a per-step value-loss contract unless only a final target is intended | Expose every learning-step feature and keep the existing final-step readout as explicit selection from the same sequence (R06/R07) |
| Width silently changes | C10:L21–25 forces `d_model >= features_dim` despite a final projection already existing | Treat widths as independent; validate divisibility rather than expanding a requested model (R03) |
| Normalization groups are not fully validated | C9:L43–48 only caps group count, without ensuring divisibility for arbitrary widths | Use a divisor check/gcd policy and explicit head divisibility (R03) |
| Attention visualization has wrong assumed shape | C8:L341–348 averages heads by default; visualization assumes a head dimension; local probe gives `[2,5,5]` | Set per-head collection explicitly, bound retention, handle one subplot, record scale and sample IDs (R04) |
| Dormant initializer branches are invalid | C9:L204–208 assumes `Embedding.bias`; L224–237 assumes `q_proj/k_proj/v_proj` on standard MHA | Repair and test existing optional initializer paths against the pinned module contracts (R03) |
| Dropout controls are inconsistent | C9:L34 declares unused `dropout2d`; residual blocks use their own default; C8:L291 applies active dropout | Separate and log spatial/attention/temporal dropout; use consistent sequence masks when warranted (R03/R11) |
| Test shape disagrees with preprocessing | C12:L5, L22 uses `(4,3,84,84)` observations with `use_rnn=False`; saved C13 fails | Test actual stacked grayscale `[B,4,84,84]`, plus separately specified temporal inputs (R02) |
| Export portability is incomplete | Raw C13 has leading indentation; plain Python AST rejects it, while saved IPython output shows execution | Do not equate raw Python parse failure with proof of notebook execution failure; use a documented export/runner (R01) |

## Overall judgment

The active visual stack is a substantial, executable research encoder with a plausible combination of local processing, conditional modulation, position information, and global spatial interaction. Its learning advantages over a conventional encoder have not been established by the saved evidence. The dormant recurrent agent requires a coordinated contract repair, not isolated tensor patches. Correct the interfaces and learning semantics first so that subsequent comparisons measure the methods' merits. The architecture proposal preserves and extends the combinations; diagnostic simplifications belong in controlled comparisons, not as the default end state.
