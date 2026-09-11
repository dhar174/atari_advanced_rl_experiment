# Evidence record and primary sources

## Repository evidence

| Item | Verified value |
|---|---|
| Notebook | `AtariCNN_EX.ipynb` |
| Repository commit | `d016fd93451cb2d089ff82f43c2f9d799c89294e` |
| Notebook SHA-256 | `b675160ef42cbc38bb6bf77fc7b899eb21a8fc27f293d2d3720a40cd08688a31` |
| Notebook structure | 13 cells: 12 code cells and one markdown cell; 1,556 total source lines |
| Initial tracked project contents | Notebook and one-line README; initial Git working tree clean |
| Saved hardware metadata | Colab GPU/T4 designation; not a verified current device inventory |
| Active experiment | C11: SB3 DQN, `AssaultNoFrameskip-v4`, one vector environment, four-frame stack, `use_rnn=False` |
| Dormant algorithm | C7: `R2D2RainbowQRDQN`; usage example commented out |
| Last saved training statistics | 132,402 timesteps; 4,955 elapsed seconds; 26 reported FPS; 30,600 updates; 644 episodes; rolling reward 331 |
| Training completion | Saved `KeyboardInterrupt`; requested 1M timesteps not demonstrated |
| Saved test results | Plain CNN output `torch.Size([1,512])`; feature-extractor test raises `ValueError: too many values to unpack (expected 4)` |
| Performance claim without supporting artifact | C7 header's >800K Breakout score at 20M frames |

**Location convention:** Cx:Ly means one-based cell position in the JSON `cells` array, followed by one-based source line within that cell. Join the cell's `source` strings without altering content. Execution counters differ from cell positions, particularly near the end. Report claims should be checked against this notebook fingerprint before applying them to a changed notebook.

## Bounded local verification

Selected existing class definitions from cells 8–10 were loaded in memory and tested on CPU tensors. This did not execute installation cells, environment construction, training, model saving, or notebook evaluation. No source file was exported or modified. The local runtime reported **PyTorch 2.14.0, SB3 2.8.0, and Gymnasium 1.2.3**; sb3-contrib was not installed locally. These values describe the probe environment, not the historical Colab environment or a recommended compatibility lock.

| Probe | Observed result | What it establishes |
|---|---|---|
| Active inner CNN, width 512, eight attention heads, eval mode, zeros `[1,4,84,84]` | Output `[1,512]` | One CPU feedforward shape works |
| Parameter inventory of that inner CNN | 6,516,788 parameters; 338,864 in three SE blocks | Actual instantiated parameter count, excluding SB3 wrapper/value head |
| Spatial groups in active blocks | `groups=1` | Active “DW” blocks are not depthwise |
| Learnable coordinate mode, input `[1,4,8,8]` | Matrix multiply fails for `64x2` versus `16x64` | Residual coordinate MLP dimensional defect |
| Radial coordinate mode | Convolution expects 20 input channels, receives six | Positional-channel mismatch |
| Two-frequency sinusoidal coordinate mode | Convolution expects 20 input channels, receives 12 | Frequency option/channel contract mismatch |
| Optional LSTM with default hidden=None | `ValueError`: hidden state must be tuple `(h,c)` | Default-state path rejects before initialization |
| Synthetic target broadcast `[64,80]` with `[64,80,200]` | Dimension mismatch 80 versus 200 | Notebook-style target broadcasting is invalid for ordinary shapes |
| LSTM hidden state `[3,1,16]`, batch=3 | Expects `[1,3,16]` | Sampled hidden-axis contract is wrong |
| Attention recording, B=2, tokens=5, heads=4 | Stored map shape `[2,5,5]` | Head-averaged output differs from visualization's assumption |
| Local BaseBuffer introspection | Abstract `_get_samples`; no `_advance`; constructor requires action_space | Buffer compatibility defects independently supported by installed API |
| Plain Python AST parsing of in-memory cell source | Cells 1–12 code parses after replacing shell escape lines in memory; raw C13 rejects leading indentation | Script-export issue; not proof that IPython cannot run C13 |

The intentionally failing probes reported their observed errors and completed normally as a diagnostic harness. They are not a passing test suite for the notebook. In particular, the full custom recurrent algorithm, CUDA behavior, ROM registration, training improvement, checkpoint compatibility, and learning stability remain unverified.

## Reproducible analytical quantities

All byte calculations below use binary units: GiB = 2^30 bytes and MiB = 2^20 bytes. They describe declared tensor storage or arithmetic work, not measured process/device memory or latency.

| Quantity | Calculation | Result |
|---|---|---:|
| Active replay observation and next-observation arrays | `100000 * 2 * 4 * 84 * 84 * 1 byte` | 5,644,800,000 bytes = 5.257 GiB |
| Commented custom replay observation array | `200000 * (40+80+1) * 4 * 84 * 84` | 683,020,800,000 bytes = 636.113 GiB |
| Custom batch images in uint8 | `64 * 121 * 4 * 84 * 84` | 218,566,656 bytes = 208.441 MiB |
| Same batch in FP32 | Previous × 4 | 874,266,624 bytes = 833.766 MiB |
| Three SE expanded bottlenecks | `2*48*768+768+48 + 2*(2*64*1024+1024+64)` | 338,864 parameters |
| Three SE bottlenecks using divisor 16 | `2*48*3+3+48 + 2*(2*64*4+4+64)` | 1,499 parameters |
| Inner-CNN parameter difference | `(338864-1499)/6516788` | Approximately 5.18% |
| Spatial resolutions | 84 input; kernel8/stride4 gives20; residual stride2 gives10 | 400/100/100 attention tokens |
| Hypothetical dense attention scores | `32*8*(400²+100²+100²)*4` | 184,320,000 bytes = 175.781 MiB |
| Attention/FF matrix products per image | `4*600*512² + 2*600*512*512 + 2*180000*512` | 1,128,038,400 MACs; excludes CNN and other operations |
| Full pairwise loss example | `64*80*10*200*200*4` | 8,192,000,000 bytes = 7.629 GiB |
| One million individual grayscale frames | `1000000*84*84` | 7,056,000,000 bytes = 6.571 GiB |
| 32 latent queries versus 600 source tokens | `32*600` | 19,200 pairs/head; excludes retained local attention |

Storage savings must compare equivalent retained experience. A 200,000-frame ring retains much less history than 200,000 windows spaced 80 decisions apart. Frame deduplication preserves history only if the underlying frame capacity is sized accordingly. Fused attention can avoid materializing the hypothetical dense score tensor; the notebook already requests no attention weights by default.

## Source use and confidence

Primary papers and official documentation support the method descriptions and interface findings. Most architecture combinations, scheduling choices, scores, and acceptance thresholds are original analytical proposals. They should not be attributed to a paper as tested results. Every numerical notebook claim is either a saved observation, a local probe result, or an explicitly labeled calculation.

Versioned SB3/sb3-contrib v2.7.0 source and local SB3 2.8.0 introspection support the API audit. The notebook's header mentions 2.7.4, but its install cells do not pin that pair and the historical environment was not reconstructed. Moving master documentation was used for general contracts, not as proof of the historical installed version. The default PyTorch documentation redirected to a newer version; the attention contract is linked to the explicit 2.8 page.

Source pages were checked during this review. Research scope ends September 10, 2026. Simulus's current v4 title and May 2026 revision were checked rather than reusing older M³ framing. An OC-STORM OpenReview page required browser verification; no specific score, venue, or annotation count from that inaccessible page is used to rank recommendations. Annotation-assisted object modeling is discussed only as a separately disclosed alternative.

## Primary bibliography

### Library and environment contracts

1. Stable-Baselines3 maintainers. [DQN documentation](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html). Living documentation. Supports active algorithm identity, standard options, and normalization behavior.
2. Stable-Baselines3 maintainers. [Vectorized environments](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html). Living documentation. Supports VecEnv return/autoreset conventions and subprocess requirements.
3. Stable-Baselines3 maintainers. [BaseBuffer and replay implementations, v2.7.0](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/v2.7.0/stable_baselines3/common/buffers.py). Versioned source. Constructor, abstract methods, storage conventions.
4. Stable-Baselines3 maintainers. [Off-policy algorithm, v2.7.0](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/v2.7.0/stable_baselines3/common/off_policy_algorithm.py). Versioned source. Collector/store signatures, state advancement, persistence.
5. Stable-Baselines3 maintainers. [Common policies, v2.7.0](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/v2.7.0/stable_baselines3/common/policies.py). Versioned source. Feature-extraction arity and preprocessing ownership.
6. sb3-contrib maintainers. [QR-DQN policy, v2.7.0](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/v2.7.0/sb3_contrib/qrdqn/policies.py). Versioned source. Build factory, optimizer membership, accepted policy options.
7. sb3-contrib maintainers. [QR-DQN algorithm, v2.7.0](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/v2.7.0/sb3_contrib/qrdqn/qrdqn.py). Versioned source. Target update, training-mode and gradient-clipping behavior.
8. sb3-contrib maintainers. [Quantile Huber utility, v2.7.0](https://raw.githubusercontent.com/Stable-Baselines-Team/stable-baselines3-contrib/v2.7.0/sb3_contrib/common/utils.py). Versioned source. Independent reference for pairwise quantile loss and reduction conventions.
9. PyTorch contributors. [MultiheadAttention, version 2.8](https://docs.pytorch.org/docs/2.8/generated/torch.nn.MultiheadAttention.html). Official documentation. Optimized attention eligibility and head-averaging behavior.
10. Farama Foundation. [ALE environments](https://ale.farama.org/environments/). Living documentation. Environment options, observations, action/sticky-action conventions.
11. Farama Foundation. [Gymnasium AtariPreprocessing](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.AtariPreprocessing). Living documentation. Preprocessing and repeat/boundary configuration.

### Foundational methods

12. Hessel et al. [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/abs/1710.02298). 2017 preprint; AAAI 2018. Evidence for studying complementary DQN improvements together.
13. Dabney, Rowland, Bellemare, and Munos. [Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044). 2017 preprint; AAAI 2018. Fixed quantile value learning.
14. Kapturowski et al. [Recurrent Experience Replay in Distributed Reinforcement Learning](https://openreview.net/forum?id=r1lyTjAqYX). ICLR 2019. [Paper PDF](https://openreview.net/pdf?id=r1lyTjAqYX). Recurrent replay, burn-in, and representation staleness.
15. Schaul, Quan, Antonoglou, and Silver. [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952). 2015 preprint; ICLR 2016. Priority sampling and importance correction.
16. Osband et al. [Deep Exploration via Bootstrapped DQN](https://arxiv.org/abs/1602.04621). 2016. Ensemble exploration with persistent hypotheses.
17. Osband, Aslanides, and Cassirer. [Randomized Prior Functions for Deep Reinforcement Learning](https://arxiv.org/abs/1806.03335). NeurIPS 2018. Fixed priors for uncertainty-driven exploration.
18. Fortunato et al. [Noisy Networks for Exploration](https://arxiv.org/abs/1706.10295). 2017 preprint; ICLR 2018. Learned parameter noise.
19. Liu et al. [An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution](https://arxiv.org/abs/1807.03247). NeurIPS 2018. Explicit coordinate channels.
20. Hu, Shen, and Sun. [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507). 2017 preprint; CVPR 2018. Channel recalibration.
21. Perez et al. [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871). 2017 preprint; AAAI 2018. Feature-wise conditional affine modulation.
22. Wu and He. [Group Normalization](https://arxiv.org/abs/1803.08494). ECCV 2018. Feature normalization independent of batch statistics.
23. Dabney, Ostrovski, Silver, and Munos. [Implicit Quantile Networks for Distributional Reinforcement Learning](https://arxiv.org/abs/1806.06923). ICML 2018. Sampled quantile functions and risk-sensitive choices.
24. Yang et al. [Fully Parameterized Quantile Function for Distributional Reinforcement Learning](https://arxiv.org/abs/1911.02140). NeurIPS 2019. Learned quantile fractions and values.
25. Parisotto et al. [Stabilizing Transformers for Reinforcement Learning](https://arxiv.org/abs/1910.06764). 2019 preprint; ICML 2020. Gated temporal attention and stability.
26. Jaegle et al. [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206). ICML 2021. Latent cross-attention; general perception evidence, not proof of Atari transfer.

### Predictive learning, plasticity, and exploration

27. Schwarzer et al. [Data-Efficient Reinforcement Learning with Self-Predictive Representations](https://arxiv.org/abs/2007.05929). 2020 preprint; ICLR 2021. Future latent prediction and augmentation.
28. Schwarzer et al. [Bigger, Better, Faster: Human-level Atari with human-level efficiency](https://arxiv.org/abs/2305.19452). ICML 2023. Larger value networks and coordinated sample-efficiency improvements. [Official implementation](https://github.com/google-research/google-research/tree/master/bigger_better_faster).
29. Sokar, Agarwal, Castro, and Evci. [The Dormant Neuron Phenomenon in Deep Reinforcement Learning](https://arxiv.org/abs/2302.12902). ICML 2023. Selective neuron recycling and plasticity.
30. Lee et al. [PLASTIC: Improving Input and Label Plasticity for Sample Efficient Reinforcement Learning](https://arxiv.org/abs/2306.10711). NeurIPS 2023. Combining input and label plasticity mechanisms.
31. Badia et al. [Never Give Up: Learning Directed Exploration Strategies](https://arxiv.org/abs/2002.06038). ICLR 2020. Intrinsic exploration and policy diversity.
32. Badia et al. [Agent57: Outperforming the Atari Human Benchmark](https://arxiv.org/abs/2003.13350). ICML 2020. Exploration meta-control and broad Atari performance.
33. Kapturowski et al. [Human-level Atari 200x faster](https://arxiv.org/abs/2209.07550). 2022 preprint; ICLR 2023. MEME's coordinated stability, scale, and policy-distillation improvements.

### Frontier model-based directions

34. Hafner, Pasukonis, Ba, and Lillicrap. [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104). 2023 preprint, revised 2024; journal publication 2025. DreamerV3 and latent imagination. [Official implementation](https://github.com/danijar/dreamerv3).
35. Zhang, Wang, Sun, Yuan, and Huang. [STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning](https://arxiv.org/abs/2310.09615). NeurIPS 2023. Stochastic temporal latent modeling. [Official implementation](https://github.com/weipu-zhang/STORM).
36. Wang et al. [EfficientZero V2: Mastering Discrete and Continuous Control with Limited Data](https://arxiv.org/abs/2403.00564). ICML 2024. Search-based sample-efficient learning. [Official implementation](https://github.com/Shengjiewang-Jason/EfficientZeroV2).
37. Alonso et al. [Diffusion for World Modeling: Visual Details Matter in Atari](https://arxiv.org/abs/2405.12399). NeurIPS 2024. DIAMOND, visual fidelity, and imagination. [Project](https://diamond-wm.github.io/).
38. Burchi and Timofte. [Learning Transformer-based World Models with Contrastive Predictive Coding](https://arxiv.org/abs/2503.04416). ICLR 2025. TWISTER's action-conditioned temporal representation objective. [Official implementation](https://github.com/burchim/TWISTER).
39. Cohen, Wang, Kang, Gadot, and Mannor. [Simulus: Combining Improvements in Sample-Efficient World Model Agents](https://arxiv.org/html/2502.11537v4). Initial preprint 2025; v4 May 10, 2026. Current revision supersedes the earlier framing associated with M³. Modular tokens, intrinsic motivation, prioritized world-model replay, and prediction heads. [Version record](https://arxiv.org/abs/2502.11537).
40. Zhang et al. [DyMoDreamer: World Modeling with Dynamic Modulation](https://arxiv.org/abs/2509.24804). September 29, 2025 preprint. Motion-conditioned world modeling; its broad superiority claims are not adopted as verified leaderboard conclusions.

### Evaluation

41. Agarwal, Schwarzer, Castro, Courville, and Bellemare. [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264). NeurIPS 2021. Robust aggregate metrics, uncertainty, and evaluation methodology.

## Interpretation boundary

Delivery checks read all six Markdown files back from disk, resolved their local document links, validated explicit notebook cell/line references, and checked that all three ranking views contain the same 27 recommendations and scores in the declared order. The notebook SHA-256 remained unchanged, and both original tracked files matched their HEAD Git object hashes. Git reported only the new `reports/` directory; it contained only the six Markdown reports.

The bibliography supplies evidence for individual methods and some demonstrated combinations. The reports' complete recurrent quantile ensemble with cross-scale object queries, action-conditioned prediction, plasticity control, and gated imagination remains a proposed research architecture. Its merit must be established by the interaction experiments and acceptance gates, with all compute and data sources disclosed.
