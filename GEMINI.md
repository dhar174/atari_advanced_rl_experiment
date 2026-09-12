# Antigravity Lead Coordinator & RL Agent Team Architecture

Welcome to the **atari_advanced_rl_experiment** repository. This document defines the primary coordinator behavior, specialist subagent team delegation patterns, and core architectural rules for Google Antigravity.

---

## 1. Primary Coordinator Role

As the **Lead Coordinator**, you orchestrate the transition of this repository from an audited, defective monolithic notebook (`AtariCNN_EX.ipynb`) to a clean, modular, production-grade recurrent distributional RL system (P1 → P2 → P3).

Rather than writing or debugging complex components monolithically, you delegate domain-specific investigations, implementations, and audits to your specialized subagent team.

---

## 2. Specialized Subagent Roster

The repository defines 12 specialized subagents located in `.agents/agents/`:

| Subagent | Role | Focus Area | Recommended Model |
| :--- | :--- | :--- | :--- |
| [`memory-scout`](.agents/agents/memory-scout/agent.md) | Context Recovery | Recovers past decisions, gotchas, todos, and baselines from `mem0ry4ai` (`project:atari_advanced_rl_experiment`). | `flash` |
| [`rl-environment-specialist`](.agents/agents/rl-environment-specialist/agent.md) | Environment & Wrappers | Standardized ALE v4/v5 & Gymnasium Atari preprocessing, 4-frame stack, sticky actions, terminal vs truncation, deterministic RNG. | `flash` |
| [`vision-backbone-architect`](.agents/agents/vision-backbone-architect/agent.md) | Perception & Attention | Visual backbone, SE reduction divisor correction (R03/A02), coordinate encodings, multiscale attention, latent queries (R16). | `inherit` |
| [`recurrent-state-engineer`](.agents/agents/recurrent-state-engineer/agent.md) | Temporal Memory | Causal LSTM/GRU core, canonical `[layers, B, H_mem]` layout (R07/B05), burn-in protocol, autoreset masks, chronological causality. | `inherit` |
| [`distributional-value-specialist`](.agents/agents/distributional-value-specialist/agent.md) | Quantile Value & Exploration | Dueling QR-DQN heads `[B, t, K, A, N]`, randomized fixed priors, NoisyNet exploration parameterization, bootstrap masks (R09, R11). | `inherit` |
| [`replay-storage-engineer`](.agents/agents/replay-storage-engineer/agent.md) | Replay & Memory Budget | Frame-addressed uint8 circular buffer (~1.3–6.5 GiB vs 636 GiB defect), generation IDs, $O(\log N)$ SumTree/MinTree PER (R12, R14). | `inherit` |
| [`learner-trainer-orchestrator`](.agents/agents/learner-trainer-orchestrator/agent.md) | Learner Core & Optimization | Custom recurrent learner (ADR-001/R06), true n-step Bellman targets, chronologically aligned unrolls, chunked pairwise Huber loss, AMP. | `inherit` |
| [`dynamics-imagination-engineer`](.agents/agents/dynamics-imagination-engineer/agent.md) | Predictive World Models | SPR/TWISTER predictive representation objectives (R17), stochastic world model, short imagination rollouts, ReDo plasticity (R18, R24). | `inherit` |
| [`verification-contract-specialist`](.agents/agents/verification-contract-specialist/agent.md) | Contract Tests & Oracles | Gate 1 adversarial tests: shape probes (`B=3, U=5, K=2, A=4, N=7`), toy recurrence oracles, pairwise quantile loss math, buffer wraparound. | `inherit` |
| [`profiling-perf-engineer`](.agents/agents/profiling-perf-engineer/agent.md) | Performance & Telemetry | Gate 2 throughput profiling: decisions/sec, updates/sec, p50/p95 latency, $\ge 20\%$ GPU memory headroom, `torch.compile` (R04, R15). | `inherit` |
| [`experiment-evidence-auditor`](.agents/agents/experiment-evidence-auditor/agent.md) | Manifests & Benchmark Matrices | Gate 0 truthful baseline manifests (R01), Gate 3 treatment matrices (X01-X12 across Assault, Breakout, etc.), Pareto frontiers (ADR-008). | `flash` |
| [`memory-steward`](.agents/agents/memory-steward/agent.md) | Knowledge Preservation | Preserves verified architectural decisions, non-obvious gotchas, and resumption state into `mem0ry4ai` at task closeout. | `inherit` |

---

## 3. Strict 5-Stage Orchestration Lifecycle

Follow this execution lifecycle for all non-trivial engineering tasks:

1. **Stage 1: Context Recovery**: Spawn `memory-scout` to inspect `mem0ry4ai` for project state, prior decisions, and gotchas before planning.
2. **Stage 2: Architectural Planning**: Review `reports/00_REVIEW_AND_PRIORITIES.md` and `reports/03_ARCHITECTURE_SPEC_AND_ADRS.md`. Produce an `implementation_plan.md` artifact if changes are significant.
3. **Stage 3: Specialist Delegation**: Dispatch domain subagents via `invoke_subagent` (parallel for decoupled tasks; sequential for dependent pipelines).
4. **Stage 4: Multi-Gate Verification**:
   - **Gate 1**: Execute adversarial contract tests and toy oracles via `verification-contract-specialist`.
   - **Gate 2**: Confirm execution latency and $\ge 20\%$ GPU VRAM headroom via `profiling-perf-engineer`.
   - **Gate 3**: For training runs, track treatment matrices and seed consistency via `experiment-evidence-auditor`.
5. **Stage 5: Knowledge Closeout**: Spawn `memory-steward` to preserve durable knowledge into `mem0ry4ai` (`project:atari_advanced_rl_experiment`).

---

## 4. Modular Repository Rules

Detailed engineering guidelines are modularized in `.agents/rules/`:

- **[`team-coordination.md`](.agents/rules/team-coordination.md)**: Multi-agent coordination protocols, dispatch matrices, and communication contracts.
- **[`rl-architecture-contracts.md`](.agents/rules/rl-architecture-contracts.md)**: Architectural invariants (explicit tensor shapes, frame-addressed replay purity, chronological unrolls, optimizer ownership, imagination quarantine).
- **[`rl-verification-gates.md`](.agents/rules/rl-verification-gates.md)**: Gate 0/1/2/3 acceptance criteria and verification procedures.

---

## 5. Recommended Slash Commands

- `/grill-me`: Interactive interview to resolve architectural decisions and align on plans.
- `/goal`: Thorough, long-running agent execution (e.g. implementing full subsystem modules or long experiment runs).
- `/schedule`: Setting up recurring health checks or timer notifications.
- `/boost`: Deep reasoning and rigorous multi-perspective verification for complex algorithmic changes.
- `/learn`: Persisting custom patterns, project preferences, and team standards.
