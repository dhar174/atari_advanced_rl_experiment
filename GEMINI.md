# Optional Antigravity specialist workflow

Use this roster when work in Antigravity benefits from a specialist.
[AGENTS.md](AGENTS.md) governs all repository work, including delegated work.
Keep the original notebook as the source record, repair and exercise intended
modes, and keep the pinned Assault reference reproducible. The
[acceptance gates](reports/04_EXPERIMENTS_AND_ACCEPTANCE.md) determine which
evidence is required. A reduced example, synthetic check, or feedforward
reference run does not stand in for full recurrent integration evidence.

## Specialist roster

| Specialist | When to use |
| --- | --- |
| [Memory scout](.agents/agents/memory-scout/agent.md) | Recover prior constraints, decisions, and verified baselines when project memory is available. |
| [RL environment specialist](.agents/agents/rl-environment-specialist/agent.md) | Review Atari protocols, preprocessing, seeds, and episode boundaries. |
| [Vision backbone architect](.agents/agents/vision-backbone-architect/agent.md) | Repair and verify visual modes, SE capacity, initialization, and attention. |
| [Recurrent state engineer](.agents/agents/recurrent-state-engineer/agent.md) | Review LSTM/GRU state, resets, burn-in, and causal target unrolls. |
| [Distributional value specialist](.agents/agents/distributional-value-specialist/agent.md) | Review quantile and dueling heads, NoisyNet, fixed priors, and bootstrap masks. |
| [Replay storage engineer](.agents/agents/replay-storage-engineer/agent.md) | Review frame storage, sequence reconstruction, and prioritized sampling. |
| [Learner trainer orchestrator](.agents/agents/learner-trainer-orchestrator/agent.md) | Review optimizer ownership, Bellman targets, and learner synchronization. |
| [Dynamics imagination engineer](.agents/agents/dynamics-imagination-engineer/agent.md) | Review predictive representations, world models, and quarantined imagination. |
| [Verification contract specialist](.agents/agents/verification-contract-specialist/agent.md) | Build focused regression tests, shape probes, and independent numerical oracles. |
| [Profiling performance engineer](.agents/agents/profiling-perf-engineer/agent.md) | Inspect measured timings, memory, counters, and actual operator dispatch. |
| [Experiment evidence auditor](.agents/agents/experiment-evidence-auditor/agent.md) | Verify provenance, acceptance receipts, and controlled comparisons. |
| [Memory steward](.agents/agents/memory-steward/agent.md) | Curate verified durable findings when an approved project memory store is available. |

## How to use the roster

1. Read the issue, applicable design reports, and current implementation.
   Recover additional context from project memory only if the tool is
   available and its use is authorized. The repository remains usable
   without it.
2. Select only the specialists needed. Specify their scope, relevant paths,
   constraints, expected evidence, and whether they should review or edit.
   Use the current implementation to locate files, and distinguish active
   behavior from proposed roadmap work.
3. Verify against the applicable gates and separate observed results from
   blockers or missing evidence. Suggested architectures, hardware targets,
   and review roles do not authorize expanding the task, changing defaults,
   or weakening the existing design and its acceptance criteria.
