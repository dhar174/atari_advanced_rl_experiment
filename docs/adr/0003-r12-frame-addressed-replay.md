# ADR-003 Implementation Note — R12 Frame-Addressed Replay

- **Status:** Accepted implementation of [ADR-003](../../reports/03_ARCHITECTURE_SPEC_AND_ADRS.md#adr-003--use-frame-addressed-storage-and-explicit-sequence-metadata) (issues `#68`–`#74`)
- **Date:** 2026-12-22
- **Scope:** R12.1–R12.6 (Gate 1 CPU contracts; does not alter historical audit numbers or claim Gate 2 / CUDA / R14 completion)

## Concrete design choices

1. **Backward-compatible package layout:**
   - Moved `src/atari_rl/replay.py` verbatim to `src/atari_rl/replay/legacy.py` and re-exported all legacy and helper symbols from `src/atari_rl/replay/__init__.py` (using PEP 562 lazy exports for index/materializer/store modules to prevent import-order cycles with `recurrent_replay.py`).
   - Kept `RecurrentReplayStore` and `ReplayWindowAssembler` intact as the R07 reference oracle; generalized `RecurrentLearner` to accept either `RecurrentReplayStore` or `FrameReplayStore`.

2. **Write-once frontier frame storage (`FrameStore`):**
   - Stores each unique `uint8 [H, W]` frame once in a Structure-of-Arrays ring with explicit `capacity_unit="unique_frames"`.
   - Open frontier frames upgrade once from `has_transition=False` to `has_transition=True` without duplicating `next_observation` pixels.
   - `terminal_observation` occupies a closed terminal-only frame slot (`is_terminal_frame=True, has_transition=False`), strictly separated from the next segment's autoreset observation.

3. **Generation-safe references and bounded overwrite-race protection:**
   - Every slot carries monotonic 64-bit `generation` and `frame_id`. Slot reuse bumps `generation` and clears `occupied` before payload mutation.
   - Materialization snapshots topology/metadata under `store.lock`, performs vectorized pixel gathers into a bounded `StagingPool` outside the lock, and revalidates every touched `(slot, generation, frame_id)` before returning a batch. Races raise `OverwriteRaceError` and trigger bounded resampling without leaking staging leases.

4. **`learn_start_slot`-anchored `SequenceIndex`:**
   - Anchors each window at its first learning transition slot (`s_learn`), guaranteeing `0 <= len(replay) <= published_starts <= real_agent_decisions`.
   - Supports both `boundary_policy="pad_and_mask"` (default, matching R07 `RecurrentReplayRow` single-segment padding) and `boundary_policy="exclude_incomplete"`.
   - Exposes `SequenceIndexListener` lifecycle hooks (`on_start_added`, `on_start_updated`, `on_start_removed`) and stable `sequence_id`s for R14 priority trees.
   - Verified incrementally against a brute-force `recompute_reference()` oracle across multi-wraparound histories.

5. **Explicit frame-stack and recurrent pre-state contracts:**
   - `stack_pad_mode`: `"zero"` (default, matching SB3 `VecFrameStack`) or `"repeat_first"` (matching Gymnasium `FrameStackObservation(padding_type="reset")`).
   - `stack_boundary`: `"segment"` (default, matching `NativeBoundaryEnv` + `VecFrameStack`) or `"episode"` (visual continuity across life-loss without crossing episode or recurrent segment boundaries).
   - `state_snapshot_stride`: defaults to `1` (full R07 parity); larger strides allocate a free-list pool and restrict mid-segment starts to snapshotted slots.

6. **Separated durable vs. ephemeral accounting:**
   - `FrameReplayMemoryReport` and `resources.replay_storage()` report durable ring/metadata/index/state/priority bytes separately from bounded ephemeral `StagingPool` bytes, with `feature_cache_bytes=0`.
   - `StagingPool` requests `pin_memory` only when `torch.cuda.is_available()` and reports `pin_memory_requested` vs. `pin_memory_active` truthfully on CPU-only hosts.
