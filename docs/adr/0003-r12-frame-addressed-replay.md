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
   - `terminal_observation` occupies a closed terminal-only frame slot (`is_terminal_frame=True, has_transition=False`) linked via dedicated `terminal_next_*` arrays, strictly separated from cross-segment `_next_*` links so `stack_boundary="episode"` across life-loss never orphans terminal observations or leaks autoreset observations.
   - `FrameReplayStore.append_tick()` prepares and validates the entire tick (including `observation_reset=True` on first lane step, duplicate `actor_id` rejection, `int64.max` guards, and stack parity on both `observation` and `terminal_observation`) before mutating the ring, index, or lane cursors.
   - `FrameStore.load_state_dict()` performs strict key/type/invariant validation and bumps `store.epoch` so pre-restore `FrameRef`/`SequenceStartRef` handles cannot alias restored state.

3. **Generation-safe references and bounded overwrite-race protection:**
   - Every slot carries monotonic 64-bit `generation` and `frame_id`. Slot reuse bumps `generation` and clears `occupied` before payload mutation.
   - Materialization snapshots topology/metadata and `store.epoch` under `store.lock`, performs vectorized pixel gathers into a thread-safe bounded `StagingPool` outside the lock, and revalidates `store.epoch` and every touched `(slot, generation, frame_id)` before returning a batch. Validation, merge, and `FrameReplayBatch.validate()` run inside the lease-release guard so failures raise loudly without leaking staging leases.
   - `FrameUniformSampler` preserves its generator state when all resampling retries exhaust with `OverwriteRaceError`.

4. **`learn_start_slot`-anchored `SequenceIndex`:**
   - Anchors each window at its first learning transition slot (`s_learn`), tracking `_published_gen` and `_published_seq_id` so repeated `drain()` calls preserve `sequence_id` and guarantee `0 <= len(replay) <= published_starts <= real_agent_decisions`.
   - Supports both `boundary_policy="pad_and_mask"` (default, matching R07 `RecurrentReplayRow` single-segment padding) and `boundary_policy="exclude_incomplete"`.
   - Rejects `require_pre_state=False` when recurrent states are enabled (`store.spec.states_enabled`).
   - Exposes `SequenceIndexListener` lifecycle hooks (`on_start_added`, `on_start_updated`, `on_start_removed`) and stable `sequence_id`s for R14 priority trees, committing index state before notifying listeners.
   - Verified incrementally against a brute-force `recompute_reference()` oracle across multi-wraparound histories (`>= 10 * capacity_frames`).

5. **Explicit frame-stack, provenance, and recurrent pre-state contracts:**
   - `stack_pad_mode`: `"zero"` (default, matching SB3 `VecFrameStack`) or `"repeat_first"` (matching Gymnasium `FrameStackObservation(padding_type="reset")`).
   - `stack_boundary`: `"segment"` (default, matching `NativeBoundaryEnv` + `VecFrameStack`) or `"episode"` (visual continuity across life-loss without crossing episode or recurrent segment boundaries).
   - `state_snapshot_stride`: defaults to `1` (full R07 parity); larger strides align snapshots to `segment_step % stride == 0` with `always_snapshot=observation_reset`, allocate a free-list pool, and restrict mid-segment starts to snapshotted slots.
   - `behavior_noise_refs` is stored per transition with shape `[B, T]` (`-1` on invalid slots), and `state_policy_version` tracks the policy version that produced `pre_state` via `_LaneCursor.last_post_state_policy_version`.
   - `RecurrentLearner.attach_actor_collection()` rejects reused `actor_id`s already present in restored `FrameReplayStore` lane history so post-restore collection requires a fresh actor ID namespace.

6. **Separated durable vs. ephemeral accounting:**
   - `FrameReplayMemoryReport` (snapshotted under `store.lock`) and `resources.replay_storage()` (preserving custom mapping payloads regardless of `status`) report durable ring/metadata/index/state/priority bytes separately from bounded ephemeral `StagingPool` bytes, with `feature_cache_bytes=0`.
   - `index_bytes` measures backing bytes for NumPy `SequenceIndex` arrays (excluding Python heap `_plans`, `_reasons`, and lane cursor dicts).
   - `StagingPool` requests `pin_memory` only when `torch.cuda.is_available()` and reports both `pin_memory_requested` and `pin_memory_active` truthfully on CPU-only hosts.
