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
   - FrameStore checkpoint version 3 persists separate 16-byte identities for frame and transition writes plus an eight-byte decision ordinal per slot. Loading version 2 retains frame handles and assigns fresh transition identities. Save the upgraded checkpoint before sharing new sequence references across restores. A handle survives restoration of its original frame. Foreign rings and divergent writes after rollback receive different identities even at equal frame IDs and generations. The transient store epoch rejects gathers interrupted by a restore. Version 1 lacks these identities and cannot safely validate existing handles.

3. **Generation-safe references and bounded overwrite-race protection:**
   - Every slot carries monotonic 64-bit `generation` and `frame_id`. Slot reuse bumps `generation` and clears `occupied` before payload mutation.
   - Materialization snapshots topology/metadata and `store.epoch` under `store.lock`, performs vectorized pixel gathers into a thread-safe bounded `StagingPool` outside the lock, and revalidates `store.epoch` and every touched `(slot, generation, frame_id)` before returning a batch. Validation, merge, and `FrameReplayBatch.validate()` run inside the lease-release guard so failures raise loudly without leaking staging leases.
   - `FrameUniformSampler` preserves its generator state when all resampling retries exhaust with `OverwriteRaceError`.

4. **`learn_start_slot`-anchored `SequenceIndex`:**
   - Anchors each window at its first learning transition slot (`s_learn`), tracking `_published_gen` and `_published_seq_id` so repeated `drain()` calls preserve `sequence_id` and guarantee `0 <= len(replay) <= published_starts <= real_agent_decisions`.
   - Supports both `boundary_policy="pad_and_mask"` (default, matching R07 `RecurrentReplayRow` single-segment padding) and `boundary_policy="exclude_incomplete"`.
   - Rejects `require_pre_state=False` when recurrent states are enabled (`store.spec.states_enabled`).
   - A sequence reference also carries a digest of the included transition writes and successor frames. Forks that attach different decisions to a saved frontier cannot reuse one another's references, including extensions of drained windows. Attaching a decision beyond a window's final observation leaves that window valid.
   - Before a vector tick or drain, replay reserves capacity for every pending and incoming decision. At the int64 limit this conservative bound can reject work that would publish fewer starts. The final int64 ID is usable, and the next counter value then represents exhaustion.
   - Exposes `SequenceIndexListener` lifecycle hooks (`on_start_added`, `on_start_updated`, `on_start_removed`) and stable `sequence_id`s for R14 priority trees, committing index state before notifying listeners.
   - Verified incrementally against a brute-force `recompute_reference()` oracle across multi-wraparound histories (`>= 10 * capacity_frames`).

5. **Explicit frame-stack, provenance, and recurrent pre-state contracts:**
   - `stack_pad_mode`: `"zero"` (default, matching SB3 `VecFrameStack`) or `"repeat_first"` (matching Gymnasium `FrameStackObservation(padding_type="reset")`).
   - `stack_boundary`: `"segment"` (default, matching `NativeBoundaryEnv` + `VecFrameStack`) or `"episode"` (visual continuity across life-loss without crossing episode or recurrent segment boundaries).
   - `state_snapshot_stride`: defaults to `1` (full R07 parity); larger strides align snapshots to `segment_step % stride == 0` with `always_snapshot=observation_reset`, allocate a free-list pool, and restrict mid-segment starts to snapshotted slots.
   - `behavior_noise_refs` is stored per transition with shape `[B, T]` (`-1` on invalid slots), and `state_policy_version` tracks the policy version that produced `pre_state` via `_LaneCursor.last_post_state_policy_version`.
   - After restore, new actor IDs may start normally. Reused IDs require a reset session at decision zero in a strictly newer episode for each lane. The first successful tick flushes any retained short tail and starts a separate timeline. Replay never restores simulator state or live actor carry.
   - With bootstrap heads configured, the learner requires a membership provider. Direct transition writes also require an explicit boolean mask. An all-false mask intentionally excludes that decision from every head. Explicit membership is independent of the behavior head. Unknown producing-policy versions remain unknown across a change to a known acting policy.
   - Episode-continuous stacks preserve broken predecessor links after eviction. A recurrent reset permits visual padding only at a true episode start in this mode. Vector tick preflight checks successor and generation limits, vocabulary capacity and earlier writes that would evict a later lane's inputs.

6. **Separated durable vs. ephemeral accounting:**
   - `FrameReplayMemoryReport` (snapshotted under `store.lock`) and `resources.replay_storage()` (preserving custom mapping payloads regardless of `status`) report durable ring/metadata/index/state/priority bytes separately from bounded ephemeral `StagingPool` bytes, with `feature_cache_bytes=0`.
   - `index_bytes` measures backing bytes for NumPy `SequenceIndex` arrays (excluding Python heap `_plans`, `_reasons`, and lane cursor dicts).
   - `StagingPool` requests `pin_memory` only when `torch.cuda.is_available()` and reports both `pin_memory_requested` and `pin_memory_active` truthfully on CPU-only hosts.

   - Transition metadata uses 167 bytes per slot. Retained episodes count actor and episode pairs. Decision spans use the order of transition attachment, excluding terminal-only and frontier frames.
   - The default sample limit is 64 rows. Configure `max_batch_size` explicitly for larger samples. Each pooled assembly reserves a lease before allocating its metadata. NumPy gathers directly into staging. Ordinary sampling clones the output for ownership, while `sample_staged` returns a lease for the duration of a context.
   - Reports measure durable array storage and current pool allocation. At the configured row limit they estimate staging capacity, an owned observation copy, returned metadata and state tensors, and assembly scratch for frame indices, padding and pre-merge carry. The sampler permutation uses the current valid start count. Python objects, caller-retained batches, validation temporaries and allocator overhead need separate process measurements.
