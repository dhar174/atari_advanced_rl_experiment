
"""Checkpoint events at boundaries of the pinned SB3 training loop."""

from contextlib import contextmanager
import signal
from threading import current_thread, main_thread

from stable_baselines3.common.callbacks import BaseCallback

from .artifacts import preserve_primary_error
from .continuation_checkpoint import set_process_rng_state


class RecoveryBoundary(BaseCallback):
    def __init__(self, *, store, profiler, save, rng=None, on_start=None):
        super().__init__()
        self.store = store
        self.profiler = profiler
        self.save = save
        self.rng = rng
        self.on_start = on_start
        self.interrupt_requested = False
        self.handled_interrupt = False

    @contextmanager
    def defer_interrupt(self):
        if not self.store or not self.store.policy.on_interrupt or current_thread() is not main_thread():
            yield
            return

        def request(_sig, _frame):
            if self.interrupt_requested:
                raise KeyboardInterrupt("second SIGINT during checkpoint shutdown")
            self.interrupt_requested = True

        previous = signal.signal(signal.SIGINT, request)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)

    def _on_training_start(self):
        if self.rng is not None:
            # SB3 has reset the new environment and initialized its callback.
            set_process_rng_state(self.rng)
            self.rng = None
        if self.on_start is not None:
            self.on_start()

    def _on_rollout_start(self):
        if self.profiler is None:
            self.completed_cycle()

    def _on_step(self):
        return True

    def completed_cycle(self):
        if self.store is None:
            return
        if not self.interrupt_requested:
            self.save("periodic")
        if self.interrupt_requested:
            error = KeyboardInterrupt("SIGINT at a completed SB3 cycle boundary")
            self.handled_interrupt = True
            with preserve_primary_error("save recovery checkpoint on interruption", error):
                self.save("interrupt")
            raise error
