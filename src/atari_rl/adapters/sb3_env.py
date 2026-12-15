"""Translate the pinned SB3 VecEnv API for native collection callers."""
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import (
    VecCheckNan, VecEnv, VecExtractDictObs, VecFrameStack, VecMonitor, VecNormalize,
    VecTransposeImage, VecVideoRecorder,
)


_DELEGATE_RESET_INFO = (VecCheckNan, VecExtractDictObs, VecFrameStack, VecMonitor,
                        VecNormalize, VecTransposeImage, VecVideoRecorder)
_PRESERVE_OUTPUT = (VecCheckNan, VecMonitor, VecVideoRecorder)


def _output_source(env: VecEnv) -> VecEnv:
    while type(env) in _PRESERVE_OUTPUT:
        env = env.venv
    return env


def _observation_dtype(env: VecEnv) -> np.dtype:
    source = _output_source(env)
    key = None
    if type(source) is VecExtractDictObs:
        key = source.key
        source = _output_source(source.venv)
    # Enabled VecNormalize returns float32 even when the Box is float64.
    if (type(source) is VecNormalize and source.norm_obs
            and (key is None or key in (source.norm_obs_keys or ()))):
        return np.dtype("float32")
    return env.observation_space.dtype


@dataclass(frozen=True)
class VecEnvSpec:
    num_envs: int
    observation_shape: tuple[int, ...]
    observation_dtype: np.dtype
    action_count: int


@dataclass(frozen=True)
class VectorReset:
    observations: np.ndarray
    infos: tuple[dict, ...]


@dataclass(frozen=True)
class VectorStep:
    """The step batch and per-lane final observations are distinct."""
    observations: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    infos: tuple[dict, ...]
    terminal_observations: tuple[np.ndarray | None, ...]
    autoreset_infos: tuple[dict | None, ...]


class SB3VecEnvAdapter:
    """Borrow a VecEnv. The caller owns reset timing and resource cleanup."""

    def __init__(self, env: VecEnv):
        if not isinstance(env, VecEnv):
            raise TypeError("expected an SB3 VecEnv")
        if not isinstance(env.observation_space, spaces.Box):
            raise ValueError("expected a Box observation space")
        actions = env.action_space
        if not isinstance(actions, spaces.Discrete) or actions.start != 0:
            raise ValueError("expected a zero-based Discrete action space")
        if type(env.num_envs) is not int or env.num_envs < 1:
            raise ValueError("expected a positive VecEnv lane count")
        self._env = env
        # These pinned wrappers delegate reset without populating reset_infos.
        provider = env
        while type(provider) in _DELEGATE_RESET_INFO:
            provider = provider.venv
        self._reset_info_source = provider
        self.spec = VecEnvSpec(env.num_envs, env.observation_space.shape,
                               _observation_dtype(env), int(actions.n))

    def _observation(self, value: object, *, batched: bool) -> np.ndarray:
        shape = self.spec.observation_shape
        if batched:
            shape = (self.spec.num_envs, *shape)
        dtype = self.spec.observation_dtype
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            name = "observations" if batched else "terminal observation"
            raise ValueError(f"expected {name} with shape {shape} and dtype {dtype}")
        if dtype.kind == "f" and not np.isfinite(value).all():
            name = "observations" if batched else "terminal observation"
            raise ValueError(f"expected finite {name}")
        return value

    def _infos(self, values: object, *, name: str) -> tuple[dict, ...]:
        if (not isinstance(values, (list, tuple)) or len(values) != self.spec.num_envs
                or not all(isinstance(info, dict) for info in values)):
            raise ValueError(f"expected one {name} dict per VecEnv lane")
        return tuple(deepcopy(info) for info in values)

    def reset(self, *, seed: int | None = None) -> VectorReset:
        if seed is not None:
            if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or seed < 0:
                raise ValueError("seed must be a nonnegative integer")
            self._env.seed(int(seed))
        observations = self._observation(self._env.reset(), batched=True)
        return VectorReset(observations.copy(), self._infos(self._reset_info_source.reset_infos, name="reset info"))

    def step(self, actions: np.ndarray) -> VectorStep:
        shape = (self.spec.num_envs,)
        if (not isinstance(actions, np.ndarray) or actions.shape != shape
                or actions.dtype.kind not in ("i", "u")):
            raise ValueError(f"expected one integer action per VecEnv lane with shape {shape}")
        if ((actions < 0) | (actions >= self.spec.action_count)).any():
            raise ValueError("action index is outside the Discrete action space")

        observations, rewards, dones, step_infos = self._env.step(actions.astype(np.int64, copy=True))
        observations = self._observation(observations, batched=True)
        if (not isinstance(rewards, np.ndarray) or rewards.shape != shape
                or not np.issubdtype(rewards.dtype, np.floating) or not np.isfinite(rewards).all()):
            raise ValueError("expected a finite floating reward per VecEnv lane")
        if not isinstance(dones, np.ndarray) or dones.shape != shape or dones.dtype != np.bool_:
            raise ValueError("expected a boolean done flag per VecEnv lane")

        infos = self._infos(step_infos, name="step info")
        reset_infos = self._infos(self._reset_info_source.reset_infos, name="reset info")
        truncated = np.zeros(shape, dtype=np.bool_)
        terminal = []
        for lane, (done, info) in enumerate(zip(dones, infos, strict=True)):
            timeout = info.get("TimeLimit.truncated", None if done else False)
            if not isinstance(timeout, (bool, np.bool_)) or (timeout and not done):
                raise ValueError(f"invalid or missing TimeLimit.truncated for VecEnv lane {lane}")
            truncated[lane] = timeout
            final = info.get("terminal_observation")
            if final is not None and not done:
                raise ValueError(f"terminal observation on an active VecEnv lane {lane}")
            terminal.append(self._observation(final, batched=False) if final is not None else None)

        return VectorStep(observations.copy(), rewards.copy(), dones.copy(), dones & ~truncated,
                          truncated, infos, tuple(terminal),
                          tuple(info if done else None for info, done in zip(reset_infos, dones, strict=True)))
