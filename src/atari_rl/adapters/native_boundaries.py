"""Opt-in Gym boundary capture before conversion to the SB3 VecEnv API.

Put this wrapper around a scalar environment *before* ``DummyVecEnv`` or
``SubprocVecEnv``, in place of an episodic-life wrapper. It must receive the
underlying termination and truncation flags, before any other wrapper turns a
life loss into a synthetic terminal. Observation/reward wrappers which pass
those flags through can wrap either side of it.

For example::

    scalar = NativeBoundaryEnv(gym.make("ALE/Assault-v5", frameskip=1),
                               life_loss_segments=True)
    vector = DummyVecEnv([lambda: scalar])
    adapter = SB3VecEnvAdapter(vector, require_native_boundaries=True)

An automatic reset after a life-loss cut advances the same game by one no-op,
as SB3's episodic-life wrapper does. A real end during that no-op instead
causes an actual reset. An explicit adapter reset always forces an actual reset.
"""
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral

import gymnasium as gym
import numpy as np
from stable_baselines3.common.atari_wrappers import EpisodicLifeEnv

from ..actors.boundaries import ActorBoundary


NATIVE_BOUNDARY_INFO_KEY = "_atari_rl_native_boundary"
_VERSION = 1


def _ale_lives(env: gym.Env) -> int:
    try:
        return env.unwrapped.ale.lives()
    except AttributeError as error:
        raise ValueError("native boundary capture needs ALE lives or an explicit lives_reader") from error


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"native boundary {name} must be boolean")
    return bool(value)


def _owned_info(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("native boundary environment info must be a dict")
    if NATIVE_BOUNDARY_INFO_KEY in value:
        raise ValueError(f"environment info already contains reserved key {NATIVE_BOUNDARY_INFO_KEY}")
    return dict(value)


def _metadata(info: dict, kind: str) -> dict:
    payload = info.get(NATIVE_BOUNDARY_INFO_KEY)
    if (not isinstance(payload, dict) or type(payload.get("version")) is not int
            or payload["version"] != _VERSION or payload.get("kind") != kind):
        raise ValueError(f"missing or unsupported native boundary {kind} provenance")
    return payload


@dataclass(frozen=True)
class NativeBoundaryLane:
    """Validate native Gym provenance against a vector lane's observed chronology."""

    generation: int
    life_loss_segments: bool

    @classmethod
    def _read(cls, payload: dict):
        generation = payload.get("generation")
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid native boundary reset generation")
        return cls(generation, _flag(payload.get("life_loss_segments"), "life_loss_segments"))

    @classmethod
    def from_reset(cls, info: dict) -> "NativeBoundaryLane":
        payload = _metadata(info, "reset")
        if not _flag(payload.get("episode_reset"), "episode_reset"):
            raise ValueError("explicit native reset must start a real episode")
        return cls._read(payload)

    def advance(self, info: dict, reset_info: dict | None, *, timeout: bool
                ) -> tuple[ActorBoundary, "NativeBoundaryLane"]:
        payload = _metadata(info, "step")
        if self._read(payload) != self:
            raise ValueError("native step provenance disagrees with the active reset generation or life-loss mode")
        terminated = _flag(payload.get("terminated"), "terminated")
        truncated = _flag(payload.get("truncated"), "truncated")
        life_lost = _flag(payload.get("life_lost"), "life_lost")
        cut = _flag(payload.get("life_loss_cut"), "life_loss_cut")
        segment_end = _flag(payload.get("segment_end"), "segment_end")
        true_end = terminated or truncated
        autoreset = reset_info is not None
        if (cut and (true_end or not life_lost or not self.life_loss_segments)
                or segment_end != (true_end or cut) or segment_end != autoreset
                or timeout != (truncated and not terminated)):
            raise ValueError("native boundary flags disagree with SB3 step results")

        episode_reset = False
        following = self
        if reset_info is not None:
            reset = _metadata(reset_info, "reset")
            following = self._read(reset)
            episode_reset = _flag(reset.get("episode_reset"), "episode_reset")
            if ((true_end and not episode_reset) or following.generation != self.generation + episode_reset
                    or following.life_loss_segments != self.life_loss_segments):
                raise ValueError("invalid native autoreset generation or life-loss mode")

        return ActorBoundary(terminated, truncated, life_lost, segment_end, autoreset, episode_reset), following


class NativeBoundaryEnv(gym.Wrapper):
    """Capture true ends and life loss, with optional episodic-life cuts.

    ``lives_reader`` receives the wrapped scalar environment and returns a
    nonnegative integer. Without one, the wrapper reads ``unwrapped.ale.lives``.
    A decrease to zero is reported as life loss but does not itself create a
    pseudo-terminal: matching the reference, only a positive remaining life
    count creates a synthetic cut. Raw termination/truncation always ends a
    segment, including when both are true.
    """

    def __init__(self, env: gym.Env, *, life_loss_segments: bool,
                 lives_reader: Callable[[gym.Env], int] | None = None, noop_action: int = 0):
        super().__init__(env)
        if type(life_loss_segments) is not bool:
            raise ValueError("life_loss_segments must be boolean")
        if lives_reader is not None and not callable(lives_reader):
            raise ValueError("lives_reader must be callable")
        if (not isinstance(self.action_space, gym.spaces.Discrete)
                or not self.action_space.contains(noop_action)
                or isinstance(noop_action, (bool, np.bool_))):
            raise ValueError("noop_action must be a valid Discrete action")
        current = env
        while isinstance(current, gym.Wrapper):
            if isinstance(current, EpisodicLifeEnv):
                raise ValueError("install NativeBoundaryEnv instead of an episodic-life wrapper")
            if (isinstance(current, gym.wrappers.AtariPreprocessing)
                    and current.terminal_on_life_loss):
                raise ValueError("AtariPreprocessing terminal_on_life_loss hides raw termination")
            current = current.env
        meanings = getattr(env.unwrapped, "get_action_meanings", None)
        if life_loss_segments and callable(meanings):
            if meanings()[int(noop_action)] != "NOOP":
                raise ValueError("noop_action must select the environment's NOOP action")
        self._life_loss_segments = life_loss_segments
        self._lives_reader = lives_reader if lives_reader is not None else _ale_lives
        self._noop_action = int(noop_action)
        self._generation = 0
        self._lives = None
        self._ready = False
        self._pending_pseudo_reset = False
        self._force_real_reset = False

    def _read_lives(self) -> int:
        lives = self._lives_reader(self.env)
        if not isinstance(lives, Integral) or isinstance(lives, (bool, np.bool_)) or lives < 0:
            raise ValueError("lives_reader must return a nonnegative integer")
        return int(lives)

    def force_real_reset_on_next_reset(self) -> None:
        """Make the next reset discard any pending life-loss continuation."""
        self._force_real_reset = True

    def reset(self, *, seed=None, options=None):
        pseudo = (self._pending_pseudo_reset and not self._force_real_reset
                  and seed is None and options is None)
        self._ready = False
        self._pending_pseudo_reset = False
        self._force_real_reset = True  # Retain a real-reset requirement after any failure.
        try:
            if pseudo:
                observation, _, terminated, truncated, info = self.env.step(self._noop_action)
                terminated, truncated = _flag(terminated, "terminated"), _flag(truncated, "truncated")
                real_reset = terminated or truncated
            else:
                real_reset = True
            if real_reset:
                observation, info = self.env.reset(seed=seed, options=options)
            info = _owned_info(info)
            lives = self._read_lives()
            if real_reset:
                self._generation += 1
            self._lives = lives
            info[NATIVE_BOUNDARY_INFO_KEY] = {
                "version": _VERSION, "kind": "reset", "generation": self._generation,
                "episode_reset": real_reset, "life_loss_segments": self._life_loss_segments,
            }
            self._ready = True
            self._force_real_reset = False
            return observation, info
        except BaseException:
            self._force_real_reset = True
            raise

    def step(self, action):
        if not self._ready:
            raise RuntimeError("native boundary environment requires reset before stepping")
        try:
            observation, reward, terminated, truncated, info = self.env.step(action)
            terminated, truncated = _flag(terminated, "terminated"), _flag(truncated, "truncated")
            info = _owned_info(info)
            lives = self._read_lives()
            life_lost = lives < self._lives
            life_loss_cut = (self._life_loss_segments and life_lost and lives > 0
                             and not (terminated or truncated))
            segment_end = terminated or truncated or life_loss_cut
            info[NATIVE_BOUNDARY_INFO_KEY] = {
                "version": _VERSION, "kind": "step", "generation": self._generation,
                "terminated": terminated, "truncated": truncated, "life_lost": life_lost,
                "life_loss_cut": life_loss_cut, "segment_end": segment_end,
                "life_loss_segments": self._life_loss_segments,
            }
            self._lives = lives
            self._pending_pseudo_reset = life_loss_cut
            self._ready = not segment_end
            return observation, reward, terminated or life_loss_cut, truncated, info
        except BaseException:
            self._ready = False
            self._pending_pseudo_reset = False
            self._force_real_reset = True
            raise


def make_native_boundary_env(env: gym.Env, *, life_loss_segments: bool,
                             lives_reader: Callable[[gym.Env], int] | None = None,
                             noop_action: int = 0) -> NativeBoundaryEnv:
    """Construct a scalar native boundary wrapper for either life-loss mode."""
    return NativeBoundaryEnv(env, life_loss_segments=life_loss_segments,
                             lives_reader=lives_reader, noop_action=noop_action)
