"""In-memory R05 state hooks. No SB3 checkpoint format or filesystem publication."""
from copy import deepcopy
from dataclasses import asdict

import torch

from .recurrent_learner import Counters, RecurrentLearner, validate_adam_settings


_VERSION = 1


def _coverage(learner):
    rng = learner.sampler.rng_coverage
    return {
        "rng": {"status": "present", "coverage": rng} if rng else {"status": "not_captured"},
        "fixed_prior": {"status": "inapplicable"},
        "scaler": {"status": "inapplicable"},
        "environment": {"status": "not_captured"},
    }


def _bindings(learner):
    names = {id(p): name for name, p in learner.online.named_parameters()}
    return [[names[id(p)] for p in group["params"]] for group in learner.optimizer.param_groups]


def _active_steps(learner):
    """Distinguish an inactive branch from a dropped optimizer slot."""
    return {name: learner.optimizer.state[p]["step"].item()
            for name, p in learner.online.named_parameters() if p in learner.optimizer.state}


def _same_metadata(saved, expected):
    if type(saved) is not type(expected):
        return False
    if isinstance(expected, dict):
        return saved.keys() == expected.keys() and all(
            _same_metadata(saved[key], value) for key, value in expected.items()
        )
    return saved == expected


def snapshot(learner: RecurrentLearner) -> dict:
    """Copy all tensors including optimizer moments and replay to break live aliases."""
    if type(learner.optimizer) is not torch.optim.Adam:
        raise ValueError("recurrent state version 1 requires Adam")
    for group in learner.optimizer.param_groups:
        validate_adam_settings(group, group["params"])
    return deepcopy({
        "state_version": _VERSION,
        "model_spec": learner.model_spec,
        "config": learner.config,
        "online_network_state": learner.online.state_dict(),
        "target_network_state": learner.target.state_dict(),
        "optimizer_state": learner.optimizer.state_dict(),
        "optimizer_bindings": _bindings(learner),
        "optimizer_steps": _active_steps(learner),
        "gradient_policy": learner.gradient_policy,
        "learner_counters": asdict(learner.counters),
        "sections": {
            **_coverage(learner),
            "schedules": {"status": "present", "state": asdict(learner.schedule)},
            "replay": {"status": "present", "size": len(learner.replay), "state": learner.replay.state_dict()},
            "sampler": {"status": "present", "state": learner.sampler.state_dict()},
        },
    })


def _check_tensor(value, expected, label):
    if (not isinstance(value, torch.Tensor) or value.shape != expected.shape
            or value.dtype != expected.dtype or not torch.isfinite(value).all()):
        raise ValueError(f"invalid {label} tensor, expected finite {expected.dtype} {tuple(expected.shape)}")


def _network(module, state, label):
    expected = module.state_dict()
    if expected.keys() != state.keys():
        raise ValueError(f"incompatible {label} keys")
    for name, template in expected.items():
        _check_tensor(state[name], template, f"{label}.{name}")
    module.load_state_dict(state)


def _adam(learner, state, updates):
    optimizer = learner.optimizer
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError("recurrent state version 1 requires Adam")
    groups = state["param_groups"]
    expected = optimizer.state_dict()["param_groups"]
    if len(groups) != len(expected):
        raise ValueError("incompatible Adam parameter groups")
    slots = state["state"]
    valid_keys = set()
    for saved, template, live in zip(groups, expected, optimizer.param_groups, strict=True):
        if not _same_metadata(saved, {**template, "lr": saved["lr"]}):
            raise ValueError("incompatible Adam parameter groups")
        validate_adam_settings(saved, live["params"])
        for key, param in zip(saved["params"], live["params"], strict=True):
            if not updates or (learner.gradient_policy == "active" and key not in slots):
                continue
            valid_keys.add(key)
            moments = slots[key]
            _check_tensor(moments["step"], torch.tensor(0., dtype=torch.float32), "Adam step")
            step = moments["step"].item()
            if (not step.is_integer() or not 1 <= step <= updates
                    or (learner.gradient_policy == "dense" and step != updates)):
                raise ValueError("Adam step disagrees with completed updates")
            for name in ("exp_avg", "exp_avg_sq"):
                _check_tensor(moments[name], param, f"Adam {name}")
            if (moments["exp_avg_sq"] < 0).any():
                raise ValueError("negative Adam second moment")
            if saved["amsgrad"]:
                maximum = moments["max_exp_avg_sq"]
                _check_tensor(maximum, param, "Adam max_exp_avg_sq")
                if (maximum < moments["exp_avg_sq"]).any():
                    raise ValueError("invalid Adam max_exp_avg_sq")
    if slots.keys() != valid_keys or (updates and not slots):
        raise ValueError("unexpected Adam state")
    optimizer.load_state_dict(state)


def _restore(learner, state):
    if type(state["state_version"]) is not int or state["state_version"] != _VERSION:
        raise ValueError("unsupported recurrent state_version")
    if (not _same_metadata(state["model_spec"], learner.model_spec)
            or not _same_metadata(state["config"], learner.config)):
        raise ValueError("incompatible recurrent model specification or configuration")
    if (state["optimizer_bindings"] != _bindings(learner)
            or state["gradient_policy"] != learner.gradient_policy):
        raise ValueError("incompatible Adam parameter bindings or gradient policy")
    sections = state["sections"]
    if any(sections[key] != value for key, value in _coverage(learner).items()):
        raise ValueError("incompatible optional section coverage")
    for name in ("replay", "sampler", "schedules"):
        if sections[name]["status"] != "present":
            raise ValueError(f"missing {name} state")

    counts = state["learner_counters"]
    if (counts.keys() != vars(Counters()).keys()
            or any(type(n) is not int or n < 0 for n in counts.values())):
        raise ValueError("invalid learner counters")
    learner.counters = counters = Counters(**counts)
    if (counters.real_agent_decisions < counters.collected_sequences
            or counters.sampled_valid_learning_positions + counters.burn_in_positions
            > counters.sampled_transitions):
        raise ValueError("inconsistent learner counters")
    schedule = learner.schedule
    saved = sections["schedules"]["state"]
    last = saved["last_update_at"]
    if (not _same_metadata(saved, {**asdict(schedule), "last_update_at": last})
            or type(last) is not int or not 0 <= last <= counters.collected_sequences):
        raise ValueError("invalid update schedule")
    if counters.optimizer_updates:
        opportunities = 1 + (last - schedule.learning_starts) // schedule.update_interval
        if not last or schedule.boundary(last) != last or counters.optimizer_updates > opportunities:
            raise ValueError("update schedule disagrees with completed updates")
    elif last:
        raise ValueError("unexpected schedule progress without updates")
    schedule.last_update_at = last
    _network(learner.online, state["online_network_state"], "online")
    _network(learner.target, state["target_network_state"], "target")
    _adam(learner, state["optimizer_state"], counters.optimizer_updates)
    if not _same_metadata(state["optimizer_steps"], _active_steps(learner)):
        raise ValueError("inconsistent Adam step history")
    replay_size = sections["replay"]["size"]
    if type(replay_size) is not int or not 0 <= replay_size <= counters.collected_sequences:
        raise ValueError("invalid checkpoint replay size")
    learner.replay.load_state_dict(sections["replay"]["state"])
    if len(learner.replay) != replay_size:
        raise ValueError("replay size mismatch")
    learner.replay.validate_history(counters)
    learner.sampler.load_state_dict(sections["sampler"]["state"])


def restore(learner: RecurrentLearner, state: dict) -> RecurrentLearner:
    """Validate into a fresh instance. Only return it after every section loads."""
    try:
        _restore(learner, deepcopy(state))
    except (KeyError, TypeError, AttributeError, RuntimeError, IndexError) as error:
        raise ValueError(f"missing or invalid recurrent checkpoint field: {error}") from error
    return learner
