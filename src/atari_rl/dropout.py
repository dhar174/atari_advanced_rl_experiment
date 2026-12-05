"""Resolve ordinary dropout roles without importing the model or Torch."""

from numbers import Complex, Real

from .coordinates import DEFAULT_COORD_MODE

DEFAULT_P_DROPOUT = 0.1
DEFAULT_SPATIAL_DROPOUT = 0.0
DEFAULT_RESIDUAL_DROPOUT = 0.1
DEFAULT_COORD_MLP_DROPOUT = (0.1, 0.2, 0.1)
DROPOUT_MODEL_KEYS = frozenset({
    "p_dropout", "spatial_dropout", "residual_dropout", "attention_dropout",
    "attention_mlp_dropout", "coord_mlp_dropout",
})


def _probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability in [0, 1], got {value!r}")
    return float(value)


def resolve_attention_dropout(p_dropout, attention_dropout, attention_mlp_dropout) -> tuple[float, float]:
    # The historical shorthand accepted scalar values convertible by PyTorch,
    # including boolean endpoints. Role-specific fields require real numbers.
    legacy = p_dropout
    try:
        if not (isinstance(legacy, Complex) and not isinstance(legacy, Real)) and 0 <= legacy <= 1:
            legacy = float(legacy)
    except (TypeError, ValueError, OverflowError, RuntimeError):
        pass
    legacy = _probability(legacy, "p_dropout")
    return (
        legacy if attention_dropout is None else _probability(attention_dropout, "attention_dropout"),
        legacy if attention_mlp_dropout is None else _probability(attention_mlp_dropout, "attention_mlp_dropout"),
    )


def resolve_coord_mlp_dropout(mode: str, values) -> list[float] | None:
    if mode != "learnable":
        if values is not None:
            raise ValueError("coord_mlp_dropout requires the learnable coordinate mode")
        return None
    if values is None:
        return list(DEFAULT_COORD_MLP_DROPOUT)
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("coord_mlp_dropout must contain three probabilities")
    return [_probability(value, f"coord_mlp_dropout[{i}]") for i, value in enumerate(values)]


def resolve_model_dropout(model: dict) -> dict:
    """Resolve all active dropout roles from native, SB3, or archived kwargs."""
    attention, mlp = resolve_attention_dropout(
        model.get("p_dropout", DEFAULT_P_DROPOUT),
        model.get("attention_dropout"),
        model.get("attention_mlp_dropout"),
    )
    return {
        "spatial_dropout": _probability(model.get("spatial_dropout", DEFAULT_SPATIAL_DROPOUT), "spatial_dropout"),
        "residual_dropout": _probability(model.get("residual_dropout", DEFAULT_RESIDUAL_DROPOUT), "residual_dropout"),
        "attention_dropout": attention,
        "attention_mlp_dropout": mlp,
        "coord_mlp_dropout": resolve_coord_mlp_dropout(
            model.get("coord_mode", DEFAULT_COORD_MODE), model.get("coord_mlp_dropout"),
        ),
    }
