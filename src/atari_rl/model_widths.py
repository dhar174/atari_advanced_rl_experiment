"""Dimension rules shared by the visual encoder, SB3 wrapper, and config loader."""

from numbers import Integral

DEFAULT_SB3_D_MODEL = 256
DEFAULT_FEATURES_DIM = 512
DEFAULT_FF_DIM = 512
DEFAULT_NUM_HEADS = 4
DEFAULT_RNN_HIDDEN_SIZE = 512

_SB3_WIDTH_DEFAULTS = {
    "d_model": DEFAULT_SB3_D_MODEL,
    "features_dim": DEFAULT_FEATURES_DIM,
    "num_heads": DEFAULT_NUM_HEADS,
    "ff_dim": DEFAULT_FF_DIM,
    "rnn_hidden_size": DEFAULT_RNN_HIDDEN_SIZE,
}
MODEL_WIDTH_KEYS = frozenset(_SB3_WIDTH_DEFAULTS)


def _builtin_int(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else value


def sb3_width_settings(model: dict) -> dict:
    """Read declared width settings, including defaults for older configs."""
    widths = {key: _builtin_int(model.get(key, default)) for key, default in _SB3_WIDTH_DEFAULTS.items()}
    return dict(widths, use_rnn=model.get("use_rnn", False))


def validate_model_widths(d_model, features_dim, num_heads, ff_dim, rnn_hidden_size, use_rnn) -> tuple:
    """Validate and normalize the active dimensions to built-in integers."""
    fields = dict(d_model=d_model, features_dim=features_dim, num_heads=num_heads, ff_dim=ff_dim)
    if use_rnn:
        fields["rnn_hidden_size"] = rnn_hidden_size
    for name, value in fields.items():
        fields[name] = _builtin_int(value)
        if type(fields[name]) is not int or fields[name] < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if fields["d_model"] % fields["num_heads"]:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
    return (
        fields["d_model"], fields["features_dim"], fields["num_heads"], fields["ff_dim"],
        fields.get("rnn_hidden_size", rnn_hidden_size),
    )


def scale_group_count(channels: int) -> int:
    """Choose the largest valid group count within the existing four-group cap."""
    return next(groups for groups in range(min(4, channels), 0, -1) if channels % groups == 0)
