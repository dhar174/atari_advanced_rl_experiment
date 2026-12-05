"""Dimension rules shared by the visual encoder, SB3 wrapper, and config loader."""

DEFAULT_SB3_D_MODEL = 256
DEFAULT_FEATURES_DIM = 512
DEFAULT_FF_DIM = 512
DEFAULT_NUM_HEADS = 4
DEFAULT_RNN_HIDDEN_SIZE = 512


def sb3_width_settings(model: dict) -> dict:
    """Read declared width settings, including defaults for older configs."""
    return {
        "d_model": model.get("d_model", DEFAULT_SB3_D_MODEL),
        "features_dim": model.get("features_dim", DEFAULT_FEATURES_DIM),
        "num_heads": model.get("num_heads", DEFAULT_NUM_HEADS),
        "ff_dim": model.get("ff_dim", DEFAULT_FF_DIM),
        "rnn_hidden_size": model.get("rnn_hidden_size", DEFAULT_RNN_HIDDEN_SIZE),
        "use_rnn": model.get("use_rnn", False),
    }


def validate_model_widths(d_model, features_dim, num_heads, ff_dim, rnn_hidden_size, use_rnn) -> None:
    fields = dict(d_model=d_model, features_dim=features_dim, num_heads=num_heads, ff_dim=ff_dim)
    if use_rnn:
        fields["rnn_hidden_size"] = rnn_hidden_size
    for name, value in fields.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if d_model % num_heads:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")


def scale_group_count(channels: int) -> int:
    """Choose the largest valid group count within the existing four-group cap."""
    return next(groups for groups in range(min(4, channels), 0, -1) if channels % groups == 0)
