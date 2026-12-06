"""Reference visual stack from cells 8–10 of AtariCNN_EX.ipynb.

The notebook remains the source record for the active and dormant modes.
"""
import math
from numbers import Real

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .attention_diagnostics import (
    MAX_BYTES, batch_tokens, capture_state, check_layout, render_attention, suspend_attention_capture, weight_bytes,
)
from .config import normalize_rnn_type
from .coordinates import (
    DEFAULT_COORD_MODE, DEFAULT_COORD_NORMALIZE, DEFAULT_COORD_NUM_FREQ, describe_coordinate_encoding,
)
from .dropout import (
    DEFAULT_P_DROPOUT, DEFAULT_RESIDUAL_DROPOUT, DEFAULT_SPATIAL_DROPOUT,
    resolve_attention_dropout, resolve_coord_mlp_dropout, resolve_model_dropout,
)
from .init_profiles import DEFAULT_INIT_PROFILE, NEAR_IDENTITY_INIT_PROFILE, validate_init_profile
from .initialization import InitializationPlan, Rule, claim_attention, claim_embedding, tensor_statistics
from .model_widths import (
    DEFAULT_FEATURES_DIM, DEFAULT_FF_DIM, DEFAULT_NUM_HEADS, DEFAULT_RNN_HIDDEN_SIZE,
    DEFAULT_SB3_D_MODEL, scale_group_count, validate_model_widths,
)
from .operators import attention_annotation
from .preprocessing import ATARI_CHW, PixelEncoding, prepare_atari_pixels
from .se_capacity import (
    DEFAULT_SE_MODE, HISTORICAL_SE_MULTIPLIER, SE_STAGE_CHANNELS, positive_int, resolve_se_capacity,
)

_base_coord_cache = {}


def sinusoidal_frequency_bands(
    num_freq: int,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return the fixed CoordConv frequency schedule, in band order."""
    return torch.exp(torch.linspace(0, 4, num_freq, dtype=dtype, device=device))


class CoordConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        groups=1,
        mode=DEFAULT_COORD_MODE,
        num_freq=DEFAULT_COORD_NUM_FREQ,
        normalize=DEFAULT_COORD_NORMALIZE,
        *,
        coord_mlp_dropout=None,
    ):
        super().__init__()
        settings = describe_coordinate_encoding(mode, num_freq, normalize)
        coord_dropout = resolve_coord_mlp_dropout(mode, coord_mlp_dropout)
        self.position_channels = settings["position_channels"]

        self.conv = nn.Conv2d(
            in_channels + self.position_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
        )
        self.mode = mode
        self.normalize = normalize
        self.num_freq = num_freq
        if mode == "learnable":
            self.coord_mlp = nn.Sequential(
                nn.Linear(2, 64),
                nn.SiLU(),
                nn.LayerNorm(64),  # Added LayerNorm
                nn.Dropout(p=coord_dropout[0]),
                nn.Linear(64, 128),
                nn.SiLU(),
                nn.LayerNorm(128),  # Added LayerNorm
                nn.Dropout(p=coord_dropout[1]),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.LayerNorm(64),  # Added LayerNorm
                nn.Dropout(p=coord_dropout[2]),
                nn.Linear(64, 16),
            )
            self.residual_mlp = nn.Sequential(
                nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 16)
            )
            # Preserve the original learnable state dict. Forward uses L2 normalization.
            self.layer_norm = nn.LayerNorm(2) if normalize else None

        elif mode == "sinusoidal":
            self.freq_bands = nn.Parameter(sinusoidal_frequency_bands(num_freq), requires_grad=False)
        elif mode == "radial":
            self.scale = nn.Parameter(torch.tensor(1.0))

    def get_base_coords(self, x):
        # print(f"x.shape: {x.shape}")  # Optional, for debugging
        b, c, h, w = x.shape
        device = x.device
        dtype = x.dtype
        # Use (h, w, device, dtype) as the cache key (batch size can change)
        key = (h, w, device, dtype)
        if key not in _base_coord_cache:
            x_coords = torch.linspace(-1, 1, steps=w, device=device, dtype=dtype)
            y_coords = torch.linspace(-1, 1, steps=h, device=device, dtype=dtype)
            y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing="ij")
            # Detach to ensure these are not part of any computation graph
            _base_coord_cache[key] = (x_grid.detach(), y_grid.detach())
        else:
            x_grid, y_grid = _base_coord_cache[key]

        # Also always detach when pulling from cache, just in case
        x_grid = x_grid.detach()
        y_grid = y_grid.detach()

        # Now expand for batch
        coords = torch.stack(
            [
                x_grid.unsqueeze(0).expand(b, -1, -1),
                y_grid.unsqueeze(0).expand(b, -1, -1),
            ],
            dim=1,
        )  # (b, 2, h, w)
        return coords

    def encode_learnable(self, coords):
        b, _, h, w = coords.shape
        flat_coords = coords.permute(0, 2, 3, 1).reshape(-1, 2)
        encoded = self.coord_mlp(flat_coords)
        encoded = encoded + self.residual_mlp(encoded)
        return encoded.reshape(b, h, w, self.position_channels).permute(0, 3, 1, 2)

    def encode_sinusoidal(self, coords):
        encoded = []
        for freq in self.freq_bands:
            encoded.append(torch.sin(coords * freq * math.pi))
            encoded.append(torch.cos(coords * freq * math.pi))
        return torch.cat(encoded, dim=1)

    def encode_radial(self, coords):
        r = torch.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) * self.scale
        theta = torch.atan2(coords[:, 1], coords[:, 0])
        return torch.stack([r, theta], dim=1)

    def forward(self, x):
        coords = self.get_base_coords(x)

        if self.mode == "learnable":
            pos_encoding = self.encode_learnable(coords)
        elif self.mode == "sinusoidal":
            pos_encoding = self.encode_sinusoidal(coords)
        elif self.mode == "radial":
            pos_encoding = self.encode_radial(coords)
        else:  # linear
            pos_encoding = coords
        if self.normalize:
            # The default epsilon underflows to zero in float16 on a zero vector.
            eps = torch.finfo(torch.float16).tiny if pos_encoding.dtype == torch.float16 else 1e-12
            pos_encoding = F.normalize(pos_encoding, p=2, dim=1, eps=eps)

        x = torch.cat([x, pos_encoding], dim=1)
        return self.conv(x)


# -------------------------------------------------
# GatedConv
# -------------------------------------------------
class GatedConv2d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1
    ):
        super().__init__()
        self.feature_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups
        )
        self.gate_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups
        )

    def forward(self, x):
        features = self.feature_conv(x)
        gates = torch.sigmoid(self.gate_conv(x))
        return features * gates

class FiLMGatedConv2d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1
    ):
        super().__init__()
        # Main feature path (same as before)
        self.feature_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups
        )
        # FiLM parameters: scale and bias for each output channel
        self.film_gamma = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=stride
        )
        self.film_beta = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=stride
        )

    def forward(self, x):
        features = self.feature_conv(x)
        gamma = torch.sigmoid(self.film_gamma(x))
        beta = self.film_beta(x)
        # Feature-wise affine modulation
        return features * gamma + beta


class FiLMGatedDWConv2d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1
    ):
        super().__init__()
        # Depthwise conv (or grouped spatial conv)
        # If groups == in_channels, it's Depthwise.
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=groups)
        # Pointwise conv
        self.pw = nn.Conv2d(in_channels, out_channels, 1)
        # FiLM
        self.film_gamma = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        self.film_beta = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        feat = self.pw(self.dw(x))
        gamma = torch.sigmoid(self.film_gamma(x))
        beta = self.film_beta(x)
        return feat * gamma + beta


# -------------------------------------------------
# Squeeze-and-Excitation
# -------------------------------------------------
class SEBlock(nn.Module):
    """Recalibrate channels using a hidden width, divisor, or channel multiplier."""

    def __init__(self, channels, channel_multiplier=0.25, *,
                 reduction_ratio=None, hidden_channels=None):
        super().__init__()
        positive_int(channels, "channels")
        if (not isinstance(channel_multiplier, Real) or isinstance(channel_multiplier, bool)
                or not 0 < channel_multiplier < math.inf):
            raise ValueError("channel_multiplier must be finite and positive")
        if reduction_ratio is not None:
            positive_int(reduction_ratio, "reduction_ratio")
        if hidden_channels is not None:
            width = positive_int(hidden_channels, "hidden_channels")
        elif reduction_ratio is not None:
            width = max(1, channels // reduction_ratio)
        else:
            width = max(1, int(channels * channel_multiplier))
        self.fc1 = nn.Conv2d(channels, width, kernel_size=1)
        self.fc2 = nn.Conv2d(width, channels, kernel_size=1)

    def forward(self, x):
        # Squeeze: global avg pool
        y = F.adaptive_avg_pool2d(x, 1)        # (B, C, 1, 1)
        # Excite: Conv → activation → Conv → sigmoid
        y = F.silu(self.fc1(y))                # (B, C', 1, 1)
        y = torch.sigmoid(self.fc2(y))         # (B, C, 1, 1)
        # Scale: broadcast multiply
        return x * y


# -------------------------------------------------
# Residual Block (GatedConv + GroupNorm + SE)
# -------------------------------------------------
import math

class ResidualGatedBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        groups=1,
        channel_multiplier=HISTORICAL_SE_MULTIPLIER,
        max_groups_gn=4,   # Now you can tune this
        dropout_prob=DEFAULT_RESIDUAL_DROPOUT,
        *,
        se_hidden_channels=None,
    ):
        super().__init__()
        # Validate parameters
        assert in_channels % groups == 0, "in_channels must be divisible by groups"
        assert out_channels % groups == 0, "out_channels must be divisible by groups"

        # Dynamically choose num_groups for GroupNorm
        num_groups = math.gcd(out_channels, max_groups_gn)
        num_groups = max(1, min(num_groups, out_channels))


        self.gconv1 = FiLMGatedDWConv2d(
            in_channels, out_channels, stride=stride, padding=1, groups=groups
        )
        self.gn1 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.dropout = nn.Dropout2d(p=dropout_prob)

        self.gconv2 = FiLMGatedDWConv2d(
            out_channels, out_channels, stride=1, padding=1, groups=groups
        )
        self.gn2 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

        self.se = SEBlock(out_channels, channel_multiplier=channel_multiplier,
                          hidden_channels=se_hidden_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            )


    def forward(self, x):
        identity = x

        out = self.gconv1(x)
        out = self.gn1(out)
        out = F.silu(out)
        out = self.dropout(out)  # Channel-wise dropout here

        out = self.gconv2(out)
        out = self.gn2(out)
        out = self.se(out)

        identity = self.shortcut(identity)
        out += identity
        out = F.silu(out)
        return out


# -------------------------------------------------
# Simple Transformer-Style Attention Block
# -------------------------------------------------
class SimpleAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        ff_dim: int = 512,
        p_dropout: float = DEFAULT_P_DROPOUT,
        record_attention: bool = False,
        *,
        attention_dropout=None,
        attention_mlp_dropout=None,
    ):
        super().__init__()
        self.record_attention = record_attention
        attention, mlp = resolve_attention_dropout(p_dropout, attention_dropout, attention_mlp_dropout)

        # Use standard PyTorch MultiheadAttention instead of xformers
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=attention, batch_first=True)

        self.attention_maps: list[torch.Tensor] = []

        # ── feed-forward & norms ────────────────────────────────────────────
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(mlp),
            nn.Linear(ff_dim, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    # --------------------------------------------------------------------- #
    def forward(self, x, key_padding_mask=None, *, grid=None, batch_time=None, scale="standalone"):
        # Pre-norm transformer

        # --- 1. Attention Block ---
        x_norm = self.norm1(x)

        capture, legacy = capture_state(self)
        selected = capture.select(self, x_norm, grid, batch_time) if capture is not None else None
        legacy = legacy and weight_bytes(x_norm, self.mha.num_heads) <= MAX_BYTES
        # Keep the no-weights dispatch unless this forward is selected.
        need_weights = legacy or selected is not None
        averaged = not legacy and (selected is None or not selected[2])
        safe_mask = key_padding_mask
        fully_masked = None
        if (
            key_padding_mask is not None
            and key_padding_mask.ndim == x_norm.ndim - 1
            and (key_padding_mask.dtype == torch.bool or key_padding_mask.is_floating_point())
        ):
            blocked = key_padding_mask if key_padding_mask.dtype == torch.bool else key_padding_mask.isneginf()
            fully_masked = blocked.all(dim=-1)
            # Give softmax finite inputs on empty rows, then discard their
            # contributions. Masking only the result can leave NaN gradients.
            safe_mask = key_padding_mask.masked_fill(fully_masked.unsqueeze(-1), 0)
        with attention_annotation(scale, self.mha, x_norm, key_padding_mask, need_weights, averaged):
            attn_out, attn_weights = self.mha(
                x_norm, x_norm, x_norm, key_padding_mask=safe_mask,
                need_weights=need_weights, average_attn_weights=averaged,
            )
        if fully_masked is not None:
            # Zero after the output projection, which may have a nonzero bias.
            attn_out = attn_out.masked_fill(fully_masked[..., None, None], 0)

        if selected is not None:
            capture.retain(selected, attn_weights, grid, fully_masked=fully_masked)
        elif legacy:
            batch, tokens = batch_tokens(x_norm)
            shape = (batch, self.mha.num_heads, tokens, tokens)
            if x_norm.ndim == 2:
                check_layout(attn_weights, shape[1:])
                attn_weights = attn_weights.unsqueeze(0)
            else:
                check_layout(attn_weights, shape)
            stored = attn_weights.detach().to(device='cpu', copy=True)
            if fully_masked is not None:
                stored.masked_fill_(fully_masked.reshape(batch, 1, 1, 1).to(device='cpu'), 0)
            self.attention_maps.clear()
            self.attention_maps.append(stored)

        x = x + attn_out

        # --- 2. Feedforward Block ---
        x_norm = self.norm2(x)
        ff_out = self.ff(x_norm)
        x = x + ff_out

        return x


    # --------------------------------------------------------------------- #
    def pop_attention_maps(self) -> list[torch.Tensor]:
        """
        Return and clear the list of recorded attention maps.
        Each tensor has shape (B, num_heads, seq_len, seq_len).
        """
        maps = self.attention_maps
        self.attention_maps = []
        return maps

    # --------------------------------------------------------------------- #
    def visualize_attention(self, save_path: str | None = None):
        """Heat-map the most recent attention matrix (batch 0)."""
        if not self.attention_maps:
            print("No attention maps recorded.")
            return

        attn_map = self.attention_maps[-1][0]
        render_attention(attn_map, tuple(range(self.mha.num_heads)), save_path)



class MultiScaleAttentionBlock(nn.Module):
    def __init__(self, d_model=128, num_heads=4, ff_dim=512, p_dropout=DEFAULT_P_DROPOUT, *,
                 attention_dropout=None, attention_mlp_dropout=None):
        super().__init__()
        dropout = dict(attention_dropout=attention_dropout, attention_mlp_dropout=attention_mlp_dropout)
        # Attention for small-scale features
        self.attn_small = SimpleAttentionBlock(d_model, num_heads, ff_dim, p_dropout, **dropout)
        # Attention for medium-scale features
        self.attn_medium = SimpleAttentionBlock(d_model, num_heads, ff_dim, p_dropout, **dropout)
        # Attention for large-scale features
        self.attn_large = SimpleAttentionBlock(d_model, num_heads, ff_dim, p_dropout, **dropout)

        # Final linear layer to fuse the outputs from all three scales
        self.final_linear = nn.Linear(3 * d_model, d_model)

    def forward(self, small_feat, medium_feat, large_feat, *, grids=(None, None, None), batch_time=None):
        """
        Args:
            small_feat (torch.Tensor): Features from the smallest scale, shape (B, N_small, d_model)
            medium_feat (torch.Tensor): Features from the medium scale, shape (B, N_medium, d_model)
            large_feat (torch.Tensor): Features from the largest scale, shape (B, N_large, d_model)

        Returns:
            torch.Tensor: Fused output, shape (B, d_model)
        """
        # Apply attention to each scale
        small_out = self.attn_small(small_feat, grid=grids[0], batch_time=batch_time, scale="small")
        medium_out = self.attn_medium(medium_feat, grid=grids[1], batch_time=batch_time, scale="medium")
        large_out = self.attn_large(large_feat, grid=grids[2], batch_time=batch_time, scale="large")

        # Pool over the sequence dimension (N) to get a single vector per scale
        small_out = small_out.mean(dim=1)  # (B, d_model)
        medium_out = medium_out.mean(dim=1)  # (B, d_model)
        large_out = large_out.mean(dim=1)  # (B, d_model)

        # Concatenate outputs from all scales and fuse them
        fused = torch.cat([small_out, medium_out, large_out], dim=1)  # (B, 3 * d_model)
        fused = self.final_linear(fused)  # (B, d_model)

        return fused

def _sigmoid_gate(module: nn.Module) -> tuple[str, nn.Conv2d] | None:
    if isinstance(module, GatedConv2d):
        return "gate_conv", module.gate_conv
    if isinstance(module, (FiLMGatedConv2d, FiLMGatedDWConv2d)):
        return "film_gamma", module.film_gamma
    if isinstance(module, SEBlock):
        return "fc2", module.fc2
    return None


def initialize_vision(root: nn.Module, profile: str = DEFAULT_INIT_PROFILE) -> None:
    """Resolve each vision initialization role once, before touching weights."""
    near_identity = validate_init_profile(profile) == NEAR_IDENTITY_INIT_PROFILE
    gate_gain = 0.1 if near_identity else 1.0
    gate_bias = math.log(9) if near_identity else 0.0
    plan = InitializationPlan(root)
    modules = tuple(root.named_modules())

    def affine(module: nn.Module, owner: str, rule: Rule, *,
               value: float = 1.0, bias: float = 0.0, fallback: bool = False) -> None:
        if module.weight is not None:
            plan.claim(module.weight, f"{owner}.weight", rule, value, fallback=fallback)
        if module.bias is not None:
            plan.claim(module.bias, f"{owner}.bias", "constant", bias, fallback=fallback)

    for path, module in modules:
        gate = _sigmoid_gate(module)
        if gate is not None:
            name, layer = gate
            affine(layer, f"{path}.{name}", "xavier_normal", value=gate_gain, bias=gate_bias)
        if isinstance(module, (GatedConv2d, FiLMGatedConv2d)):
            affine(module.feature_conv, f"{path}.feature_conv", "kaiming")
        elif isinstance(module, FiLMGatedDWConv2d):
            affine(module.dw, f"{path}.dw", "kaiming")
            affine(module.pw, f"{path}.pw", "kaiming")
        elif isinstance(module, CoordConv2d):
            affine(module.conv, f"{path}.conv", "kaiming")
        elif isinstance(module, SEBlock):
            affine(module.fc1, f"{path}.fc1", "kaiming")
        if isinstance(module, (FiLMGatedConv2d, FiLMGatedDWConv2d)):
            affine(module.film_beta, f"{path}.film_beta", "xavier_normal", value=gate_gain)
        elif isinstance(module, nn.MultiheadAttention):
            # This includes Transformer encoder attention. The parent does not
            # claim any weights, and its FF/norm children use the fallbacks below.
            claim_attention(plan, path, module)
        elif isinstance(module, (nn.LSTM, nn.GRU)):
            for name, parameter in module.named_parameters(recurse=False):
                if name.startswith("weight_ih"):
                    plan.claim(parameter, f"{path}.{name}", "xavier_uniform")
                elif name.startswith("weight_hh"):
                    plan.claim(parameter, f"{path}.{name}", "orthogonal")
                elif name.startswith("bias"):
                    plan.claim(parameter, f"{path}.{name}", "constant", 0)
        elif isinstance(module, nn.Embedding):
            claim_embedding(plan, path, module)

    for path, module in modules:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            affine(module, path, "kaiming", fallback=True)
        elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
            affine(module, path, "constant", fallback=True)
    plan.apply()


class AtariCNN_Final(nn.Module):
    """
    Combines:
      - CoordConv
      - Residual blocks (GatedConv, GroupNorm, SE)
      - Multi-scale feature fusion
      - Self-Attention
      - Optional Recurrent Layer (LSTM/GRU) for partial observability
    """

    def __init__(
        self,
        n_input_channels=4,
        d_model=1024,
        num_heads=4,
        ff_dim=512,
        p_dropout=DEFAULT_P_DROPOUT,
        use_rnn=False,
        rnn_type="LSTM",  # could be GRU
        rnn_hidden_size=512,
        features_dim=512,
        learnable_init: bool = False,
        *,
        coord_mode=DEFAULT_COORD_MODE,
        coord_num_freq=DEFAULT_COORD_NUM_FREQ,
        coord_normalize=DEFAULT_COORD_NORMALIZE,
        se_mode=DEFAULT_SE_MODE,
        se_reduction_ratio=None,
        se_hidden_channels=None,
        init_profile=DEFAULT_INIT_PROFILE,
        spatial_dropout=DEFAULT_SPATIAL_DROPOUT,
        residual_dropout=DEFAULT_RESIDUAL_DROPOUT,
        attention_dropout=None,
        attention_mlp_dropout=None,
        coord_mlp_dropout=None,
    ):
        d_model, features_dim, num_heads, ff_dim, rnn_hidden_size = validate_model_widths(
            d_model, features_dim, num_heads, ff_dim, rnn_hidden_size, use_rnn,
        )
        rnn_type = normalize_rnn_type(rnn_type) if use_rnn else rnn_type
        super().__init__()
        dropout = resolve_model_dropout(dict(
            p_dropout=p_dropout, spatial_dropout=spatial_dropout, residual_dropout=residual_dropout,
            attention_dropout=attention_dropout, attention_mlp_dropout=attention_mlp_dropout,
            coord_mode=coord_mode, coord_mlp_dropout=coord_mlp_dropout,
        ))
        self.init_profile = validate_init_profile(init_profile)
        se_capacity = resolve_se_capacity(
            se_mode=se_mode, se_reduction_ratio=se_reduction_ratio,
            se_hidden_channels=se_hidden_channels,
        )
        hidden1, hidden2, hidden3 = (block["hidden_channels"] for block in se_capacity["blocks"])
        self.use_rnn = use_rnn
        self.rnn_type = rnn_type
        self.rnn_hidden_size = rnn_hidden_size
        initial_channels, block2_channels, block3_channels = SE_STAGE_CHANNELS
        # Initial CoordConv
        self.coord_conv = CoordConv2d(
            n_input_channels, initial_channels, kernel_size=8, stride=4, padding=0,
            mode=coord_mode, num_freq=coord_num_freq, normalize=coord_normalize,
            coord_mlp_dropout=dropout["coord_mlp_dropout"],
        )
        self.gn_initial = nn.GroupNorm(num_groups=4, num_channels=initial_channels)
        self.dropout2d = nn.Dropout2d(p=dropout["spatial_dropout"])
        # Residual blocks
        self.block1 = ResidualGatedBlock(
            initial_channels, initial_channels, stride=1, groups=1, max_groups_gn=4,
            dropout_prob=dropout["residual_dropout"], se_hidden_channels=hidden1,
        )
        self.block2 = ResidualGatedBlock(
            initial_channels, block2_channels, stride=2, groups=1, max_groups_gn=4,
            dropout_prob=dropout["residual_dropout"], se_hidden_channels=hidden2,
        )
        self.block3 = ResidualGatedBlock(
            block2_channels, block3_channels, stride=1, groups=1, max_groups_gn=4,
            dropout_prob=dropout["residual_dropout"], se_hidden_channels=hidden3,
        )
        num_groups = scale_group_count(d_model)
        self.gn_small  = nn.GroupNorm(num_groups, d_model)
        self.gn_medium = nn.GroupNorm(num_groups, d_model)
        self.gn_large  = nn.GroupNorm(num_groups, d_model)


        # Fuse multi-scale outputs
        self.proj_small  = nn.Conv2d(initial_channels, d_model, kernel_size=1)

        self.proj_medium = nn.Conv2d(block2_channels, d_model, kernel_size=1)

        self.proj_large  = nn.Conv2d(block3_channels, d_model, kernel_size=1)


        # Multi-scale Attention Block
        self.attention_block = MultiScaleAttentionBlock(
            d_model=d_model, num_heads=num_heads, ff_dim=ff_dim,
            attention_dropout=dropout["attention_dropout"],
            attention_mlp_dropout=dropout["attention_mlp_dropout"],
        )

        # Optional RNN
        if self.use_rnn:
            # For both LSTM and GRU, shape is (num_layers, 1, hidden_size)
            h0 = torch.zeros(1, 1, rnn_hidden_size)
            if learnable_init:
                self.h0 = nn.Parameter(h0)
                # Optionally: nn.init.orthogonal_(self.h0)  # not required
            else:
                self.register_buffer("h0", h0)

            if self.rnn_type == "LSTM":
                c0 = torch.zeros(1, 1, rnn_hidden_size)
                if learnable_init:
                    self.c0 = nn.Parameter(c0)
                    # Optionally: nn.init.orthogonal_(self.c0)
                else:
                      self.register_buffer("c0", c0)
            if self.rnn_type == "LSTM":

                self.rnn = nn.LSTM(
                    input_size=d_model, hidden_size=rnn_hidden_size, batch_first=True
                )


            else:
                self.rnn = nn.GRU(
                    input_size=d_model, hidden_size=rnn_hidden_size, batch_first=True
                )

            # Final fully connected to get a final feature dimension (e.g. 512)
            self.final_fc = nn.Linear(rnn_hidden_size, features_dim)
        else:
            # If no RNN, final fc from d_model to 512
            self.final_fc = nn.Linear(d_model, features_dim)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        initialize_vision(self, self.init_profile)

    def dropout_diagnostics(self) -> dict:
        """Report actual probabilities, checking each scale and residual stage."""
        def shared(name, probabilities):
            first, *rest = probabilities
            if any(p != first for p in rest):
                raise ValueError(f"{name} settings disagree across layers")
            return first

        attention = self.attention_block
        scales = (attention.attn_small, attention.attn_medium, attention.attn_large)
        return {
            "spatial_dropout": self.dropout2d.p,
            "residual_dropout": shared("residual_dropout", (
                block.dropout.p for block in (self.block1, self.block2, self.block3)
            )),
            "attention_dropout": shared("attention_dropout", (layer.mha.dropout for layer in scales)),
            "attention_mlp_dropout": shared("attention_mlp_dropout", (layer.ff[2].p for layer in scales)),
            "coord_mlp_dropout": (
                [layer.p for layer in self.coord_conv.coord_mlp if isinstance(layer, nn.Dropout)]
                if self.coord_conv.mode == "learnable" else None
            ),
        }

    def width_diagnostics(self) -> dict:
        """Report realized layer widths and GroupNorm choices without a forward pass."""
        attention = self.attention_block.attn_small
        return {
            "d_model": self.proj_small.out_channels,
            "features_dim": self.final_fc.out_features,
            "num_heads": attention.mha.num_heads,
            "ff_dim": attention.ff[0].out_features,
            "rnn_hidden_size": self.rnn.hidden_size if self.use_rnn else None,
            "group_norm": {
                name: {"channels": norm.num_channels, "groups": norm.num_groups}
                for name, norm in self.named_modules() if isinstance(norm, nn.GroupNorm)
            },
        }

    def initialization_diagnostics(self) -> dict:
        """Inspect the initial feedforward gates on a fixed, RNG-free image batch."""
        anchor = self.coord_conv.conv.weight
        grid = torch.arange(84 * 84, device=anchor.device).reshape(84, 84)
        pattern = torch.stack((torch.zeros_like(grid), grid / (84 * 84 - 1), grid % 2))
        channels = anchor.shape[1] - self.coord_conv.position_channels
        sample = pattern[:, None].expand(-1, channels, -1, -1).to(dtype=anchor.dtype).contiguous()
        gates = {}
        handles = []
        modules = tuple(self.named_modules())
        training_flags = [(module, module.training) for _, module in modules]

        def capture(name):
            def hook(_module, _inputs, output):
                sigmoid = output.detach().sigmoid()
                # Measure the gate as computed, but do not round the cutoffs
                # to its low-precision dtype before comparing.
                if sigmoid.dtype in (torch.float16, torch.bfloat16):
                    sigmoid = sigmoid.float()
                gates[name] = {
                    **tensor_statistics(sigmoid),
                    "saturation_fraction": ((sigmoid <= 0.01) | (sigmoid >= 0.99)).float().mean().item(),
                }
            return hook

        try:
            self.eval()
            for path, module in modules:
                gate = _sigmoid_gate(module)
                if gate is not None:
                    name, layer = gate
                    handles.append(layer.register_forward_hook(capture(f"{path}.{name}")))
            with torch.no_grad(), suspend_attention_capture():
                self(sample)
        finally:
            for handle in handles:
                handle.remove()
            for module, flag in training_flags:
                module.training = flag
        parameters = dict(self.named_parameters())
        representative = (
            "coord_conv.conv.weight", "block1.gconv1.film_gamma.weight",
            "block1.gconv1.film_beta.weight", "block1.se.fc2.weight",
            "attention_block.attn_small.mha.out_proj.weight",
        )
        return {
            "profile": self.init_profile,
            "input_batch": sample.shape[0],
            "gates": gates,
            "parameters": {name: tensor_statistics(parameters[name]) for name in representative},
        }

    def _resolve_recurrent_state(self, hidden, sequence):
        batch = sequence.shape[0]
        lstm = isinstance(self.rnn, nn.LSTM)
        if hidden is None:
            def expand(template):
                # Keep this differentiable for learnable initial state.
                template = template.to(device=sequence.device, dtype=sequence.dtype)
                return template.expand(-1, batch, -1).contiguous()

            h = expand(self.h0)
            return (h, expand(self.c0)) if lstm else h

        shape = (self.rnn.num_layers, batch, self.rnn.hidden_size)

        def validate(state, name):
            if not isinstance(state, torch.Tensor):
                raise ValueError(f"{name} state must be a tensor, got {type(state).__name__}")
            if state.shape != shape:
                raise ValueError(f"{name} state shape must be {shape}, got {tuple(state.shape)}")
            if state.device != sequence.device:
                raise ValueError(f"{name} state device must be {sequence.device}, got {state.device}")
            if state.dtype != sequence.dtype:
                # Autocast can lower the sequence precision without changing the
                # caller's state. Let the RNN backend handle promotion as before.
                device_type = sequence.device.type
                autocast = (
                    sequence.dtype in (torch.float16, torch.bfloat16)
                    and torch.is_autocast_enabled(device_type)
                    and sequence.dtype == torch.get_autocast_dtype(device_type)
                )
                if not autocast:
                    raise ValueError(f"{name} state dtype must be {sequence.dtype}, got {state.dtype}")
                if state.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise ValueError(
                        f"{name} state dtype with {sequence.dtype} autocast must be "
                        f"float16, bfloat16, or float32, got {state.dtype}"
                    )
            # Preserve the caller-owned state boundary across forward calls.
            return state.detach()

        if lstm:
            if not isinstance(hidden, tuple) or len(hidden) != 2:
                raise ValueError("LSTM state must be a two-tensor tuple (h, c)")
            h, c = hidden
            return validate(h, "LSTM h"), validate(c, "LSTM c")
        return validate(hidden, "GRU hidden")

    def forward(self, x, hidden=None):
        """Encode frame stacks, optionally returning caller-owned recurrent state.

        Feedforward input is (B, C, H, W) and returns (B, features_dim).
        Recurrent input is (B, T, C, H, W), with 4D treated as T=1.
        Recurrent output is (final_features, final_state). State is an (h, c)
        tuple for LSTM or a single h tensor for GRU, with each tensor shaped
        (layers, B, hidden_size). None starts from the fixed or learned
        templates. Supplied state is detached and no state is cached.
        """
        if self.use_rnn:
            if x.ndim == 4:
                x = x.unsqueeze(1)
            elif x.ndim != 5:
                raise ValueError(
                    f"Recurrent input must be 4D or 5D (B, [T,] C, H, W), got {tuple(x.shape)}"
                )
            B, T, C, H, W = x.shape
            if B == 0 or T == 0:
                raise ValueError(f"Recurrent input needs nonempty batch and time axes, got B={B}, T={T}")
            x = x.reshape(B * T, C, H, W)

        # --- CNN Feature Extraction ---
        x = self.coord_conv(x)  # (B*T, 32, H', W')
        x = self.gn_initial(x)
        x = F.silu(x)
        x = self.dropout2d(x)

        out1 = self.block1(x)  # (B*T, 32, H1, W1)
        out2 = self.block2(out1)  # (B*T, 64, H2, W2)
        out3 = self.block3(out2)  # (B*T, 64, H2, W2)

        # --- Multi-scale Fusion ---
        # --- Per-scale projection, no upsample, no concat ---
        # Each output: (B*T, d_model, H, W)
        small  = F.silu(self.gn_small(self.proj_small(out1)))
        medium = F.silu(self.gn_medium(self.proj_medium(out2)))
        large  = F.silu(self.gn_large(self.proj_large(out3)))

        # Flatten each for attention: (B*T, tokens, d_model)
        def flatten_feats(feat):
            BxT, d, H, W = feat.shape
            return feat.view(BxT, d, H*W).transpose(1, 2)

        small_feat  = flatten_feats(small)
        medium_feat = flatten_feats(medium)
        large_feat  = flatten_feats(large)

        # Pass through multi-scale attention block
        fused = self.attention_block(
            small_feat, medium_feat, large_feat,
            grids=(tuple(small.shape[-2:]), tuple(medium.shape[-2:]), tuple(large.shape[-2:])),
            batch_time=(B, T) if self.use_rnn else None,
        )  # (B*T, d_model)


        if self.use_rnn:
            sequence = fused.reshape(B, T, -1)
            out, final_state = self.rnn(sequence, self._resolve_recurrent_state(hidden, sequence))
            return self.final_fc(out[:, -1, :]), final_state
        return self.final_fc(fused)

class SB3AtariCNN_Final(BaseFeaturesExtractor):
    """
    Wrapper for AtariCNN_Final to make it compatible with Stable Baselines 3.
    Inherits from BaseFeaturesExtractor and utilizes AtariCNN_Final internally.
    """

    def __init__(
        self,
        observation_space,  # Required by SB3's BaseFeaturesExtractor
        features_dim=DEFAULT_FEATURES_DIM,
        d_model=DEFAULT_SB3_D_MODEL,
        num_heads=DEFAULT_NUM_HEADS,
        ff_dim=DEFAULT_FF_DIM,
        p_dropout=DEFAULT_P_DROPOUT,
        use_rnn=False,
        rnn_type="LSTM",
        rnn_hidden_size=DEFAULT_RNN_HIDDEN_SIZE,
        *,
        coord_mode=DEFAULT_COORD_MODE,
        coord_num_freq=DEFAULT_COORD_NUM_FREQ,
        coord_normalize=DEFAULT_COORD_NORMALIZE,
        se_mode=DEFAULT_SE_MODE,
        se_reduction_ratio=None,
        se_hidden_channels=None,
        init_profile=DEFAULT_INIT_PROFILE,
        spatial_dropout=DEFAULT_SPATIAL_DROPOUT,
        residual_dropout=DEFAULT_RESIDUAL_DROPOUT,
        attention_dropout=None,
        attention_mlp_dropout=None,
        coord_mlp_dropout=None,
    ):
        d_model, features_dim, num_heads, ff_dim, rnn_hidden_size = validate_model_widths(
            d_model, features_dim, num_heads, ff_dim, rnn_hidden_size, use_rnn,
        )

        super().__init__(observation_space, features_dim)

        # Extract the number of input channels from the observation space
        n_input_channels = observation_space.shape[0]  # Assuming shape is (C, H, W)
        # self.features_dim = 512  # This should match cnn's output features_dim
        # self._observation_space = observation_space
        # self._features_dim = features_dim
        # Initialize the original AtariCNN_Final model
        self.cnn = AtariCNN_Final(
            n_input_channels=n_input_channels,
            d_model=d_model,
            num_heads=num_heads,
            ff_dim=ff_dim,
            p_dropout=p_dropout,
            use_rnn=use_rnn,
            rnn_type=rnn_type,
            rnn_hidden_size=rnn_hidden_size,
            features_dim=features_dim,
            coord_mode=coord_mode,
            coord_num_freq=coord_num_freq,
            coord_normalize=coord_normalize,
            se_mode=se_mode,
            se_reduction_ratio=se_reduction_ratio,
            se_hidden_channels=se_hidden_channels,
            init_profile=init_profile,
            spatial_dropout=spatial_dropout,
            residual_dropout=residual_dropout,
            attention_dropout=attention_dropout,
            attention_mlp_dropout=attention_mlp_dropout,
            coord_mlp_dropout=coord_mlp_dropout,
        )
        # The standalone extractor sizes from either declared Box encoding.
        sizing_encoding: PixelEncoding
        if observation_space.dtype == np.uint8:
            sizing_encoding = "raw_uint8"
        elif (
            observation_space.dtype == np.float32
            and np.all(observation_space.low >= 0)
            and np.all(observation_space.high <= 1)
        ):
            sizing_encoding = "unit_float32"
        else:
            raise ValueError("extractor sizing requires uint8 pixels or a float32 Box bounded by [0, 1]")

        # Keep the sizing pass in the same initialization order as the DQN baseline.
        with torch.no_grad():
            sample = prepare_atari_pixels(
                observation_space.sample()[None],
                encoding=sizing_encoding,
                chw_shape=observation_space.shape,
            )
            n_flatten = self.cnn(sample.to(device=next(self.cnn.parameters()).device)).shape[1]
        # Ensure that RNN is disabled for DQN, as it's not supported
        # assert not use_rnn, "RNN is not supported for DQN. Set use_rnn=False."
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.SiLU())

        # Ensure features_dim matches the output of cnn

    @property
    def features_dim(self) -> int:
        """The number of features that the extractor outputs."""
        return self._features_dim

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the CNN feature extractor.

        Args:
            observations (torch.Tensor): SB3-prepared float32 pixels in [0, 1], in BCHW order.

        Returns:
            torch.Tensor: Extracted features with shape (batch_size, features_dim)
        """
        if observations.ndim != 4 or tuple(observations.shape[1:]) != ATARI_CHW:
            raise ValueError("expected batched CHW Atari stacks with shape [B, 4, 84, 84]")
        pixels = prepare_atari_pixels(observations, encoding="unit_float32")
        return self.linear(self.cnn(pixels))

    def extract_features(self, observations: torch.Tensor, hidden=None):
        """
        Extract features and propagate the RNN hidden state.
        Direct callers provide already-normalized float32 pixels in [0, 1].
        If no RNN is used, hidden can be ignored.
        """
        pixels = prepare_atari_pixels(
            observations, encoding="unit_float32", chw_shape=self._observation_space.shape,
        )
        out = self.cnn(pixels, hidden)
        if self.cnn.use_rnn:
            # out is (features, hidden)
            features, new_hidden = out
            features = self.linear(features)
            return features, new_hidden
        else:
            features = self.linear(out)
            return features
