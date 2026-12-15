"""SB3 adapter, loaded only when requested through atari_rl.vision."""
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .coordinates import DEFAULT_COORD_MODE, DEFAULT_COORD_NORMALIZE, DEFAULT_COORD_NUM_FREQ
from .dropout import DEFAULT_P_DROPOUT, DEFAULT_RESIDUAL_DROPOUT, DEFAULT_SPATIAL_DROPOUT
from .init_profiles import DEFAULT_INIT_PROFILE
from .model_widths import (
    DEFAULT_FEATURES_DIM, DEFAULT_FF_DIM, DEFAULT_NUM_HEADS, DEFAULT_RNN_HIDDEN_SIZE,
    DEFAULT_SB3_D_MODEL, validate_model_widths,
)
from .preprocessing import ATARI_CHW, PixelEncoding, prepare_atari_pixels
from .se_capacity import DEFAULT_SE_MODE
from .vision import AtariVisualEncoder


class SB3AtariCNN_Final(BaseFeaturesExtractor):
    """Feedforward SB3 wrapper mapping prepared BCHW pixels to [B, features_dim]."""

    # Keep the original pickle path used by saved SB3 policies.
    __module__ = "atari_rl.vision"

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
        d_model, features_dim, num_heads, ff_dim, _ = validate_model_widths(
            d_model, features_dim, num_heads, ff_dim, rnn_hidden_size, use_rnn,
        )
        if use_rnn:
            raise ValueError(
                "SB3AtariCNN_Final is feedforward. Use atari_rl.models.StatefulAtariExtractor "
                "for recurrent features and caller-owned state."
            )

        super().__init__(observation_space, features_dim)

        self.cnn = AtariVisualEncoder(
            n_input_channels=observation_space.shape[0],
            d_model=d_model,
            num_heads=num_heads,
            ff_dim=ff_dim,
            p_dropout=p_dropout,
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
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.SiLU())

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

    def extract_features(self, observations: torch.Tensor, hidden=None) -> torch.Tensor:
        """Encode prepared BCHW or BTCHW pixels. The legacy hidden argument is ignored."""
        pixels = prepare_atari_pixels(
            observations, encoding="unit_float32", chw_shape=self._observation_space.shape,
        )
        return self.linear(self.cnn(pixels))
