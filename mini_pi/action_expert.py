"""Predict a continuous velocity field with a time-conditioned Transformer over noisy action
chunks.
"""

from dataclasses import dataclass

from .autodiff import np
from .layers.activation_functions import silu
from .layers.attention_mask import ACTION_READ, segment_mask
from .layers.linear_and_embedding import linear
from .layers.normalization_and_regularization import adaptive_rms_norm
from .layers.position_and_time import flow_time_features, token_positions
from .layers.transformer_block import transformer_block
from .mini_pi_config import MiniPiConfig
from .tensor_contracts import Tensor


@dataclass(frozen=True)
class Suffix:
    """Store hidden action vectors [B,K,D] and a shared flow-time embedding [B,D] for each
    example.
    """

    hidden: Tensor  # [B,K,D] Projected noisy action chunk.
    time_condition: Tensor  # [B,D] Encoded interpolation time shared by all K actions.


@dataclass
class ActionExpert:
    """Let every action position read the full noisy chunk and the matching layer of the
    observation prefix.
    """

    config: MiniPiConfig  # Expert width, motor count and attention layout.

    def build(self, parameters):
        """Allocate action, time and output projections plus one modulated block per language
        layer.
        """
        config, allocate = self.config, parameters.param
        width = config.expert_width
        self.action = allocate("expert.input", config.action_dim, width)
        self.time1 = allocate("expert.time1", width, width)
        self.time2 = allocate("expert.time2", width, width)
        self.blocks = [
            parameters.block(f"expert.{i}", width, config.query_heads, config.head_dim, "action")
            for i in range(config.layers)
        ]
        self.mod = allocate("expert.out_mod", width, 3 * width, scale=0.15)
        self.out = allocate("expert.out", width, config.action_dim, scale=0.3)

    def embed_suffix(self, noisy_actions, time):
        """Project [B,K,A] noisy actions into expert width and encode one scalar flow time per
        batch item.
        """
        # One flow time conditions every row of the chunk, regardless of the physical control
        # rate.
        cond = flow_time_features(time, self.config.expert_width)
        cond = silu(linear(silu(linear(cond, self.time1)), self.time2))
        return Suffix(linear(noisy_actions, self.action), cond)

    def velocity(self, cache, suffix, mask, control_valid):
        """Return velocity [B,K,A] with disabled control channels zeroed. The prefix is read-only."""
        if mask != ACTION_READ:
            raise ValueError("连续段权限错误")
        hidden, conditioning = suffix.hidden, suffix.time_condition
        valid = np.ones(hidden.shape[:2], bool)
        # Start each action sequence after the visible prefix, skipping padding in shorter
        # examples.
        positions = token_positions(valid) + cache.valid.sum(axis=1, keepdims=True)
        allowed = segment_mask(mask, valid, cache.valid)
        # Each expert block reads keys and values from the corresponding language depth.
        for block, kv in zip(self.blocks, cache.layers):
            hidden, _ = transformer_block(hidden, positions, allowed, block, kv, conditioning)
        hidden, _ = adaptive_rms_norm(hidden, linear(conditioning, self.mod))
        return linear(hidden, self.out) * control_valid[:, None, :]
