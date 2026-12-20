"""Compose a pre-normalized Transformer block from attention and gated feed-forward sublayers."""

from dataclasses import dataclass

from .activation_functions import gelu
from .linear_and_embedding import linear
from .multi_query_attention import AttentionWeights, attend, project_qkv
from .normalization_and_regularization import adaptive_rms_norm, layer_norm, rms_norm


@dataclass(frozen=True)
class BlockWeights:
    """Keep attention projections, two normalization parameter groups and the gate, up and down
    matrices.
    """

    attention: AttentionWeights  # Multi-query projection matrices.
    before_attention: tuple  # Normalization parameters before the attention residual.
    before_ffn: tuple  # Separate normalization parameters before the feed-forward residual.
    gate: object  # Projection that drives the GELU gate.
    up: object  # Parallel projection into the expanded channel space.
    down: object  # Projection from expanded channels back to model width.


def gated_feed_forward(x, weights):
    """Gate the expanded features with a parallel nonlinear projection, then return to the input
    width.
    """
    return linear(gelu(linear(x, weights.gate)) * linear(x, weights.up), weights.down)


def normalized(x, params, time):
    """Select LayerNorm, RMSNorm or time-conditioned RMSNorm and return its residual multiplier."""
    if time is not None:
        return adaptive_rms_norm(x, linear(time, *params))
    if len(params) == 2:
        return layer_norm(x, *params), 1.0
    return rms_norm(x, *params), 1.0


def transformer_block(x, positions, allowed, weights, prefix=None, time_condition=None):
    """Read the matching prefix layer, apply two residual updates and return the current segment
    KV pair.
    """
    projections = weights.attention
    # The key projection has width d because all H query heads share a single key.
    heads = projections.query.shape[-1] // projections.key.shape[-1]
    normalized_input, gate = normalized(x, weights.before_attention, time_condition)
    queries, kv = project_qkv(normalized_input, positions, projections, heads)
    x = x + gate * attend(queries, kv, allowed, projections, prefix)
    # The second normalization sees the updated residual stream and uses independent weights.
    normalized_input, gate = normalized(x, weights.before_ffn, time_condition)
    return x + gate * gated_feed_forward(normalized_input, weights), kv
