"""Implement multi-query attention with shared keys and values and an optional same-layer prefix."""

from dataclasses import dataclass

from ..autodiff import concatenate, np
from ..tensor_contracts import LayerKV, Tensor
from .activation_functions import masked_softmax
from .linear_and_embedding import linear
from .position_and_time import rotate_query_key


@dataclass(frozen=True)
class AttentionWeights:
    """Group the query, key, value and merged-head output projection matrices."""

    query: Tensor  # [D,H*d] H query heads of width d.
    key: Tensor  # [D,d] One key projection shared by all heads.
    value: Tensor  # [D,d] One shared value projection.
    output: Tensor  # [H*d,D] Merge all query-head outputs back to model width.


def project_qkv(x, positions, weights, heads):
    """Project to queries [B,L,H,d] and shared keys and values [B,L,1,d], then rotate queries and
    keys.
    """
    batch_size, length, _ = x.shape
    head_dim = weights.key.shape[-1]
    # Query heads have distinct projections. The singleton key/value axis broadcasts across heads.
    queries = linear(x, weights.query).reshape(batch_size, length, heads, head_dim)
    keys = linear(x, weights.key).reshape(batch_size, length, 1, head_dim)
    values = linear(x, weights.value).reshape(batch_size, length, 1, head_dim)
    return rotate_query_key(queries, positions), LayerKV(rotate_query_key(keys, positions), values)


def attend(query, own, allowed, weights, prefix=None):
    """Attend to prefix and current keys with a scaled dot product and project the concatenated
    heads.
    """
    keys, values = own.key, own.value
    if prefix is not None:
        keys, values = concatenate((prefix.key, keys), 1), concatenate((prefix.value, values), 1)
    batch_size, query_length, head_count, head_dim = query.shape
    if allowed.shape != (batch_size, query_length, keys.shape[1]):
        raise ValueError("注意力权限与键长度不匹配")
    if not isinstance(allowed, np.ndarray):
        allowed = np.asarray(allowed.data).reshape(allowed.shape)
    # Scaled attention scores [B,H,Q,L] include cached prefix keys before local keys.
    scores = (query.swap(1, 2) @ keys.swap(1, 2).swap(-1, -2)) * (head_dim**-0.5)
    # A common [B,1,Q,L] mask applies to every query head.
    probabilities = masked_softmax(scores, allowed[:, None, :, :])
    mixed = (
        (probabilities @ values.swap(1, 2))
        .swap(1, 2)
        .reshape(batch_size, query_length, head_count * head_dim)
    )
    return linear(mixed, weights.output)
