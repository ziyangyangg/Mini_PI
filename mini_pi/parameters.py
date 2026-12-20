"""Register trainable arrays under stable names shared by the optimizer and checkpoint format."""

from .autodiff import Value, np
from .layers.linear_and_embedding import initialize_weight
from .layers.multi_query_attention import AttentionWeights
from .layers.transformer_block import BlockWeights


class Parameters:
    """Own exactly one trainable Value per key so tied weights are updated only once."""

    def __init__(self, seed):
        """Create a local random generator and an initially empty name-to-parameter mapping."""
        self.rng = np.random.default_rng(seed)
        self.items = {}

    def param(self, key, *shape, fill=None, scale=1.0):
        """Allocate a unique trainable array from a constant fill or a scaled random
        initialization.
        """
        if key in self.items:
            raise ValueError("重复参数 " + key)
        if fill is None:
            w = initialize_weight(shape, self.rng.integers(2**32))
            w.data *= scale
        else:
            w = Value(np.broadcast_to(np.asarray(fill, dtype="f"), shape).copy(), True)
        self.items[key] = w
        return w

    def block(self, key, width, heads, head_dim, kind):
        """Create multi-query projections, normalization parameters and feed-forward weights for
        one block.
        """
        # p registers a tensor. Each of h query heads has d features and shares a single KV head.
        p, d, h = self.param, head_dim, heads
        # The query projection has H times as many columns as either shared key or value.
        att = AttentionWeights(
            p(key + ".q", width, h * d),
            p(key + ".k", width, d),
            p(key + ".v", width, d),
            p(key + ".o", h * d, width, scale=0.6),
        )

        def norms(name):
            """Allocate modality-specific normalization. The initial action residual gate is 0.1."""
            if kind == "vision":
                return p(name + ".scale", width, fill=1), p(name + ".bias", width, fill=0)
            # A small positive gate keeps the first gradient path through both residual branches
            # open.
            if kind == "action":
                return (
                    p(name + ".mod", width, width * 3, scale=0.15),
                    p(name + ".bias", width * 3, fill=[0.0] * (2 * width) + [0.1] * width),
                )
            return (p(name + ".scale", width, fill=1),)

        return BlockWeights(
            att,
            norms(key + ".att"),
            norms(key + ".ffn"),
            p(key + ".gate", width, 2 * width),
            p(key + ".up", width, 2 * width),
            p(key + ".down", width * 2, width, scale=0.5),
        )
