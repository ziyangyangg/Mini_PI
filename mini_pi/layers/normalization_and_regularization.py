"""Implement feature normalization, time modulation, dropout and decoupled weight decay."""

from ..autodiff import np, value


def layer_norm(x, scale, bias, eps=1e-6):
    """Center each token over its final axis and scale by the inverse population standard
    deviation.
    """
    x = value(x)
    centered = x - x.mean(-1, True)
    return rms_norm(centered, scale, eps) + bias


def rms_norm(x, scale, eps=1e-6):
    """Rescale the last axis by its inverse root mean square without subtracting its mean."""
    x = value(x)
    return x * ((x * x).mean(-1, True) + eps) ** (-0.5) * scale


def adaptive_rms_norm(x, modulation, eps=1e-6):
    """Split one time-conditioned vector into relative scale, offset and residual gate for all K
    positions.
    """
    batch_size, chunk_length, width = x.shape
    if modulation.shape != (batch_size, 3 * width):
        raise ValueError("调制向量应含三组通道")
    # The three equal slices are scale adjustment, shift and residual multiplier in that order.
    modulators = value(modulation).reshape(batch_size, 1, 3 * width)
    return rms_norm(x, 1 + modulators[:, :, :width], eps) + modulators[
        :, :, width : 2 * width
    ], modulators[:, :, 2 * width :]


def dropout(x, probability, training, seed):
    """Apply inverted dropout from a reproducible Bernoulli mask during training only."""
    if not 0 <= probability < 1:
        raise ValueError("失活概率应在零到一之间，不含一")
    if not training or probability == 0:
        return x
    return x * (np.random.default_rng(seed).random(x.shape) >= probability) / (1 - probability)


def decay_weight(weight, rate, learning_rate):
    """Apply one multiplicative decay step independently of the loss gradient."""
    return weight * (1 - rate * learning_rate)
