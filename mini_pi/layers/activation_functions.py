"""Define elementwise nonlinearities and probability transforms with explicit backward rules."""

from ..autodiff import Value, np, value


def sigmoid(x):
    """Compute the logistic function using exp(-abs(x)) to avoid overflow on large inputs."""
    x = value(x)
    # The exponential argument is nonpositive on both branches of the sigmoid.
    exp_neg_abs = np.exp(-np.abs(x.data))
    probability = np.where(x.data >= 0, 1 / (1 + exp_neg_abs), exp_neg_abs / (1 + exp_neg_abs))
    return Value(probability, edges=((x, lambda g: g * probability * (1 - probability)),))


def silu(x):
    """Multiply the input by its own sigmoid, preserving both gradient paths."""
    return x * sigmoid(x)


def gelu(x):
    """Approximate GELU with a cubic inside tanh and differentiate that same approximation."""
    x = value(x)
    inputs = x.data
    tanh_term = np.tanh(0.7978845608 * (inputs + 0.044715 * inputs**3))
    # Differentiate the same cubic tanh approximation used by the forward pass.
    derivative = 0.5 * (
        1
        + tanh_term
        + inputs * (1 - tanh_term * tanh_term) * 0.7978845608 * (1 + 0.134145 * inputs * inputs)
    )
    return Value(0.5 * inputs * (1 + tanh_term), edges=((x, lambda g: g * derivative),))


def masked_softmax(scores, allowed):
    """Normalize over allowed keys only. A fully masked row has zero probability and zero
    gradient.
    """
    scores = value(scores)
    mask = np.asarray(allowed, dtype=bool)
    masked_scores = np.where(mask, scores.data, -np.inf)
    # Masked rows have maximum minus infinity. Use zero as their shift to avoid infinity minus
    # infinity.
    row_max = masked_scores.max(axis=-1, keepdims=True)
    exponentials = np.exp(masked_scores - np.where(np.isfinite(row_max), row_max, 0))
    # Every nonempty row contains a unit exponential. A denominator of one preserves empty rows.
    probabilities = exponentials / np.maximum(exponentials.sum(axis=-1, keepdims=True), 1)
    return Value(
        probabilities,
        edges=(
            (
                scores,
                lambda g: probabilities * (g - (probabilities * g).sum(axis=-1, keepdims=True)),
            ),
        ),
    )
