"""Initialize parameters, project final-axis features and look up token vectors from scratch."""

from ..autodiff import Value, np, value


def initialize_weight(shape, seed):
    """Draw a trainable Xavier-normal array using the last two dimensions for fan-in and fan-out."""
    if not shape or min(shape) < 1:
        raise ValueError("参数维度必须为正")
    # Xavier standard deviation from fan-in and fan-out, using the two final axes.
    scale = (2 / sum(shape[-2:])) ** 0.5
    return Value(np.random.default_rng(seed).normal(0, scale, shape).astype("f"), True)


def linear(x, weight, bias=None):
    """Compute x times weight [input_width,output_width] and broadcast an optional output bias."""
    if len(weight.shape) != 2 or x.shape[-1] != weight.shape[0]:
        raise ValueError("线性层输入宽度不匹配")
    y = value(x) @ weight
    if bias is not None:
        if bias.shape != (y.shape[-1],):
            raise ValueError("偏置必须为一维")
        y = y + bias
    return y


def embedding(ids, table):
    """Gather rows of a trainable table after rejecting negative, fractional and out-of-range IDs."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= table.shape[0]):
        raise ValueError("非法的词表编号")
    return value(table)[ids]
