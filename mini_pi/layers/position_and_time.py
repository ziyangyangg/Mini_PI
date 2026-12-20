"""Encode token positions and scalar flow time for the language and action streams."""

from ..autodiff import concatenate, np, value


def token_positions(valid):
    """Number valid positions from zero while leaving padding at a masked placeholder position."""
    return np.where(valid, np.cumsum(valid, axis=1) - 1, 0)


def rotate_query_key(x, positions):
    """Rotate consecutive feature pairs by position-specific angles without changing their
    Euclidean norm.
    """
    batch_size, length, heads, head_dim = x.shape
    if head_dim % 2 or positions.shape != (batch_size, length):
        raise ValueError("旋转位置或通道不匹配")
    # Each adjacent pair of features gets one position-dependent rotation angle in radians.
    theta = (
        positions[:, :, None, None] * 10000.0 ** (-np.arange(0, head_dim, 2) / head_dim)
    ).astype("f")
    cosine, sine = np.cos(theta), np.sin(theta)
    x = value(x)
    even, odd = x[..., ::2], x[..., 1::2]
    return concatenate(
        [
            (even * cosine - odd * sine).reshape(batch_size, length, heads, head_dim // 2, 1),
            (odd * cosine + even * sine).reshape(batch_size, length, heads, head_dim // 2, 1),
        ],
        -1,
    ).reshape(batch_size, length, heads, head_dim)


def flow_time_features(time, width):
    """Encode one flow time per example with sine and cosine periods from 0.004 to 4."""
    if width % 2 or len(time.shape) != 1:
        raise ValueError("流时间应为一维且嵌入宽度为偶数")
    angle = (2 * np.pi * time[:, None] / np.geomspace(0.004, 4, width // 2)).astype("f")
    return np.concatenate((np.sin(angle), np.cos(angle)), axis=-1)
