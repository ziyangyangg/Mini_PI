"""Fit the small reference model's linear maps with a standard-library ridge solver."""

from mini_pi.route_dynamics import Row


def fit_linear(samples: list[tuple[Row, float]], penalty: float = 1e-8) -> Row:
    """Solve the regularized normal equations for the supplied feature rows and target values."""
    width = len(samples[0][0])
    # Accumulate [X.T X | X.T y] before adding the ridge term to the diagonal.
    matrix = [[0.0] * (width + 1) for _ in range(width)]
    for features, target in samples:
        for i, xi in enumerate(features):
            for j, xj in enumerate((*features, target)):
                matrix[i][j] += xi * xj
    for i in range(width):
        matrix[i][i] += penalty
    for i in range(width):
        pivot = max((abs(matrix[j][i]), j) for j in range(i, width))[1]
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        if abs(scale) < 1e-14:
            raise ValueError("正规方程奇异")
        matrix[i] = [v / scale for v in matrix[i]]
        for j in range(width):
            if i != j:
                factor = matrix[j][i]
                matrix[j] = [a - factor * b for a, b in zip(matrix[j], matrix[i])]
    return tuple(line[-1] for line in matrix)
