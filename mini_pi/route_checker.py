"""Independently check route structure, segment collisions, budget rules and the final length."""

from __future__ import annotations

X_COORD = {"UP": -1, "DOWN": -1, "WITHIN": 1, "OVER": 0, "EXIT": 1}


def hits_box(a, b):
    """Test a closed line segment against the closed obstacle, counting boundary contact as a
    collision.
    """
    # Intersect the segment parameter interval [0,1] with each closed coordinate slab.
    lo, hi = 0.0, 1.0
    for start, end in zip(a, b):
        if start == end:
            if abs(start) > 0.5:
                return False
        else:
            left, right = sorted(((-0.5 - start) / (end - start), (0.5 - start) / (end - start)))
            lo, hi = max(lo, left), min(hi, right)
            if lo > hi:
                return False
    return True


def number(value, discrete=False):
    """Accept finite numeric values or require exact integers for discrete route codes."""
    kinds = (int,) if discrete else (int, float)
    return type(value) in kinds and -1000000 <= value <= 1000000


def failed(reason):
    """Create a failed attempt with a reason and unavailable measurements for the aggregate
    denominator.
    """
    return dict(
        parsed=False,
        answer_ok=False,
        chain_ok=False,
        joint=False,
        first_error=reason,
        error=None,
        budget_ok=None,
        direction="NA",
        target="NA",
        height=None,
        gap=None,
        length=None,
        steps=0,
        collision=None,
    )


def check_route(p, b, prediction, *, discrete=False, coordinate_tol=0.01, length_tol=0.01, limit=4):
    """Reconstruct the actual polyline and check its length separately from branching and
    termination.
    """
    if not number(p) or not 0.8 <= p <= 1.2 or not number(b) or b <= 2:
        return failed("question")
    if type(prediction) is not dict or set(prediction) != {"steps", "answer"}:
        return failed("fields")
    steps = prediction["steps"]
    if type(steps) is not list or not steps or len(steps) > limit:
        return failed("empty_or_limit")
    if not number(prediction["answer"], discrete):
        return failed("answer_format")
    # One grid step is 0.005 route units. Decode exactly once before computing Euclidean
    # distances.
    scale = 200 if discrete else 1
    path = [(-1 - p, 0.0)]
    for step in steps:
        if type(step) is not dict or set(step) != {"op", "y", "result", "stop"}:
            return failed("step_fields")
        op, result = step["op"], step["result"]
        if type(op) is not str or op not in X_COORD or type(step["stop"]) is not bool:
            return failed("symbol")
        if (
            type(result) is not list
            or len(result) != 2
            or not all(number(v, discrete) for v in (step["y"], *result))
        ):
            return failed("coordinates")
        path.append((X_COORD[op], step["y"] / scale))
    path.append((1 + p, 0.0))
    length = sum(
        ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 for (x1, y1), (x2, y2) in zip(path, path[1:])
    )
    # Use the actual path length here, even when its budget branch is illegal.
    error = abs(prediction["answer"] / scale - length)
    answer_ok = error <= length_tol + 1e-12
    collisions = [hits_box(a, c) for a, c in zip(path, path[1:])]
    direction, first_height = steps[0]["op"], abs(path[1][1])
    first = None if direction in ("UP", "DOWN") else "direction"
    sign = 1 if direction == "UP" else -1
    # The first actual waypoint determines the budget class independently of the predicted answer.
    nominal = 2 + 2 * (p * p + first_height * first_height) ** 0.5
    target = "WITHIN" if nominal <= b else "OVER"
    expected = [direction, target] + (["EXIT"] if target == "OVER" else [])
    budget_ok = len(steps) >= 2 and steps[1]["op"] == target
    for i, step in enumerate(steps):
        y = path[i + 1][1]
        reported_y, height = (v / scale for v in step["result"])
        if i >= len(expected):
            first = first or "extra"
        elif step["op"] != expected[i]:
            first = first or ("budget" if i == 1 else "order")
        if collisions[i]:
            first = first or "collision"
        if not 0.75 <= sign * y <= 1.25:
            first = first or ("sign" if sign * y <= 0 else "range")
        if abs(y - path[1][1]) > coordinate_tol + 1e-12:
            first = first or "join"
        if (
            abs(reported_y - y) > coordinate_tol + 1e-12
            or abs(height - abs(y)) > coordinate_tol + 1e-12
        ):
            first = first or "readout"
        if step["stop"] != (i + 1 == len(expected)):
            first = first or ("early_stop" if step["stop"] else "missed_stop")
    if len(steps) != len(expected) or not steps[-1]["stop"] or path[-2][0] != 1:
        first = first or "incomplete"
    if collisions[-1]:
        first = first or "collision"
    valid = first is None
    return dict(
        parsed=True,
        answer_ok=answer_ok,
        chain_ok=valid,
        joint=valid and answer_ok,
        first_error=first or (None if answer_ok else "length"),
        error=error,
        budget_ok=budget_ok,
        direction=direction,
        target=target,
        height=first_height,
        gap=abs(first_height - max(0.0, ((b - 2) / 2) ** 2 - p * p) ** 0.5),
        length=length,
        steps=len(steps),
        collision=any(collisions),
    )
