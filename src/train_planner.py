"""Fit numerical route baselines on the training demonstrations for one seed and setting."""

from collections import Counter

from mini_pi.route_dynamics import SCALE, WITHIN

from .course_model import budget_input, dynamics_input, stop_input, terminal_input
from .ridge import fit_linear
from .route_task import GRID, NAMES


def fit_planner(tasks, demos, setting, cfg):
    """Estimate direction probabilities, action distributions and linear readouts from labeled
    examples.
    """
    if setting not in ("A", "B", "C") or cfg["grid_per_unit"] != GRID:
        raise ValueError("设置或离散协议不匹配")
    discrete = setting == "B"
    lookup = {task["id"]: task for task in tasks if task["split"] == "train"}
    codes = {name: key for key, name in NAMES.items()}
    # Fit one first-waypoint distribution per sign, then pool continuations across both signs.
    groups = {"UP": [], "DOWN": []}
    budgets, follow, stops, terminal, channels = [], [], [], [], [[], []]
    for sample in demos:
        item = lookup[sample["id"]]
        spacing, budget = item["p"], item["budget"]
        last_y = height = 0.0
        for i, label in enumerate(sample["steps"]):
            op = codes[label["op"]]
            y = label["y"]
            # B encodes an integer grid coordinate. A and C use the continuous normalized
            # ordinate.
            action = round(y * GRID) if discrete else y / SCALE
            if i == 0:
                groups[label["op"]].append(action)
                first = op
            else:
                if i == 1:
                    x = budget_input(spacing, budget, first, height, setting != "A")
                    budgets.append((x, 1 if op == WITHIN else -1))
                follow.append(((1.0, last_y), action))
            features = dynamics_input(height, op, action / GRID if discrete else action)
            result = [round(value * GRID) if discrete else value for value in label["result"]]
            for head, target in zip(channels, result):
                head.append((features, target))
            stops.append((stop_input(op), 1 if label["stop"] else -1))
            last_y, height = (v / GRID if discrete else v for v in result)
        terminal.append(
            (
                terminal_input(spacing, height),
                round(sample["answer"] * GRID) if discrete else sample["answer"],
            )
        )

    def solve(rows):
        """Fit a single regularized linear output using the configured ridge penalty."""
        return fit_linear(rows, cfg["ridge"])

    first_laws = {}
    for name, subset in groups.items():
        if discrete:
            first_laws[name] = dict(Counter(map(str, subset)))
        else:
            n = len(subset)
            quantiles = [
                ((1.0, (2 * i + 1) / n - 1), value) for i, value in enumerate(sorted(subset))
            ]
            mu, sigma = solve(quantiles)
            first_laws[name] = [mu, max(0.0, sigma)]
    return dict(
        setting=setting,
        up=len(groups["UP"]) / len(demos),
        first=first_laws,
        follow=solve(follow),
        transition=[solve(head) for head in channels],
        budget=solve(budgets),
        stop=solve(stops),
        terminal=solve(terminal),
    )


def parameter_count(weights):
    """Count scalar values in the fitted baseline representation for the cost comparison."""
    return (
        1
        + sum(len(values) for values in weights["first"].values())
        + sum(len(weights[k]) for k in ("follow", "budget", "stop", "terminal"))
        + sum(map(len, weights["transition"]))
    )
