"""Prepare demonstrations independently of model inference after fixing the source-family split."""

from math import hypot
from random import Random

from .route_task import Problem


def reference(problem: Problem, sign: int, height: float) -> dict:
    """Label a sampled direction and height with skills, coordinates, results, stop flags and
    total length.
    """
    y = sign * height
    length = 2 + 2 * hypot(problem.p, y)
    ops = ["UP" if sign > 0 else "DOWN"]
    # Equality belongs to WITHIN. Adding the central checkpoint leaves total length unchanged.
    ops += ["WITHIN"] if length <= problem.budget else ["OVER", "EXIT"]
    steps = [
        dict(op=op, y=y, result=[y, height], stop=(i == len(ops) - 1)) for i, op in enumerate(ops)
    ]
    return dict(steps=steps, answer=length)


def split_manifest(cfg: dict) -> list:
    """Split by spacing p before sampling budgets and keep the hidden height threshold out of the
    prompt.
    """
    rng = Random(cfg["geometry_seed"])
    n = sum(cfg[part + "_groups"] for part in ("train", "validation", "test"))
    widths = iter(rng.sample(range(8000, 12001), n))
    rows = []
    for part in ("train", "validation", "test"):
        for _ in range(cfg[part + "_groups"]):
            ix = next(widths)
            p = ix / 10000
            for j in range(cfg["budgets_per_group"]):
                q = rng.uniform(0.9, 1.1)
                rows.append(
                    dict(id=f"g{ix}-{j}", group=ix, split=part, p=p, budget=2 + 2 * hypot(p, q))
                )
    return rows


def demonstrations(manifest: list, cfg: dict, seed: int) -> list:
    """Generate balanced directions and independent uniform heights for training problems only."""
    rng = Random(seed)
    data = []
    for task in manifest:
        if task["split"] != "train":
            continue
        problem = Problem(task["p"], task["budget"])
        for j in range(cfg["demos_per_problem"]):
            label = reference(problem, 1 if j % 2 == 0 else -1, rng.uniform(0.75, 1.25))
            data.append(dict(id=task["id"], trace=j, **label))
    return data
