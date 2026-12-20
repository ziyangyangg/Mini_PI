"""Audit persisted route predictions with a separate length calculation and branch-threshold
formula.
"""

import csv
from math import hypot, sqrt
from statistics import mean

from src.experiment_io import ROOT, digest, frozen, lines, save


def require(condition, note):
    """Raise an explicit assertion error that remains active under interpreter optimization."""
    if not condition:
        raise AssertionError(note)


def alternative(task, prediction, discrete):
    """Verify a well-formed prediction by inverting the budget threshold and summing segment
    lengths.
    """
    steps = prediction["steps"]
    skills = [s["op"] for s in steps]
    unit = 200 if discrete else 1
    ordinates = [s["y"] / unit for s in steps]
    spacing, budget = task["p"], task["budget"]
    sign = 1 if skills[0] == "UP" else -1
    route = ["UP" if sign > 0 else "DOWN"]
    # Invert the nominal path cost to obtain the largest height allowed by the public budget.
    threshold = sqrt(((budget - 2) / 2) ** 2 - spacing * spacing)
    route.extend(["OVER", "EXIT"] if abs(ordinates[0]) > threshold else ["WITHIN"])
    valid = skills == route and [s["stop"] for s in steps] == [False] * (len(route) - 1) + [True]
    for y, s in zip(ordinates, steps):
        r, h = [v / unit for v in s["result"]]
        valid &= (
            0.75 <= y * sign <= 1.25
            and max(abs(y - ordinates[0]), abs(r - y), abs(h - abs(y))) <= 0.01 + 1e-12
        )
    cost = hypot(spacing, ordinates[0]) + hypot(spacing, ordinates[-1])
    cost += sum(
        hypot(2 if op == "WITHIN" else 1, y - x)
        for op, x, y in zip(skills[1:], ordinates, ordinates[1:])
    )
    error = abs(cost - prediction["answer"] / unit)
    return bool(valid), error


def reference_ceiling(tasks):
    """Average the best height-blind budget accuracy under the specified uniform reference
    distribution.
    """
    # Under a uniform height law, this fraction of the interval satisfies the budget.
    rho = [
        (sqrt(((t["budget"] - 2) / 2) ** 2 - t["p"] ** 2) - 0.75) / 0.5
        for t in tasks
        if t["split"] == "test"
    ]
    return dict(
        blind_bayes=mean(max(x, 1 - x) for x in rho), squared_gap=mean(4 * x * (1 - x) for x in rho)
    )


def verify():
    """Reconcile saved predictions and scores and report the independent checks for the reference
    experiment.
    """
    cfg, tasks, freeze = frozen()
    repair = ROOT / "data/repair_manifest.jsonl"
    lookup = {t["id"]: t for t in tasks + lines(repair)}
    check = reference_ceiling(tasks)
    count, files = 0, 0
    for split, groups in (
        ("test", "ABC"),
        ("validation", "ABC"),
        ("audit", ("original", "bounded")),
    ):
        source = "repair" if split == "audit" else "summary"
        with (ROOT / f"results/{source}.csv").open(encoding="utf8") as f:
            summary = list(csv.DictReader(f))
        for name in groups:
            scores = []
            for seed in cfg["train_seeds"]:
                filename = f"{split}_{name}_{seed}.jsonl"
                raw, marks = [lines(ROOT / folder / filename) for folder in ("outputs", "results")]
                tag = "C" if name == "original" else name
                sha = digest(ROOT / f"weights/{tag}_{seed}.json")
                expected = {
                    (t["id"], j)
                    for t in lookup.values()
                    if t["split"] == split
                    for j in range(cfg["draws_per_problem"])
                }
                version = (
                    freeze
                    if split != "audit"
                    else ".".join(
                        (freeze, digest(ROOT / "configs/repair_plan.json"), digest(repair))
                    )
                )
                require(len(raw) == len(marks) == len(expected), filename)
                for record, mark in zip(raw, marks):
                    expected.remove((record["id"], record["draw"]))
                    require(record["weights"] == sha and record["freeze"] == version, filename)
                    require(
                        all(
                            record[k] == mark[k]
                            for k in ("id", "draw", "seed", "split", "training", "setting")
                        ),
                        filename,
                    )
                    task = lookup[record["id"]]
                    valid, err = alternative(task, record["prediction"], name == "B")
                    require(
                        mark["parsed"]
                        and mark["chain_ok"] == valid
                        and abs(mark["error"] - err) < 1e-11,
                        filename,
                    )
                    require(
                        mark["answer_ok"] == (err <= 0.01 + 1e-12)
                        and mark["joint"] == (valid and mark["answer_ok"]),
                        filename,
                    )
                    require(
                        record["calls"]
                        == (0 if name == "B" else 10 * len(record["prediction"]["steps"])),
                        filename,
                    )
                    scores.append(mark)
                count += len(marks)
                files += 1
            row = next(
                r
                for r in summary
                if r["split"] == split
                and (
                    r["subset"] == name
                    if split == "audit"
                    else r["subset"] == "all" and r["setting"] == name
                )
            )
            require(
                len(scores) == int(row["n"])
                and sum(s["joint"] for s in scores) == int(row["joint_n"]),
                name,
            )
            require(abs(mean(s["error"] for s in scores) - float(row["mae"])) < 1e-12, name)
    check.update(files=files, independently_checked=count, disagreements=0)
    save(ROOT / "results/verification.json", check)
    print(check)


if __name__ == "__main__":
    verify()
