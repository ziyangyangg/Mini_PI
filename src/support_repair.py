"""Audit a post-hoc constraint on the affine first-waypoint support using new problem families."""

from copy import deepcopy
from math import hypot
from random import Random

from .experiment_io import ROOT, digest, frozen, lines, read, save, table, write_lines


def constrain_first_law(weights, margin):
    """Project the two endpoint quantiles into the allowed interval without inspecting sampled
    answers.
    """
    if weights["setting"] != "C" or not 0 < margin < 0.25:
        raise ValueError("本修复用于连续反馈模型")
    modified = deepcopy(weights)
    for name, (mu, sigma) in weights["first"].items():
        lo, hi = (0.75 + margin) / 1.25, (1.25 - margin) / 1.25
        if name == "DOWN":
            lo, hi = -hi, -lo
        # mu is the center and sigma is the half-width of the affine uniform distribution.
        left, right = [min(hi, max(lo, x)) for x in (mu - sigma, mu + sigma)]
        modified["first"][name] = [(left + right) / 2, (right - left) / 2]
    return modified


def audit_problems(original, cfg, plan):
    """Sample new public problems while excluding all original training, validation and test
    families.
    """
    used = {row["group"] for row in original}
    rng = Random(plan["geometry_seed"])
    widths = rng.sample([i for i in range(8000, 12001) if i not in used], plan["groups"])
    for ix in widths:
        for j in range(cfg["budgets_per_group"]):
            p = ix / 10000
            yield dict(
                id=f"r{ix}-{j}",
                group=ix,
                split="audit",
                p=p,
                budget=2 + 2 * hypot(p, rng.uniform(0.9, 1.1)),
            )


def audit():
    """Compare the original and bounded reference model C with identical audit inputs and noise."""
    from .course_model import FittedPlanner
    from .experiment import generate_rows, load_model
    from .score_predictions import aggregate, contrast, distribution, evaluate_rows

    cfg, original, version = frozen()
    plan = read(ROOT / "configs/repair_plan.json")
    cfg["sampling_seed"] = plan["sampling_seed"]
    manifest = ROOT / "data/repair_manifest.jsonl"
    write_lines(manifest, audit_problems(original, cfg, plan))
    tasks = lines(manifest)
    audit_version = ".".join((version, digest(ROOT / "configs/repair_plan.json"), digest(manifest)))
    comparisons, summary, stats = {}, [], {}
    for name in ("original", "bounded"):
        rows = []
        for seed in cfg["train_seeds"]:
            model, sha = load_model(cfg, version, "C", seed)
            if name == "bounded":
                weights = constrain_first_law(model.policy.weights, plan["margin"])
                dest = ROOT / f"weights/bounded_{seed}.json"
                save(dest, dict(model=weights, source=sha, freeze=audit_version, seed=seed))
                model, sha = FittedPlanner(read(dest)["model"], cfg), digest(dest)
            filename = f"audit_{name}_{seed}.jsonl"
            raw = ROOT / "outputs" / filename
            write_lines(raw, generate_rows(model, sha, audit_version, tasks, cfg, "audit", seed))
            scored = list(
                evaluate_rows(tasks, cfg, "audit", "C", seed, audit_version, sha, lines(raw))
            )
            write_lines(ROOT / "results" / filename, scored)
            rows.extend(scored)
        comparisons[name] = rows
        summary.append(aggregate(rows, name))
        stats[name] = distribution(rows)
    stats["paired"] = contrast(comparisons["original"], comparisons["bounded"])
    table(ROOT / "results/repair.csv", summary)
    save(ROOT / "results/repair.json", stats)
    print("新题独立复核", [(r["subset"], r["joint_n"], r["n"]) for r in summary])
