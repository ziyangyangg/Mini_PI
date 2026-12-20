"""Rescore scheduled predictions independently of model loading and report paired comparisons."""

from __future__ import annotations

from collections import Counter, defaultdict
from random import Random
from statistics import mean

from mini_pi.route_checker import check_route, failed

from .experiment_io import (
    ROOT,
    digest,
    frozen,
    lines,
    save,
    schedule,
    table,
    write_lines,
)


def index_records(raw):
    """Index scheduled predictions and reject duplicates that could enable selective reporting."""
    indexed = {}
    for row in raw:
        key = (row["id"], row["draw"])
        if key in indexed:
            raise ValueError(f"重复预测 {key}")
        indexed[key] = row
    return indexed


def evaluate_rows(tasks, cfg, split, group, seed, version, sha, raw):
    """Join predictions onto the full schedule, reject mismatched versions and count absent rows
    as failures.
    """
    indexed = index_records(raw)
    for task, draw, noise_seed in schedule(tasks, cfg, split, seed):
        record = indexed.pop((task["id"], draw), None)
        if record is None:
            verdict, ns, calls = failed("missing"), None, None
        else:
            metadata = (
                record["freeze"],
                record["weights"],
                record["seed"],
                record["setting"],
                record["training"],
                record["split"],
            )
            if metadata != (version, sha, noise_seed, group, seed, split):
                raise ValueError("预测和版本、模型、模式或种子不匹配")
            verdict = check_route(
                task["p"],
                task["budget"],
                record["prediction"],
                discrete=group == "B",
                coordinate_tol=cfg["coordinate_tolerance"],
                length_tol=cfg["length_tolerance"],
                limit=cfg["limit"],
            )
            if record["exception"] is not None:
                verdict = failed("generation")
            ns, calls = record["elapsed_ns"], record["calls"]
            if type(ns) is not int or type(calls) is not int or min(ns, calls) < 0:
                raise ValueError("生成成本无效")
        yield dict(
            id=task["id"],
            family=task["group"],
            draw=draw,
            seed=noise_seed,
            setting=group,
            training=seed,
            split=split,
            elapsed_ns=ns,
            calls=calls,
            **verdict,
        )
    if indexed:
        raise ValueError("含计划外题目")


def average(seq):
    """Return the mean of available values or an explicit missing value for an empty subset."""
    return mean(seq) if seq else None


def aggregate(rows, segment):
    """Compute course success rates, measurable error counts and generation costs for one subset."""
    errors = [r["error"] for r in rows if r["error"] is not None]
    times = [r["elapsed_ns"] / 1e6 for r in rows if r["elapsed_ns"] is not None]
    budget = [r["budget_ok"] for r in rows if r["budget_ok"] is not None]
    # Rates include every scheduled attempt. Error and latency use their own observed sample
    # counts.
    rates = {
        key: sum(r[key] for r in rows) / len(rows)
        for key in ("parsed", "answer_ok", "chain_ok", "joint")
    }
    return dict(
        split=rows[0]["split"],
        setting=rows[0]["setting"],
        subset=segment,
        n=len(rows),
        families=len({r["family"] for r in rows}),
        problems=len({r["id"] for r in rows}),
        **rates,
        joint_n=sum(r["joint"] for r in rows),
        error_n=len(errors),
        mae=average(errors),
        cost_n=len(times),
        ms=average(times),
        calls=average([r["calls"] for r in rows if r["calls"] is not None]),
        budget_n=len(budget),
        budget_acc=average(budget),
        mean_steps=mean(r["steps"] for r in rows),
    )


def subset_rows(rows):
    """Break down outcomes by seed, direction, correct budget branch and distance to the decision
    boundary.
    """
    grouped = defaultdict(list)
    for r in rows:
        grouped["all"].append(r)
        grouped[f"train_{r['training']}"].append(r)
        grouped["sign_" + r["direction"]].append(r)
        grouped["budget_" + r["target"]].append(r)
        if r["gap"] is not None:
            g = r["gap"]
            grouped[
                "gap_le_0.02"
                if g <= 0.02
                else "gap_le_0.05_gt_0.02"
                if g <= 0.05
                else "gap_gt_0.05"
            ].append(r)
    return [aggregate(subset, name) for name, subset in grouped.items()]


def distribution(rows):
    """Measure direction balance, joint mode coverage and counts in five equal-width height bins."""
    groups, bins, valid_bins = defaultdict(set), [0] * 5, [0] * 5
    heights = []
    for record in rows:
        modes = groups[record["training"], record["id"]]
        height = record["height"]
        if record["joint"]:
            modes.add(record["direction"])
        if height is not None and 0.75 <= height <= 1.25:
            heights.append(height)
            # Clamp the right endpoint 1.25 into the fifth bin instead of creating an extra bin.
            bin_index = min(4, int((height - 0.75) * 10 + 1e-12))
            bins[bin_index] += 1
            valid_bins[bin_index] += int(record["joint"])
    n = len(rows)
    return dict(
        setting=rows[0]["setting"],
        split=rows[0]["split"],
        n=n,
        up=sum(record["direction"] == "UP" for record in rows),
        within_range=len(heights),
        mean_in_range=average(heights),
        bins=bins,
        joint_bins=valid_bins,
        both_legal=sum(len(modes) == 2 for modes in groups.values()),
        problem_seed_pairs=len(groups),
        error_counts=dict(Counter(record["first_error"] or "ok" for record in rows)),
    )


def contrast(a, c):
    """Bootstrap paired A-to-C differences by resampling whole problem families with replacement."""
    pairs = defaultdict(list)
    wins, losses, mismatch = 0, 0, 0
    if len(a) != len(c):
        raise ValueError("配对分母不同")
    for before, after in zip(a, c):
        if any(before[k] != after[k] for k in ("training", "id", "draw", "seed")):
            raise ValueError("配对索引不同")
        mismatch += int(any(before[k] != after[k] for k in ("direction", "height")))
        change = int(after["joint"]) - int(before["joint"])
        pairs[before["family"]].append(change)
        wins += int(change > 0)
        losses += int(change < 0)
    # Resample complete spacing families to preserve dependence among budgets and repeated draws.
    family_means = [mean(x) for x in pairs.values()]
    rng = Random(5317)
    bootstrap_means = sorted(
        sum(rng.choices(family_means, k=len(family_means))) / len(family_means) for _ in range(5000)
    )
    return dict(
        n=len(a),
        families=len(family_means),
        first_mismatch=mismatch,
        improved=wins,
        regressed=losses,
        difference=mean(family_means),
        conditional_percentiles=[bootstrap_means[124], bootstrap_means[4874]],
        bootstraps=5000,
        bootstrap_seed=5317,
        by_family=dict(zip(pairs, family_means)),
    )


def score():
    """Rebuild per-example scores, summary metrics, mode coverage and paired differences for the
    baseline.
    """
    cfg, tasks, version = frozen()
    summary, coverage, contrasts = [], [], {}
    for split in ("validation", "test"):
        results = {}
        for group in cfg["comparisons"]:
            rows = []
            for seed in cfg["train_seeds"]:
                sha = digest(ROOT / f"weights/{group}_{seed}.json")
                name = f"{split}_{group}_{seed}.jsonl"
                path = ROOT / "outputs" / name
                out = list(
                    evaluate_rows(
                        tasks,
                        cfg,
                        split,
                        group,
                        seed,
                        version,
                        sha,
                        lines(path) if path.exists() else [],
                    )
                )
                write_lines(ROOT / "results" / name, out)
                rows.extend(out)
            results[group] = rows
            summary.extend(subset_rows(rows))
            coverage.append(distribution(rows))
        contrasts[split] = contrast(results["A"], results["C"])
    table(ROOT / "results/summary.csv", summary)
    save(ROOT / "results/distribution.json", coverage)
    save(ROOT / "results/paired.json", contrasts)
    for r in summary:
        if r["split"] == "test" and r["subset"] == "all":
            print(r["setting"], r["joint_n"], "/", r["n"], "联合成功率", format(r["joint"], ".3%"))
