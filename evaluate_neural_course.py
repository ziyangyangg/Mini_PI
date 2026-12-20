"""Generate routes from trained neural checkpoints or independently rescore existing predictions."""

import argparse
import json
import time

from mini_pi.autodiff import np
from mini_pi.neural_route import RouteHeads, sample_route
from mini_pi.training_loop import load_checkpoint
from src.experiment_io import (
    ROOT,
    digest,
    frozen,
    lines,
    save,
    schedule,
    table,
    write_lines,
)
from src.score_predictions import contrast, distribution, evaluate_rows, subset_rows


def weight_paths(group, seed):
    """Return the first-stage checkpoint and the task heads for one experiment and training seed."""
    stem = "tokens" if group == "B" else "shared"
    return ROOT / f"weights/net_{stem}_{seed}.npz", ROOT / f"weights/net_{group}_{seed}.npz"


def signature(group, seed):
    """Bind predictions to both checkpoint files so a later scoring run can detect changed
    weights.
    """
    return ".".join(digest(p) for p in weight_paths(group, seed))


def load_group(group, seed):
    """Restore the backbone and heads after checking the frozen task version, stage, seed and
    shapes.
    """
    path, extra = weight_paths(group, seed)
    policy, _, stage, _ = load_checkpoint(path)
    if (
        policy.extra["freeze"] != frozen()[2]
        or policy.extra["seed"] != seed
        or (stage.value == "pretrain") != (group == "B")
    ):
        raise ValueError("网络与任务不匹配")
    heads = RouteHeads(group, seed)
    with np.load(extra, allow_pickle=False) as archive:
        if set(archive) != set(heads.params.items):
            raise ValueError("任务头参数名错误")
        for name, weight in heads.params.items.items():
            if archive[name].shape != weight.shape or not np.isfinite(archive[name]).all():
                raise ValueError("任务头参数形状或数值无效")
            weight.data[...] = archive[name]
    return policy, heads


def predict(model, heads, plan, version, sha, split, seed):
    """Generate batches of 64 and retain one record per scheduled attempt, including failed
    attempts.
    """
    for start in range(0, len(plan), 64):
        rows = plan[start : start + 64]
        p = np.array([t["p"] for t, _, _ in rows])
        b = np.array([t["budget"] for t, _, _ in rows])
        seeds = [s for _, _, s in rows]
        begin = time.perf_counter_ns()
        exception = None
        try:
            preds, calls = sample_route(model, heads, p, b, seeds)
        except Exception as exc:
            preds, calls, exception = [None] * len(rows), 0, type(exc).__name__
        # Amortized nanoseconds per sample include decoding and record assembly.
        cost = (time.perf_counter_ns() - begin) // len(rows)
        for (task, draw, random), pred in zip(rows, preds):
            yield dict(
                id=task["id"],
                draw=draw,
                seed=random,
                training=seed,
                split=split,
                setting=heads.setting,
                freeze=version,
                weights=sha,
                elapsed_ns=cost,
                calls=calls,
                prediction=pred,
                exception=exception,
            )


def run(score_only=False):
    """Evaluate every frozen split and aggregate by branch, difficulty, training seed and paired
    family.
    """
    cfg, tasks, version = frozen()
    summary, paired, dist = [], {}, []
    for split in ("validation", "test"):
        groups = {}
        for g in "ABC":
            groups[g] = []
            for seed in cfg["train_seeds"]:
                name = f"net_{split}_{g}_{seed}.jsonl"
                sha = signature(g, seed)
                file = ROOT / "outputs" / name
                if not score_only:
                    model, heads = load_group(g, seed)
                    runlist = list(schedule(tasks, cfg, split, seed))
                    write_lines(file, predict(model, heads, runlist, version, sha, split, seed))
                scores = list(
                    evaluate_rows(
                        tasks,
                        cfg,
                        split,
                        g,
                        seed,
                        version,
                        sha,
                        lines(file) if file.exists() else [],
                    )
                )
                write_lines(ROOT / "results" / name, scores)
                groups[g].extend(scores)
            summary.extend(subset_rows(groups[g]))
            dist.append(distribution(groups[g]))
            print(split, g, dist[-1]["error_counts"], flush=True)
        paired[split] = contrast(groups["A"], groups["C"])
    table(ROOT / "results/net_summary.csv", summary)
    save(ROOT / "results/net_paired.json", paired)
    save(ROOT / "results/net_distribution.json", dist)


def main():
    """Select single-question inference, full generation or rescoring from the command line."""
    parser = argparse.ArgumentParser(description="神经网络课程实验")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--one", choices=list("ABC"))
    parser.add_argument("--training", type=int, default=17)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--budget", type=float, default=4.83)
    parser.add_argument("--seed", type=int, default=428)
    a = parser.parse_args()
    if not a.one:
        run(a.score_only)
        return
    from mini_pi.route_checker import check_route

    model, heads = load_group(a.one, a.training)
    rows, calls = sample_route(model, heads, np.array([a.p]), np.array([a.budget]), [a.seed])
    print(
        json.dumps(
            dict(
                pred=rows[0],
                calls=calls,
                score=check_route(a.p, a.budget, rows[0], discrete=a.one == "B"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
