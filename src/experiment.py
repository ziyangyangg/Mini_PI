"""Separate the shared data preparation step from the historical baseline's training and
generation.
"""

from __future__ import annotations

import platform
import sys
from time import perf_counter_ns

from mini_pi.route_checker import check_route

from .course_model import FittedPlanner
from .experiment_io import (
    CONFIG,
    FREEZE,
    MANIFEST,
    ROOT,
    digest,
    fingerprint,
    frozen,
    lines,
    read,
    save,
    schedule,
    table,
    write_lines,
)
from .route_task import Problem


def prepare():
    """Freeze the task manifest and protocol, then verify every newly generated training
    demonstration.
    """
    from .prepare_demonstrations import demonstrations, split_manifest

    cfg = read(CONFIG)
    tasks = split_manifest(cfg)
    write_lines(MANIFEST, tasks)
    save(FREEZE, fingerprint())
    # Every demonstration must resolve to one public question in the training partition.
    index = {row["id"]: row for row in tasks}
    for seed in cfg["train_seeds"]:
        demos = demonstrations(tasks, cfg, seed)
        for record in demos:
            t = index[record["id"]]
            pred = dict(steps=record["steps"], answer=record["answer"])
            if t["split"] != "train" or not check_route(t["p"], t["budget"], pred)["joint"]:
                raise ValueError(f"示范未通过检查 {record}")
        write_lines(ROOT / f"data/train_{seed}.jsonl", demos)
    print("已冻结题面并检查全部训练示范", len(tasks), len(demos) * len(cfg["train_seeds"]))


def train():
    """Fit each baseline and seed combination and save the fitted values, timing and provenance."""
    from .train_planner import fit_planner, parameter_count

    cfg, tasks, version = frozen()
    costs = []
    for seed in cfg["train_seeds"]:
        path = ROOT / f"data/train_{seed}.jsonl"
        demos = lines(path)
        for group in cfg["comparisons"]:
            start = perf_counter_ns()
            model = fit_planner(tasks, demos, group, cfg)
            seconds = (perf_counter_ns() - start) * 1e-9
            save(
                ROOT / f"weights/{group}_{seed}.json",
                dict(freeze=version, seed=seed, data=digest(path), model=model),
            )
            costs.append(
                dict(
                    setting=group,
                    seed=seed,
                    records=len(demos),
                    parameters=parameter_count(model),
                    train_seconds=seconds,
                )
            )
    table(ROOT / "results/training.csv", costs)
    save(
        ROOT / "results/environment.json",
        dict(
            python=sys.version,
            device=platform.machine(),
            os=platform.platform(),
            backend="CPython CPU, one process, standard library",
        ),
    )
    print("完成独立训练", len(costs))


def load_model(cfg, version, group, seed):
    """Load only the baseline configuration and weights associated with the frozen version."""
    file = ROOT / f"weights/{group}_{seed}.json"
    package = read(file)
    if (package["freeze"], package["model"]["setting"], package["seed"]) != (version, group, seed):
        raise ValueError("权重与冻结版本不一致")
    return FittedPlanner(package["model"], cfg), digest(file)


def generate_rows(model, weights, version, tasks, cfg, split, seed):
    """Yield one record per scheduled attempt, retaining exceptions without retrying failed
    predictions.
    """
    for task, draw, noise_seed in schedule(tasks, cfg, split, seed):
        problem = Problem(task["p"], task["budget"])
        error = None
        start = perf_counter_ns()
        try:
            prediction = model.predict(problem, noise_seed)
        except Exception as exc:
            prediction, error = None, type(exc).__name__
        elapsed = perf_counter_ns() - start
        calls = model.policy.expert.calls if model.policy.expert is not None else 0
        yield dict(
            id=task["id"],
            draw=draw,
            seed=noise_seed,
            training=seed,
            split=split,
            setting=model.setting.value,
            freeze=version,
            weights=weights,
            elapsed_ns=elapsed,
            calls=calls,
            prediction=prediction,
            exception=error,
        )


def generate():
    """Generate validation and test files separately with the same sampling budget across groups."""
    cfg, tasks, version = frozen()
    for split in ("validation", "test"):
        for seed in cfg["train_seeds"]:
            for group in cfg["comparisons"]:
                model, sha = load_model(cfg, version, group, seed)
                write_lines(
                    ROOT / f"outputs/{split}_{group}_{seed}.jsonl",
                    generate_rows(model, sha, version, tasks, cfg, split, seed),
                )
        print("已生成", split, flush=True)
