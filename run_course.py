"""Prepare the shared route dataset or run the historical non-neural baseline and support audit."""

import argparse
import json


def main():
    """Dispatch the selected data, fitting, sampling, scoring, audit or single-question operation."""
    parser = argparse.ArgumentParser(description="Mini_PI 课程多解几何实验")
    parser.add_argument(
        "job", choices=["prepare", "train", "generate", "score", "all", "one", "audit"]
    )
    parser.add_argument("--setting", choices=["A", "B", "C"], default="C")
    parser.add_argument("--training", type=int, default=17)
    parser.add_argument("--seed", type=int, default=428)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--budget", type=float, default=4.83)
    parser.add_argument("--bounded", action="store_true", help="单题使用事后约束版 C")
    options = parser.parse_args()
    if options.job in ("prepare", "train", "generate", "all"):
        from src.experiment import generate, prepare, train

        for stage in (prepare, train, generate):
            if options.job in ("all", stage.__name__):
                stage()
    if options.job in ("score", "all"):
        from src.score_predictions import score

        score()
    if options.job in ("audit", "all"):
        from src.support_repair import audit

        audit()
    if options.job == "one":
        from mini_pi.route_checker import check_route
        from src.experiment import load_model
        from src.experiment_io import frozen
        from src.route_task import Problem

        cfg, _, version = frozen()
        model, _ = load_model(cfg, version, options.setting, options.training)
        if options.bounded:
            from src.course_model import FittedPlanner
            from src.experiment_io import ROOT, read
            from src.support_repair import constrain_first_law

            margin = read(ROOT / "configs/repair_plan.json")["margin"]
            model = FittedPlanner(constrain_first_law(model.policy.weights, margin), cfg)
        pred = model.predict(Problem(options.p, options.budget), options.seed)
        check = check_route(options.p, options.budget, pred, discrete=options.setting == "B")
        print(
            json.dumps(
                dict(p=options.p, budget=options.budget, prediction=pred, check=check), indent=2
            )
        )


if __name__ == "__main__":
    main()
