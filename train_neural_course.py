"""Train neural route models from scratch, sharing the first-stage network only between A and C."""

import json
import time
from pathlib import Path

from mini_pi.autodiff import np
from mini_pi.mini_pi_policy import MiniPi, MiniPiConfig
from mini_pi.neural_route import (
    FAST_READ,
    SUBTASK_READ,
    RouteHeads,
    first_logits,
    first_window,
)
from mini_pi.tensor_contracts import Tokens
from mini_pi.training_loop import AdamW, Stage, save_checkpoint
from src.experiment_io import digest, frozen, lines, save

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT / "configs/neural.json").read_text())


def load_training(seed):
    """Read training families only and validate waypoint continuity and stop annotations."""
    _, tasks, _ = frozen()
    lookup = {problem["id"]: problem for problem in tasks if problem["split"] == "train"}
    records = lines(ROOT / f"data/train_{seed}.jsonl")
    rows = []
    for record in records:
        problem = lookup[record["id"]]
        steps = record["steps"]
        first_y = steps[0]["y"]
        if not all(
            v["y"] == first_y and v["stop"] == (i == len(steps) - 1) for i, v in enumerate(steps)
        ):
            raise ValueError("未对齐的同高示范")
        rows.append(
            (
                problem["p"],
                problem["budget"],
                np.sign(first_y),
                abs(first_y),
                steps[1]["op"] == "WITHIN",
                record["answer"],
            )
        )
    # Columns are spacing, budget, sign, height, within-budget label and physical length.
    columns = np.asarray(rows, "f")
    return (
        columns[:, 0],
        columns[:, 1],
        columns[:, 2],
        columns[:, 3],
        columns[:, 4].astype(bool),
        columns[:, 5],
    )


def fit_first(seed, data, discrete):
    """Fit either the categorical route generator or the discrete-then-flow first-stage network."""
    config = MiniPiConfig(
        cameras=1,
        image_size=8,
        patch_size=4,
        vision_width=8,
        language_width=16,
        expert_width=12,
        vision_layers=1,
        layers=1,
        query_heads=2,
        head_dim=4,
        text_vocab=12,
        fast_vocab=112,
        state_dim=2,
        action_dim=1,
        horizon=1,
        goal_tokens=1,
        subtask_tokens=1,
        fast_tokens=2,
        flow_steps=CONFIG["course_integration"],
        chain_limit=CONFIG["course_limit"],
        latent_dim=2,
        result_dim=2,
    )
    policy = MiniPi(config)
    policy.initialize(Stage.PRETRAIN, seed)
    kind = "tokens" if discrete else "shared"
    policy.extra = dict(
        seed=seed, kind=kind, freeze=frozen()[2], data=digest(ROOT / f"data/train_{seed}.jsonl")
    )
    optimizer = AdamW(0.003, 0.005)
    rng = np.random.default_rng(seed + 2)
    log = []
    start = time.perf_counter()
    for i in range(180):
        # B never allocates a continuous expert. A and C add theirs after 60 discrete updates.
        stage = Stage.PRETRAIN if discrete or i < 60 else Stage.POSTTRAIN
        if i == 60 and not discrete:
            policy.initialize(stage, seed)
        optimizer.learning_rate = 0.003 * (1 - 0.85 * i / 180)
        indices = rng.integers(len(data[0]), size=32)
        p, b, sign, h = (a[indices] for a in data[:4])
        w = first_window(p, b, sign, h)
        optimizer.zero_grad(policy)
        if discrete:
            obs = w.question.observation
            high = policy.cache_prefix(obs, w.question.goal)
            low = policy.cache_prefix(obs, w.subtask)
            direction_logits = first_logits(policy, high, SUBTASK_READ)
            height_logits = first_logits(policy, low, FAST_READ)
            # Shift grid codes 150 through 250 above the three reserved token IDs.
            height_ids = (np.rint(200 * h) - 150 + 3).astype(int)
            cross_entropy = policy.objectives.cross_entropy
            text = cross_entropy(
                direction_logits, Tokens(w.subtask.ids[:, 0], w.subtask.valid[:, 0])
            )
            action = cross_entropy(height_logits, Tokens(height_ids, w.subtask.valid[:, 0]))
            loss = text + action
        else:
            parts = policy.compute_loss(w, stage, seed + i)
            loss, text, action = parts.total, parts.subtask, parts.fast
        optimizer.backward(loss)
        norm = optimizer.step(policy, stage)
        if i in (0, 59, 60, 119, 179):
            log.append(
                dict(
                    step=i + 1,
                    stage=stage.value,
                    total=float(loss.data),
                    text=float(text.data),
                    discrete=float(action.data),
                    flow=None if stage == Stage.PRETRAIN else float(parts.flow.data),
                    grad=norm,
                )
            )
    save_checkpoint(ROOT / f"weights/net_{kind}_{seed}.npz", policy, optimizer, stage, 180)
    info = dict(
        parameters=sum(w.data.size for w in policy.named_parameters(stage).values()),
        seconds=time.perf_counter() - start,
        trace=log,
    )
    print(seed, kind, info["parameters"], round(info["seconds"], 1), log[-1], flush=True)
    return info


def fit_heads(seed, data, group):
    """Update budget, length and stop losses separately so budget gradients cannot rescale the
    other heads.
    """
    heads = RouteHeads(group, seed)
    params = heads.params.items
    # Clip each objective independently to isolate the effect of changing the budget input.
    subgroups = [
        {k: w for k, w in params.items() if k.startswith(name + ".")}
        for name in ("budget", "length", "stop")
    ]
    optimizer = AdamW(0.016, 0.0, clip=5.0)
    rng = np.random.default_rng(seed + 113)
    trace = []
    start = time.perf_counter()
    for i in range(CONFIG["course_updates"]):
        indices = rng.integers(len(data[0]), size=CONFIG["course_batch"])
        for w in params.values():
            w.grad = None
        losses = heads.losses(*(x[indices] for x in data))
        gradient_norms = []
        for j, (loss, subset) in enumerate(zip(losses, subgroups)):
            optimizer.learning_rate = (0.018, 0.006, 0.01)[j] * (
                1 - 0.95 * i / CONFIG["course_updates"]
            )
            optimizer.backward(loss)
            gradient_norms.append(optimizer.update(subset))
        if i in (0, 49, 199, 399, CONFIG["course_updates"] - 1):
            trace.append(
                dict(step=i + 1, losses=[float(v.data) for v in losses], grad=gradient_norms)
            )
    dest = ROOT / f"weights/net_{group}_{seed}.npz"
    np.savez_compressed(dest, **{k: v.data for k, v in params.items()})
    print(seed, group, trace[-1]["losses"], flush=True)
    return dict(
        parameters=sum(v.data.size for v in params.values()),
        seconds=time.perf_counter() - start,
        trace=trace,
    )


def run():
    """Train each seed and verify exact equality of all non-budget parameters between A and C."""
    for seed in CONFIG["course_seeds"]:
        data = load_training(seed)
        log = {g: fit_heads(seed, data, g) for g in "ABC"}
        with (
            np.load(ROOT / f"weights/net_A_{seed}.npz") as a,
            np.load(ROOT / f"weights/net_C_{seed}.npz") as c,
        ):
            if any(not np.array_equal(a[k], c[k]) for k in a if not k.startswith("budget.")):
                raise AssertionError("发生非目标参数漂移")
        log["shared"] = fit_first(seed, data, False)
        log["tokens"] = fit_first(seed, data, True)
        save(ROOT / f"results/net_train_{seed}.json", log)


if __name__ == "__main__":
    run()
