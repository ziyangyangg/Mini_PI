"""Train the Reacher policy offline on self-collected trajectories and evaluate held-out action
windows.
"""

import json
import time
from pathlib import Path

from mini_pi.autodiff import inference, np
from mini_pi.episode_data import (
    Episode,
    Observation,
    Question,
    Segment,
    Tokens,
    TrainingWindow,
    fit_statistics,
    make_windows,
)
from mini_pi.mini_pi_policy import MiniPi, MiniPiConfig
from mini_pi.training_loop import AdamW, Stage, load_checkpoint, save_checkpoint

ROOT = Path(__file__).parent
CONFIG = json.loads((ROOT / "configs/neural.json").read_text())


def read_split(name):
    """Load episodes and skill intervals for one existing split without filtering by success."""
    path = ROOT / "data/reacher"
    for e in json.loads((path / "manifest.json").read_text()):
        if e["split"] == name:
            with np.load(path / (e["id"] + ".npz"), allow_pickle=False) as a:
                ep = Episode(
                    e["group"],
                    e["id"],
                    "Reacher-v5",
                    e["instruction"],
                    a["time"],
                    a["rgb"],
                    a["state"],
                    a["controls"],
                    ("motor0", "motor1"),
                    e["success"],
                )
            yield ep, [Segment(**s) for s in e["segments"]]


def batch(windows, ix):
    """Stack selected windows and preserve separate time, state, camera and motor availability
    masks.
    """
    rows = [windows[i] for i in ix]
    obs = [w.question.observation for w in rows]

    def tokens(t):
        """Join token IDs and their matching validity masks along the batch axis."""
        return Tokens(np.concatenate([x.ids for x in t]), np.concatenate([x.valid for x in t]))

    observations = Observation(
        *(np.concatenate([getattr(v, key) for v in obs]) for key in vars(obs[0]))
    )
    return TrainingWindow(
        Question(observations, tokens([w.question.goal for w in rows])),
        tokens([w.subtask for w in rows]),
        np.concatenate([w.actions for w in rows]),
        np.concatenate([w.time_valid for w in rows]),
    )


def all_windows(data, stats, c):
    """Construct windows inside each episode using the training set normalization bounds."""
    return [w for e, segments in data for w in make_windows(e, segments, stats, c)]


def evaluate(m, rows):
    """Predict skills freely, then measure first-control and valid-chunk errors in normalized
    units.
    """
    chunk_errors, correct, first_errors = [], [], []
    with inference():
        for i in range(0, len(rows), 64):
            w = batch(rows, range(i, min(i + 64, len(rows))))
            decision = m.decide(w.question, seed=8700 + i)
            correct.extend((decision.subtask.ids == w.subtask.ids).all(axis=1).tolist())
            # Use all valid entries for chunk MSE and the first row separately for
            # immediate-control error.
            squared_errors = (decision.actions - w.actions) ** 2
            chunk_errors.extend(squared_errors[w.time_valid].ravel().tolist())
            first_errors.extend(squared_errors[:, 0].ravel().tolist())
    return dict(
        windows=len(rows),
        skill_accuracy=float(np.mean(correct)),
        first_mse=float(np.mean(first_errors)),
        normalized_block_mse=float(np.mean(chunk_errors)),
        valid_scalars=len(chunk_errors),
    )


def run():
    """Fit training statistics and merges, train in two stages and evaluate the reloaded policy."""
    config = MiniPiConfig(**CONFIG["base"])
    seed = CONFIG["seed"]
    train = list(read_split("train"))
    stats = fit_statistics([e for e, _ in train])
    windows = all_windows(train, stats, config)
    rng = np.random.default_rng(seed)
    policy = MiniPi(config)
    policy.initialize(Stage.PRETRAIN, seed)
    # Fit the compression rules before validation or test episodes are read.
    policy.fast.fit([batch(windows, range(len(windows)))])
    policy.extra = dict(
        stats={k: v.tolist() for k, v in vars(stats).items()}, seed=seed, task="Reacher-v5"
    )
    optimizer = AdamW(0.003, 0.01)
    probe = batch(windows, range(32))
    labels = policy.fast.encode(
        probe.actions, probe.time_valid, probe.question.observation.control_valid
    )
    reconstructed = policy.fast.decode(labels)
    codec_mae = float(np.abs(reconstructed - probe.actions)[probe.time_valid].mean())
    runlog = dict(
        train_windows=len(windows),
        merges=len(policy.fast.merges),
        codec_mae=codec_mae,
        parameters={},
        training=[],
        seed=seed,
    )
    print("切窗与编解码", runlog, flush=True)
    for stage in (Stage.PRETRAIN, Stage.POSTTRAIN):
        if stage == Stage.POSTTRAIN:
            policy.initialize(stage, seed)
        count = CONFIG[stage.value]
        runlog["parameters"][stage.value] = sum(
            window.data.size for window in policy.named_parameters(stage).values()
        )
        start = time.perf_counter()
        for i in range(count):
            # Decay to roughly one fifth of the initial rate within each training stage.
            optimizer.learning_rate = (0.004 if stage == Stage.PRETRAIN else 0.002) * (
                0.2 + 0.8 * (1 - i / count)
            )
            window = batch(windows, rng.integers(len(windows), size=CONFIG["batch"]))
            optimizer.zero_grad(policy)
            loss = policy.compute_loss(window, stage, seed + i)
            optimizer.backward(loss.total)
            grad = optimizer.step(policy, stage)
            if i in (0, 1, count - 1) or (i + 1) % 60 == 0:
                log = {k: float(v.data) if v is not None else None for k, v in vars(loss).items()}
                log.update(
                    step=i + 1,
                    stage=stage.value,
                    grad_norm=grad,
                    lr=optimizer.learning_rate,
                    valid=int(window.time_valid.sum()),
                    seconds=time.perf_counter() - start,
                )
                runlog["training"].append(log)
                print(log, flush=True)
        path = ROOT / ("weights/reacher_" + stage.value + ".npz")
        save_checkpoint(path, policy, optimizer, stage, count)
        policy, optimizer, _, _ = load_checkpoint(path)
    for split in ("validation", "test"):
        runlog[split] = evaluate(policy, all_windows(read_split(split), stats, config))
    print(runlog["test"])
    (ROOT / "results/reacher_training.json").write_text(json.dumps(runlog, indent=2))


if __name__ == "__main__":
    run()
