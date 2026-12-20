"""Evaluate the uncorrected flow policy in the native Reacher simulator."""

import json
from pathlib import Path

from mini_pi.autodiff import inference, np
from mini_pi.episode_data import TrainingStatistics, tokenize_text
from mini_pi.online_rollout import Question, RobotAdapter, execute_chunk
from mini_pi.reacher_simulator import open_reacher
from mini_pi.training_loop import load_checkpoint


def rollout(model, adapter, initial, goal, group, record):
    """Run one held-out episode with predicted skills and record intermediate hits separately from
    terminal success.
    """
    observation = adapter.reset(initial)
    target = tokenize_text([goal], model.config.goal_tokens)
    trace = []
    elapsed_steps = 0
    while elapsed_steps < 32:
        # The seed mixes the reset ID with the number of control steps already executed.
        decision = model.decide(Question(observation, target), seed=initial * 100 + elapsed_steps)
        result = execute_chunk(adapter, decision, min(2, 32 - elapsed_steps), adapter.stats)
        elapsed_steps += result.executed_rows
        observation = result.next_observation
        # The last two state entries are fingertip minus target in metres.
        distance = float(np.linalg.norm(adapter.state[-2:]))
        sign = 1 if goal.endswith("+") else -1
        elbow = bool(sign * adapter.state[3] > 0)
        trace.append(
            dict(
                t=elapsed_steps,
                skill=decision.subtask.ids.tolist(),
                action=decision.actions[0, : result.executed_rows].tolist(),
                meters=distance,
                elbow=elbow,
            )
        )
        if result.environment_done:
            break
    return dict(
        split=group,
        id=record,
        seed=initial,
        goal=goal,
        steps=elapsed_steps,
        trace=trace,
        final_m=distance,
        reach=distance <= 0.03,
        joint=bool(elbow and distance <= 0.03),
        ever=any(x["meters"] <= 0.03 for x in trace),
    )


def main():
    """Reload the trained policy and its normalization statistics, then save trajectories and
    aggregate outcomes.
    """
    root = Path(__file__).parent
    model, _, _, _ = load_checkpoint(root / "weights/reacher_posttrain.npz")
    stats = TrainingStatistics(**{k: np.asarray(v, "f") for k, v in model.extra["stats"].items()})
    manifest = json.loads((root / "data/reacher/manifest.json").read_text())
    env = open_reacher()
    agent = RobotAdapter(env, stats)
    out = []
    try:
        with inference():
            for r in manifest:
                if r["split"] == "test":
                    out.append(
                        rollout(
                            model,
                            agent,
                            int(r["group"].split("-")[-1]),
                            r["instruction"],
                            r["split"],
                            r["id"],
                        )
                    )
    finally:
        env.close()
    (root / "outputs/reacher_closed_loop.json").write_text(json.dumps(out, indent=1))
    stats = dict(
        n=len(out),
        initial_states=len({r["seed"] for r in out}),
        mean_m=float(np.mean([r["final_m"] for r in out])),
        **{k: sum(r[k] for r in out) for k in ("reach", "joint", "ever")},
    )
    print(stats)
    (root / "results/reacher_closed_loop.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
