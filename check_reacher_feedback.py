"""Compare replanning and learned joint feedback on a fresh set of paired Reacher resets."""

import json
from pathlib import Path

from mini_pi.autodiff import inference, np
from mini_pi.episode_data import TrainingStatistics, tokenize_text
from mini_pi.feedback_controller import Feedback
from mini_pi.online_rollout import Question, RobotAdapter
from mini_pi.reacher_simulator import open_reacher
from mini_pi.training_loop import load_checkpoint
from train_reacher import read_split

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "configs/reacher_feedback.json").read_text())


def run_episode(m, ctrl, agent, initial, prompt, group):
    """Execute one policy for up to 32 steps and record distance, elbow sign and controls after
    execution.
    """
    obs = agent.reset(initial)
    words = tokenize_text([prompt], m.config.goal_tokens)
    path = []
    elapsed_steps = 0
    while elapsed_steps < CFG["steps"]:
        q = Question(obs, words)
        skill = m.predict_subtask(q)
        # IDs 5 and 7 request positive elbow orientation, 6 and 8 request negative orientation.
        skill_id = int(skill.ids[0, 0])
        if group != "feedback":
            actions = m.sample_actions(obs, skill, initial * 100 + elapsed_steps)
        else:
            actions = np.zeros((1, 1, 2), "f")
        if group.startswith("feedback"):
            feedback_command = ctrl.action(agent.state, skill_id)
            # The two commands share the native [-1,1] scale, checked once before the rollout.
            mix = CFG["mix"] if group == "feedback_flow" else 0.0
            actions[0, 0] = (1 - mix) * feedback_command + mix * np.clip(actions[0, 0], -1, 1)
        executed_rows, done = agent.execute(actions, 2 if group == "flow_two" else 1, agent.stats)
        elapsed_steps += executed_rows
        distance = float(np.linalg.norm(agent.state[-2:]))
        # The fourth state entry is sin(q2). Only the evaluator checks it against the prompt.
        sign_ok = bool(agent.state[3] * (1 if prompt.endswith("+") else -1) > 0)
        path.append(
            dict(
                step=elapsed_steps,
                meters=distance,
                skill=skill_id,
                elbow=sign_ok,
                action=actions[0, :executed_rows].tolist(),
            )
        )
        if done:
            break
        obs = agent.observe()
    return dict(
        group=group,
        seed=initial,
        prompt=prompt,
        trace=path,
        final_m=distance,
        reach=distance <= CFG["reach_m"],
        joint=sign_ok and distance <= CFG["reach_m"],
    )


def run():
    """Fit feedback on training episodes only, then evaluate four policies on identical reset and
    prompt pairs.
    """
    controller = Feedback()
    losses = controller.fit([e for e, _ in read_split("train")])
    np.savez_compressed(
        ROOT / "weights/reacher_feedback.npz",
        gains=controller.gains,
        **{k: w.data for k, w in controller.bank.items.items()},
    )
    policy, _, _, _ = load_checkpoint(ROOT / "weights/reacher_posttrain.npz")
    stats = TrainingStatistics(**{k: np.asarray(v, "f") for k, v in policy.extra["stats"].items()})
    if not (np.all(stats.action_low == -1) and np.all(stats.action_high == 1)):
        raise ValueError("混合控制要求归一化范围与原生控制一致")
    report = dict(mse=losses, gains=controller.gains.tolist())
    print(report, flush=True)
    env = open_reacher()
    agent = RobotAdapter(env, stats)
    try:
        with inference():
            for group in CFG["settings"]:
                rows = [
                    run_episode(policy, controller, agent, i, prompt, group)
                    for i in range(*CFG["new_initial_seeds"])
                    for prompt in CFG["instructions"]
                ]
                report[group] = dict(
                    n=len(rows),
                    reach=sum(r["reach"] for r in rows),
                    joint=sum(r["joint"] for r in rows),
                    meters=float(np.mean([r["final_m"] for r in rows])),
                )
                print(group, report[group], flush=True)
                (ROOT / f"outputs/reacher_{group}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
    finally:
        env.close()
    (ROOT / "results/reacher_compare.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
