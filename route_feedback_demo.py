"""Fit the small two-waypoint diagnostic and intervene on both routes from state to prediction."""

from __future__ import annotations

from dataclasses import replace
from math import hypot, isfinite, sqrt
from random import Random

from mini_pi import MiniPi, MiniPiConfig
from mini_pi.course_chain import Chain, CourseChainModel, Experiment
from mini_pi.latent_dynamics import LatentAccess, LatentContext
from mini_pi.route_dynamics import (
    DOWN,
    GO_DOWN,
    GO_UP,
    OVER,
    SCALE,
    UP,
    WITHIN,
    RouteDynamics,
    RouteEncoder,
    RouteExpert,
    RouteFlow,
    Values,
    action_features,
    budget_features,
    row,
    transition_features,
    word,
)
from mini_pi.tensor_contracts import Observation, Question
from src.ridge import fit_linear


def innovation(seed: int) -> float:
    """Draw a seeded uniform innovation so all access settings can replay the same noise."""
    return Random(seed).uniform(-1, 1)


def problem(up: bool) -> Question:
    """Construct a public direction prompt with no hidden height or budget class."""
    obs = Observation(
        Values((1, 1, 1, 1, 3), (0, 0, 0)), row(0), row(0, 0, 0), row(1, 1, 1), row(1)
    )
    return Question(obs, word(GO_UP if up else GO_DOWN))


def train_route_model(count: int = 512, seed: int = 19) -> CourseChainModel:
    """Fit transitions, skills, two action transports, stopping and terminal length from
    demonstrations.
    """
    if count < 16:
        raise ValueError("至少生成 16 条示范")
    rng = Random(seed)
    transitions = [[], [], []]
    directions, budgets, first, second, stops, lengths = [], [], [], [], [], []
    for i in range(count):
        sign = 1 if i % 2 == 0 else -1
        # Only demonstrations contain both true waypoints and the exact length. Pair noise by rank.
        height = rng.uniform(0.75, 1.25)
        ordinate_value = sign * height
        normalized_action = ordinate_value / SCALE
        # Map the sampled height to a signed uniform innovation on [-1,1] for transport fitting.
        innovation_quantile = sign * 4.0 * (height - 1.0)
        length = 2 + 2 * hypot(1, height)
        allowed = length <= 2 + 2 * sqrt(2)
        first_skill = UP if sign > 0 else DOWN
        budget_skill = WITHIN if allowed else OVER
        z0, z1, z2 = (0.0, 0.0, 0.0), (1.0, ordinate_value, height), (2.0, ordinate_value, height)
        directions.append(((1.0, float(sign == 1)), sign))
        budgets.append((budget_features(first_skill, z1), 1.0 if allowed else -1.0))
        first.append(((*action_features(first_skill, z0), innovation_quantile), normalized_action))
        second.append(((*action_features(budget_skill, z1), rng.uniform(-1, 1)), normalized_action))
        for z, skill, following in ((z0, first_skill, z1), (z1, budget_skill, z2)):
            features = transition_features(z, skill, normalized_action)
            for channel, value in zip(transitions, following):
                channel.append((features, value))
        stops.extend([((1.0, 1.0), -1), ((1.0, 2.0), 1)])
        lengths.append(((1.0, height, height * height), length))

    c = MiniPiConfig(
        cameras=1,
        image_size=1,
        patch_size=1,
        state_dim=3,
        goal_tokens=1,
        subtask_tokens=1,
        language_width=4,
        layers=1,
        query_heads=1,
        head_dim=4,
        expert_width=2,
        action_dim=1,
        horizon=1,
        latent_dim=3,
        result_dim=2,
        chain_limit=4,
        answer_dim=1,
    )
    policy = MiniPi(c)
    policy.vlm = RouteEncoder(c, fit_linear(directions), fit_linear(budgets))
    policy.expert = RouteExpert(c, fit_linear(first), fit_linear(second))
    policy.flow = RouteFlow(c, innovation)
    dynamics = RouteDynamics(
        tuple(fit_linear(pairs) for pairs in transitions), fit_linear(stops), fit_linear(lengths)
    )
    return CourseChainModel(policy, dynamics)


def score_route(output: Chain, up: bool) -> tuple[bool, bool, bool]:
    """Validate state shapes, masks and numeric values before recomputing the route semantics."""

    def valid(block, shape):
        """Accept a finite real tensor with the requested shape and reject boolean placeholders."""
        return (
            isinstance(block, Values)
            and block.shape == shape
            and all(type(x) in (int, float) and isfinite(x) for x in block.data)
        )

    failure = (False, False, False)
    try:
        if len(output.steps) != 2 or not valid(output.answer, (1, 1)):
            return failure
        previous = row(0, 0, 0)
        for position, step in enumerate(output.steps, 1):
            t = step.decision.subtask
            if not (
                valid(t.ids, (1, 1))
                and type(t.ids.data[0]) is int
                and valid(t.valid, (1, 1))
                and t.valid.data == (1,)
                and valid(step.decision.actions, (1, 1, 1))
                and valid(step.result, (1, 2))
                and type(step.stop) is bool
                and valid(step.state_before, (1, 3))
                and valid(step.state_after, (1, 3))
                and step.state_before == previous
            ):
                return failure
            expected = (position, *step.result.data)
            if any(abs(v - w) > 0.01 for v, w in zip(step.state_after.data, expected)):
                return failure
            previous = step.state_after
        return _score_checked_route(output, up)
    except (TypeError, AttributeError, ValueError, OverflowError, IndexError):
        return failure


def _score_checked_route(output: Chain, up: bool) -> tuple[bool, bool, bool]:
    """Recompute the branch, geometric continuation and joint validity from generated coordinates."""
    if len(output.steps) != 2 or output.answer is None:
        return False, False, False
    one, two = output.steps
    a, b = one.decision, two.decision
    y1, y2 = SCALE * a.actions.data[0], SCALE * b.actions.data[0]
    if not all(
        isfinite(v) for v in (y1, y2, *one.result.data, *two.result.data, *output.answer.data)
    ):
        return False, False, False
    # Use the first waypoint for the branch and all three actual segments for the length.
    in_budget = 2 * (1.0 + sqrt(1.0 + y1 * y1)) <= 2.0 + 2.0 * sqrt(2)
    budget_ok = b.subtask.ids.data[0] == (WITHIN if in_budget else OVER)
    join_ok = abs(y1 - y2) <= 0.01
    direction_ok = a.subtask.ids.data[0] == (UP if up else DOWN)
    signed = 1 if up else -1
    safe = all(0.75 <= signed * y <= 1.25 for y in (y1, y2))
    length = hypot(1, y1) + hypot(2, y2 - y1) + hypot(1, y2)
    result_ok = all(
        abs(step.result.data[0] - y) <= 0.01 and abs(step.result.data[1] - abs(y)) <= 0.01
        for step, y in ((one, y1), (two, y2))
    )
    valid = (
        budget_ok
        and join_ok
        and direction_ok
        and safe
        and result_ok
        and not one.stop
        and two.stop
        and abs(output.answer.data[0] - length) <= 0.01
    )
    return budget_ok, join_ok, valid


def paired_counts(
    model: CourseChainModel, count: int = 256
) -> dict[tuple[bool, bool], tuple[int, ...]]:
    """Evaluate all four high-level and action access combinations on paired inputs and seeds."""
    results = {}
    for high, action in ((False, False), (True, False), (False, True), (True, True)):
        variant = replace(model, access=LatentAccess(high, action))
        totals = [0, 0, 0]
        for i in range(count):
            up = i % 2 == 0
            chain = variant.generate(problem(up), Experiment.LATENT, seed=10000 + 4 * i)
            for j, ok in enumerate(score_route(chain, up)):
                totals[j] += int(ok)
        results[(high, action)] = tuple(totals)
    return results


def intervene(model: CourseChainModel, height: float, access: LatentAccess) -> tuple[int, float]:
    """Change the current state with fixed history and noise to isolate its effect on each head."""
    q = problem(True)
    context = LatentContext(row(1.0, height, height), (word(UP),), access)
    predicted = model.policy.predict_subtask(q, context=context)
    forced = model.policy.sample_actions(q.observation, word(WITHIN), 712, context=context)
    return predicted.ids.data[0], SCALE * forced.data[0]


def main() -> None:
    """Print the state trace, intervention outcomes and paired counts for this numerical
    diagnostic.
    """
    model = train_route_model()
    print("任务书绕障题 · 教学数值后端 · 512 条示范 · 不含图像训练")
    names = {UP: "上绕", DOWN: "下绕", WITHIN: "预算内", OVER: "超预算"}
    for seed in (1, 2):
        output = model.generate(problem(True), Experiment.LATENT, seed)
        for k, step in enumerate(output.steps):
            skill = names[step.decision.subtask.ids.data[0]]
            y = SCALE * step.decision.actions.data[0]
            z = tuple(round(v, 4) for v in step.state_after.data)
            print(
                f"种子 {seed}  第 {k + 1} 轮  {skill}  y={y:.4f}  更新后的 Z={z}  停止={step.stop}"
            )
        print("预测长度", round(output.answer.data[0], 5) if output.answer else "未停止")
    print("固定当前低层技能和噪声的干预")
    for h in (0.8, 0.95, 1.2):
        choice, coordinate = intervene(model, h, LatentAccess())
        print(f"高度 {h}   高层 {names[choice]}   固定技能的第二航点 {coordinate:.4f}")
    print("同题新采样 256 次，每项均为通过次数")
    print("高层读取  动作读取  预算正确  航点续接  联合通过")
    for gates, totals in paired_counts(model).items():
        print("    ".join("开" if b else "关" for b in gates), "     ", *totals, sep="   ")


if __name__ == "__main__":
    main()
