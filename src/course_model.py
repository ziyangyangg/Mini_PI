"""Implement the numerical A/B/C reference planner with independent direction and height sampling."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from mini_pi import MiniPi, MiniPiConfig
from mini_pi.action_expert import ActionExpert
from mini_pi.course_chain import Chain, CourseChainModel, Experiment
from mini_pi.latent_dynamics import LatentAccess
from mini_pi.layers.attention_mask import ACTION_READ, SUBTASK_READ
from mini_pi.route_dynamics import (
    DOWN,
    OVER,
    SCALE,
    UP,
    WITHIN,
    RouteEncoder,
    RouteExpert,
    RouteFlow,
    Values,
    dot,
    ordinate,
    row,
    word,
)
from mini_pi.tensor_contracts import Prefix

from .route_task import DIRECTIONS, EXIT, GRID, NAMES, TASK


def noise(seed: int) -> float:
    """Draw a uniform value in [-1,1] from a dedicated seed stream for paired height comparisons."""
    return Random(f"height/{seed}").uniform(-1, 1)


def budget_input(p, b, last, h, enabled):
    """Center p and b and optionally supply height without exposing the signed waypoint or trial
    ID.
    """
    return (1.0, p - 1.0, b - 4.83, 1 if last == UP else -1, h - 1.0 if enabled else 0.0)


def terminal_input(p, h):
    """Build six quadratic length features in centered horizontal spacing and height."""
    centered_spacing, centered_height = p - 1.0, h - 1.0
    return (
        1.0,
        centered_spacing,
        centered_height,
        centered_spacing * centered_spacing,
        centered_spacing * centered_height,
        centered_height * centered_height,
    )


def dynamics_input(height, op, a):
    """Combine the previous height, action and direction interaction to maintain an
    absolute-height channel.
    """
    sign = {UP: 1, DOWN: -1}.get(op, 0)
    return (1.0, height, a, sign * a)


def stop_input(op):
    """Encode the current skill as a one-hot vector without giving the model the legal chain
    length.
    """
    return tuple(int(op == key) for key in NAMES)


@dataclass
class PlannerEncoder(RouteEncoder):
    """Construct disjoint two-row numeric prefixes for budget decisions and action continuation."""

    discrete: bool  # Whether the previous height is encoded on the integer grid.

    def embed_prefix(self, observation, prompt, memory=None):
        """Populate only fields that the calling branch is allowed to see at this step."""
        if prompt.valid.data != (1,) or observation.state_valid.data != (1, 1):
            raise ValueError("题面掩码无效")
        code = prompt.ids.data[0]
        z = memory.state.data if memory and memory.state is not None else None
        history = memory.past_subtasks if memory else ()
        if code == TASK:
            p, b = observation.state.data
            last = history[-1].ids.data[0] if history else 0
            # These eight scalars fill two four-wide cache rows. The last pair stays hidden from
            # the planner.
            fields = (TASK, last, p, b, z[3] if z else 0, int(z is not None), 0, 0)
        else:
            if history or z is None:
                raise ValueError("动作端只接收当前技能和轮初状态")
            fields = (code, 0, 0, 0, 0, 0, z[2], 0)
        return Prefix(Values((1, 2, 4), fields), row(1, 1), row(0, 1))

    def generate_subtask(self, cache, mask, *, seed=0):
        """Sample a direction from its learned probability, classify the budget and permit EXIT
        after OVER.
        """
        task, last, p, b, h, visible, _, _ = cache.layers[0].value.data
        if mask != SUBTASK_READ or task != TASK:
            raise ValueError("高层权限或任务错误")
        if not last:
            return word(
                UP if Random(f"branch/{seed}").random() < self.direction_weights[0] else DOWN
            )
        if last in DIRECTIONS:
            x = budget_input(p, b, last, h / GRID if self.discrete else h, visible)
            return word(WITHIN if dot(self.budget_weights, x) >= 0 else OVER)
        if last != OVER:
            raise ValueError("终止技能后仍未停止")
        return word(EXIT)


@dataclass
class ContinuousExpert(ActionExpert):
    """Transport uniform noise to a fitted first waypoint or a deterministic continuation."""

    weights: dict  # Fitted first and follow-up transport coefficients.
    calls: int = 0  # Number of velocity queries for this attempt.

    embed_suffix = RouteExpert.embed_suffix

    def velocity(self, cache, suffix, mask, control_valid):
        """Evaluate the analytic affine velocity at positive flow time to avoid division by zero."""
        if mask != ACTION_READ or control_valid.data != (1,):
            raise ValueError("动作掩码错误")
        self.calls += 1
        op, *_, y, pad = cache.layers[0].value.data
        if op in DIRECTIONS:
            location, scale = self.weights["first"][NAMES[op]]
        else:
            location, scale = dot(self.weights["follow"], (1.0, y)), 0.0
        # Positive time avoids division by zero when the follow-up transport has zero endpoint
        # variance.
        flow_time = suffix.time_condition.data[0]
        return ordinate(
            ((1.0 - scale) * suffix.hidden.data[0] - location)
            / (flow_time + (1.0 - flow_time) * scale)
        )


def categorical(hist, quantile):
    """Select a signed integer code by cumulative counts in numeric order using the given
    quantile.
    """
    cut = quantile * sum(hist.values())
    for token in sorted(map(int, hist)):
        cut -= hist[str(token)]
        if cut < 0:
            return token
    return max(map(int, hist))


class TokenPolicy(MiniPi):
    """Use integer actions and feedback codes for B with no continuous expert."""

    def sample_actions(self, observation, subtask, seed, *, context=None):
        """Draw a first code from the empirical histogram and round the predicted follow-up
        coordinate.
        """
        cache = self.cache_prefix(observation, subtask, context.action_memory())
        op, *_, y, pad = cache.layers[0].value.data
        if op in DIRECTIONS:
            token = categorical(self.weights["first"][NAMES[op]], (1 + noise(seed)) / 2)
        else:
            token = round(dot(self.weights["follow"], (1.0, y / GRID)))
        return ordinate(token)


@dataclass(frozen=True)
class PlanningState:
    """Carry public inputs, signed coordinate, height and stop flag across generated steps."""

    weights: dict  # Learned transition, stop and terminal readout coefficients.
    discrete: bool  # Whether to store the last coordinates as grid indices.

    def initialize(self, observation):
        """Start from the public spacing and budget with all ungenerated state slots zeroed."""
        return row(*observation.state.data, 0, 0, 0)

    def transition(self, state, decision, control_valid):
        """Update the two predicted coordinates and termination bit after validating the action
        and skill.
        """
        op = decision.subtask.ids.data[0]
        if (
            control_valid.data != (1,)
            or decision.subtask.valid.data != (1,)
            or op not in NAMES
            or decision.actions.shape != (1, 1, 1)
        ):
            raise ValueError("技能或动作无效")
        a = decision.actions.data[0]
        p, b, _, h, _ = state.data
        if self.discrete:
            if type(a) is not int:
                raise ValueError("B 不得传入连续动作")
            a, h = a / GRID, h / GRID
        x = dynamics_input(h, op, a)
        coords = [dot(w, x) for w in self.weights["transition"]]
        stop = int(dot(self.weights["stop"], stop_input(op)) >= 0)
        if self.discrete:
            coords = [round(v) for v in coords]
        return row(p, b, *coords, stop)

    def read_result(self, state):
        """Return the two state coordinates used both for verification and subsequent feedback."""
        return row(*state.data[2:4])

    def should_stop(self, state):
        """Read the predicted stop bit without correcting an incorrect early or late stop."""
        return bool(state.data[4])

    def answer(self, state):
        """Predict the terminal length from the last height, rounding only in the discrete
        setting.
        """
        p, _, _, h, _ = state.data
        v = dot(self.weights["terminal"], terminal_input(p, h / GRID if self.discrete else h))
        return row(round(v) if self.discrete else v)


class FittedPlanner(CourseChainModel):
    """Attach the fitted reference components to the same recurrent scheduling interface as
    MiniPi.
    """

    def __init__(self, weights, cfg):
        """Select a categorical or affine policy and restore the fitted height visibility setting."""
        self.setting = Experiment(weights["setting"])
        if self.setting not in (Experiment.BASELINE, Experiment.DISCRETE, Experiment.FEEDBACK):
            raise ValueError("仅支持正式三组")
        discrete = self.setting is Experiment.DISCRETE
        c = MiniPiConfig(
            cameras=1,
            image_size=1,
            patch_size=1,
            state_dim=2,
            goal_tokens=1,
            subtask_tokens=1,
            language_width=4,
            layers=1,
            query_heads=1,
            head_dim=4,
            expert_width=2,
            action_dim=1,
            horizon=1,
            latent_dim=5,
            result_dim=2,
            chain_limit=cfg["limit"],
            flow_steps=cfg["flow_steps"],
        )
        policy = TokenPolicy(c) if discrete else MiniPi(c)
        policy.weights = weights
        policy.vlm = PlannerEncoder(c, (weights["up"],), weights["budget"], discrete)
        policy.expert = None if discrete else ContinuousExpert(c, weights)
        policy.flow = None if discrete else RouteFlow(c, noise)
        super().__init__(
            policy,
            PlanningState(weights, discrete),
            LatentAccess(self.setting is not Experiment.BASELINE, True),
        )

    def generate(self, question, setting, seed) -> Chain:
        """Generate an entire chain using only the checked question, model setting and sampling
        seed.
        """
        if setting is not self.setting or question.goal.ids.data != (TASK,):
            raise ValueError("模型、题面或实验设置不一致")
        if self.policy.expert is not None:
            self.policy.expert.calls = 0
        return self.generate_latent(question, seed)

    def predict(self, problem, seed):
        """Serialize the original generated decisions and preserve missing answers without
        semantic repair.
        """
        chain = self.generate(problem.question(), self.setting, seed)
        steps = []
        for step in chain.steps:
            d = step.decision
            if d.subtask.valid.data != (1,) or d.subtask.ids.shape != (1, 1):
                raise ValueError("不可编码的技能掩码")
            y = d.actions.data[0]
            steps.append(
                dict(
                    op=NAMES[d.subtask.ids.data[0]],
                    y=y if self.setting is Experiment.DISCRETE else SCALE * y,
                    result=list(step.result.data),
                    stop=step.stop,
                )
            )
        return dict(steps=steps, answer=chain.answer.data[0] if chain.answer is not None else None)
