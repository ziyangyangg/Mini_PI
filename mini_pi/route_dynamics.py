"""Run a two-waypoint numerical diagnostic of recurrent feedback without images or physics
simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .action_expert import ActionExpert, Suffix
from .flow_matching import ConditionalFlow
from .latent_dynamics import PrefixMemory
from .layers.attention_mask import ACTION_READ, PREFIX_READ, SUBTASK_READ, MaskPlan
from .tensor_contracts import (
    Decision,
    LayerKV,
    Observation,
    Prefix,
    PrefixCache,
    Tensor,
    Tokens,
)
from .vision_language import VisionLanguage

# Direction belongs to the first skill. The next token encodes only the budget decision.
GO_UP, GO_DOWN = 1, 2
UP, DOWN, WITHIN, OVER = 3, 4, 5, 6
SCALE = 1.25
Row = tuple[float, ...]


@dataclass(frozen=True)
class Values:
    """Represent one example as a flat row-major sequence with explicit tensor dimensions."""

    shape: tuple[int, ...]  # Logical tensor shape in row-major order.
    data: Row  # Flat numeric storage with exactly the declared element count.

    def __post_init__(self) -> None:
        """Verify that the declared dimensions account for every supplied scalar."""
        count = 1
        for size in self.shape:
            count *= size
        if len(self.data) != count:
            raise ValueError("数值数量与形状不符")


def row(*numbers: float) -> Values:
    """Pack continuous features into a single row of shape [1,D]."""
    return Values((1, len(numbers)), tuple(numbers))


def word(code: int) -> Tokens:
    """Wrap a single route or skill ID as one valid token."""
    return Tokens(row(code), row(1))


def ordinate(value: float) -> Values:
    """Package one normalized vertical coordinate as a scalar action chunk [1,1,1]."""
    return Values((1, 1, 1), (value,))


def dot(weights: Row, features: Row) -> float:
    """Evaluate a linear readout after checking the feature and weight lengths."""
    if len(weights) != len(features):
        raise ValueError("权重与输入长度不同")
    return sum(w * x for w, x in zip(weights, features))


def direction(code: int) -> float:
    """Map UP and DOWN to signed features and assign zero to direction-free budget skills."""
    return {UP: 1.0, DOWN: -1.0, WITHIN: 0.0, OVER: 0.0}[code]


def transition_features(z: Row, skill: int, action: float) -> Row:
    """Combine prior state, current action and its interaction with direction for the transition
    fit.
    """
    return (1.0, *z, action, direction(skill) * action)


def budget_features(previous: int, z: Row) -> Row:
    """Expose the previous skill sign and predicted height to the high-level budget classifier."""
    return (1.0, direction(previous), z[2])


def action_features(skill: int, z: Row) -> Row:
    """Use skill and available state to form the first or second ordinate regression features."""
    if skill in (UP, DOWN):
        return (1.0, direction(skill))
    return (1.0, float(skill == WITHIN), z[1], z[2])


@dataclass(frozen=True)
class RouteDynamics:
    """Predict a three-component state containing progress, signed vertical position and height."""

    transition_weights: tuple[
        Row, ...
    ]  # Linear weights for progress, ordinate and absolute height.
    stop_weights: Row  # Linear threshold coefficients on progress.
    answer_weights: Row  # Quadratic coefficients on terminal height.

    def initialize(self, observation: Observation) -> Values:
        """Initialize the state from the observed start without reading any waypoint."""
        if observation.state.shape != (1, 3) or observation.state_valid.data != (1, 1, 1):
            raise ValueError("绕障题需要三维初始状态")
        return row(*observation.state.data)

    def transition(self, state: Values, decision: Decision, control_valid: Values) -> Values:
        """Apply the three fitted linear transitions once after the action chunk has been
        generated.
        """
        if control_valid.data != (1,) or decision.actions.shape != (1, 1, 1):
            raise ValueError("数值例子每轮需要一个纵坐标")
        features = transition_features(
            state.data, decision.subtask.ids.data[0], decision.actions.data[0]
        )
        return row(*(dot(w, features) for w in self.transition_weights))

    def read_result(self, state: Values) -> Values:
        """Expose signed ordinate and height as a checkable result while keeping progress
        internal.
        """
        return row(*state.data[1:])

    def should_stop(self, state: Values) -> bool:
        """Threshold the progress readout without using a step counter or reference length."""
        return dot(self.stop_weights, (1.0, state.data[0])) >= 0

    def answer(self, state: Values) -> Values:
        """Predict length from a quadratic in terminal height instead of calling the geometric
        solver.
        """
        h = state.data[2]
        return row(dot(self.answer_weights, (1.0, h, h * h)))


@dataclass
class RouteEncoder(VisionLanguage):
    """Encode the prompt, past skills and recurrent state as four-component rows for the numerical
    baseline.
    """

    direction_weights: Row  # Initial prompt-to-direction classifier.
    budget_weights: Row  # Readout of prior direction and accessible height.

    def embed_prefix(
        self, observation: Observation, prompt: Tokens, memory: PrefixMemory | None = None
    ) -> Prefix:
        """Append a state row to prompt and history tokens, masking it when the branch lacks state
        access.
        """
        past = memory.past_subtasks if memory else ()
        state = memory.state if memory else None
        text = (prompt,) + past
        values = tuple(v for item in text for v in (item.ids.data[0], 0, 0, 0))
        values += (0, *(state.data if state is not None else (0, 0, 0)))
        length = len(text) + 1
        valid = row(*(1 for _ in text), int(state is not None))
        return Prefix(Values((1, length, 4), values), valid, row(*range(length)))

    def prefill(self, prefix: Prefix, mask: MaskPlan) -> PrefixCache:
        """Use an identity projection for the single-layer numerical cache of shape [1,P,1,4]."""
        if mask != PREFIX_READ:
            raise ValueError("前缀权限错误")
        values = Values((1, prefix.hidden.shape[1], 1, 4), prefix.hidden.data)
        return PrefixCache((LayerKV(values, values),), prefix.valid)

    def generate_subtask(self, cache: PrefixCache, mask: MaskPlan, *, seed: int = 0) -> Tokens:
        """Predict the initial direction from the prompt and the next budget class from permitted
        history.
        """
        if mask != SUBTASK_READ:
            raise ValueError("高层权限错误")
        values = cache.layers[0].value.data
        if cache.valid.shape[1] == 2:
            score = dot(self.direction_weights, (1.0, float(values[0] == GO_UP)))
            return word(UP if score >= 0 else DOWN)
        z = values[-3:] if cache.valid.data[-1] else (0, 0, 0)
        score = dot(self.budget_weights, budget_features(values[-8], z))
        return word(WITHIN if score >= 0 else OVER)


@dataclass
class RouteExpert(ActionExpert):
    """Represent a scalar affine transport conditioned on the current skill and latent state."""

    first_weights: Row  # Direction-specific first-waypoint transport parameters.
    second_weights: Row  # State-conditioned continuation parameters.

    def embed_suffix(self, noisy_actions: Values, time: Values) -> Suffix:
        """Retain the noisy ordinate and normalized flow time as the two numerical suffix
        features.
        """
        s = time.data[0]
        return Suffix(Values((1, 1, 2), (noisy_actions.data[0], 1.0)), row(s, 1.0 - s))

    def velocity(
        self, cache: PrefixCache, suffix: Suffix, mask: MaskPlan, control_valid: Values
    ) -> Values:
        """Compute the analytic velocity of a fitted affine endpoint distribution for a negative
        Euler step.
        """
        if mask != ACTION_READ or control_valid.data != (1,) or cache.valid.shape != (1, 2):
            raise ValueError("低层只能读当前技能和连续状态")
        values = cache.layers[0].value.data
        skill = values[0]
        z = values[-3:] if cache.valid.data[-1] else (0, 0, 0)
        weights = self.first_weights if skill in (UP, DOWN) else self.second_weights
        mu = dot(weights[:-1], action_features(skill, z))
        # The final fitted coefficient is the nonnegative noise scale for this affine endpoint.
        sigma = max(0.0, weights[-1])
        s = suffix.time_condition.data[0]
        x = suffix.hidden.data[0]
        return ordinate(((1.0 - sigma) * x - mu) / (s + (1.0 - s) * sigma))


@dataclass
class RouteFlow(ConditionalFlow):
    """Use uniform scalar noise for the numerical route diagnostic, separate from neural Gaussian
    sampling.
    """

    draw: Callable[[int], float]  # Seeded scalar noise generator for the geometric diagnostic.

    def initial_noise(self, control_valid: Tensor, seed: int) -> Values:
        """Draw one seeded scalar for the single active control channel."""
        return ordinate(self.draw(seed))

    def batch_time(self, batch: int, s: float) -> Values:
        """Return a positive scalar query time for one example, excluding the zero endpoint."""
        if batch != 1 or not 0.0 < s <= 1.0:
            raise ValueError("积分时刻或批量错误")
        return Values((1,), (s,))

    def euler_step(self, x: Values, velocity: Values, dt: float) -> Values:
        """Update the scalar ordinate by the signed step size times the predicted velocity."""
        return ordinate(x.data[0] + dt * velocity.data[0])
