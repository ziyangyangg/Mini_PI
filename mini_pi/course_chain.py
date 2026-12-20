"""Generate and check complete course reasoning chains from the initial question alone."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator

from .latent_dynamics import (
    ConditionedWindow,
    LatentAccess,
    LatentContext,
    LatentDynamics,
)
from .mini_pi_policy import MiniPi
from .tensor_contracts import Decision, Question, Tensor, Tokens, TrainingWindow


class Experiment(Enum):
    """Select A (hidden height), B (discrete), C (visible height) or D (recurrent state
    diagnostic).
    """

    BASELINE = "A"
    DISCRETE = "B"
    FEEDBACK = "C"
    LATENT = "D"


@dataclass(frozen=True)
class ChainStep:
    """Record one generated skill, action, result and stop flag, with optional pre- and
    post-transition states.
    """

    decision: Decision  # Skill tokens and the action generated for this step.
    result: Tensor  # [1,R] Public result vector decoded after this action.
    stop: bool  # True only if this step predicts termination.
    state_before: Tensor | None = None  # Latent state at decision time.
    state_after: Tensor | None = None  # Updated state for the readout and stop head.


@dataclass(frozen=True)
class Chain:
    """Store one attempt. An exhausted step budget leaves the answer unset."""

    steps: tuple[ChainStep, ...]  # Generated steps in causal order.
    answer: Tensor | None  # [1,Y] Final output, absent when the step budget expires.


@dataclass(frozen=True)
class VisibleStep:
    """Expose a skill and an optional result to the next decision while withholding past actions."""

    subtask: Tokens  # Past discrete choice, retained under both A and C.
    result: Tensor | None  # Optional signed coordinate and height exposed to the next head.


def visible_step(decision: Decision, result: Tensor, setting: Experiment) -> VisibleStep:
    """Construct the A/C comparison by exposing the result only in C and never exposing teacher
    state.
    """
    if setting not in (Experiment.BASELINE, Experiment.FEEDBACK):
        raise ValueError("仅 A 和 C 组使用结果槽对照")
    return VisibleStep(decision.subtask, result if setting is Experiment.FEEDBACK else None)


@dataclass
class CourseChainModel:
    """Connect single-question decoding to the route heads or the optional recurrent dynamics
    model.
    """

    policy: MiniPi  # High-level decoder and low-level action sampler.
    dynamics: LatentDynamics | None = None  # Optional transition and readout model used in D.
    access: LatentAccess = LatentAccess()  # Permission switches for the two state readers.
    route_heads: object | None = None  # Budget, stop and length heads for neural A, B and C.

    def require_dynamics(self) -> LatentDynamics:
        """Require a fitted transition model for operations that read or advance a latent state."""
        if self.dynamics is None:
            raise ValueError("递推采样需要显式传入已配置的状态转移和读出模型")
        return self.dynamics

    def start_context(self, question: Question) -> LatentContext:
        """Initialize the recurrent state from the public observation with an empty skill history."""
        z = self.require_dynamics().initialize(question.observation)
        if z.shape != (1, self.policy.config.latent_dim):
            raise ValueError("单题初始状态的形状应为 [1,latent_dim]")
        return LatentContext(z, access=self.access)

    def teacher_contexts(self, question: Question, target: Chain) -> Iterator[LatentContext]:
        """Yield each pre-step context using only earlier teacher decisions from the
        demonstration.
        """
        current = self.start_context(question)
        for k, step in enumerate(target.steps):
            yield current
            if k + 1 < len(target.steps):
                current = current.advance(
                    self.require_dynamics(), step.decision, question.observation.control_valid
                )

    def teacher_windows(
        self, question: Question, target: Chain, time_masks: tuple[Tensor, ...]
    ) -> Iterator[ConditionedWindow]:
        """Pair each supervised window with its causal context and the validity mask for its
        action rows.
        """
        if len(time_masks) != len(target.steps):
            raise ValueError("每步都需要一份对应的有效时间掩码")
        contexts = self.teacher_contexts(question, target)
        for step, valid, context in zip(target.steps, time_masks, contexts):
            decision = step.decision
            window = TrainingWindow(question, decision.subtask, decision.actions, valid)
            yield ConditionedWindow(window, context)

    def generate_latent(self, question: Question, seed: int) -> Chain:
        """Sample skills and actions from the current state, then predict the result and stop
        after one transition.
        """
        current = self.start_context(question)
        dynamics = self.require_dynamics()
        steps = []
        for k in range(self.policy.config.chain_limit):
            decision = self.policy.decide(question, seed + 2 * k, context=current)
            # The state clock advances once per complete decision, never inside the flow
            # integration.
            updated = current.advance(dynamics, decision, question.observation.control_valid)
            result = dynamics.read_result(updated.state)
            stop = dynamics.should_stop(updated.state)
            if result.shape != (1, self.policy.config.result_dim) or type(stop) is not bool:
                raise ValueError("连续读出必须为 [1,R]，终止位必须为布尔值")
            steps.append(ChainStep(decision, result, stop, current.state, updated.state))
            if stop:
                answer = dynamics.answer(updated.state)
                if answer.shape != (1, self.policy.config.answer_dim):
                    raise ValueError("答案维度与配置不一致")
                return Chain(tuple(steps), answer)
            current = updated
        return Chain(tuple(steps), None)

    def require_heads(self):
        """Require trained route heads before computing any task-specific scores."""
        if self.route_heads is None:
            raise RuntimeError("请先加载课程神经头，全离散模型也需单独权重")
        return self.route_heads

    def next_subtask(self, question: Question, history: tuple[VisibleStep, ...]) -> Tokens:
        """Use the allowed history to select a budget branch. Only EXIT is allowed after a
        continuation.
        """
        from .autodiff import np
        from .route_dynamics import OVER, UP, WITHIN, word

        if not history:
            return self.policy.predict_subtask(question)
        heads = self.require_heads()
        if len(history) > 1:
            return word(7)
        p, b = question.observation.state.data
        first = history[0]
        h = first.result.data[1] if first.result is not None else 0.0
        sign = 1 if first.subtask.ids.data[0] == UP else -1
        score = heads.budget(*(np.array([x]) for x in (p, b, sign, h))).data[0, 0]
        return word(WITHIN if score >= 0 else OVER)

    def predict_result(
        self, question: Question, history: tuple[ChainStep, ...], decision: Decision, seed: int
    ) -> Tensor:
        """Convert a normalized waypoint into its signed ordinate and absolute height in task
        units.
        """
        from .route_dynamics import row

        y = decision.actions.data[0] * 1.25
        return row(y, abs(y))

    def predict_stop(self, question: Question, history: tuple[VisibleStep, ...]) -> bool:
        """Predict termination from the most recent skill without consulting the target chain
        length.
        """
        code = history[-1].subtask.ids.data[0]
        return bool(self.require_heads().termination([code]).data[0, 0] >= 0)

    def predict_answer(self, question: Question, steps: tuple[ChainStep, ...]) -> Tensor:
        """Decode the length head after stopping, returning physical units or an integer grid
        code.
        """
        from .autodiff import np
        from .route_dynamics import row

        heads = self.require_heads()
        # Group B stores grid indices. Both continuous groups keep the readout in task units.
        scale = 200 if heads.setting == "B" else 1
        p = np.array([question.observation.state.data[0]])
        h = np.array([steps[-1].result.data[1] / scale])
        length = float(4.83 + heads.terminal(p, h).data[0, 0] / 3)
        return row(round(length * 200) if scale == 200 else length)

    def _neural_route(self, question, seed):
        """Call the same neural sampler as batch evaluation using an unencoded public route
        question.
        """
        from .autodiff import np
        from .neural_route import sample_route, to_chain

        heads = self.require_heads()
        if question.goal.ids.data != (8,) or question.observation.state_valid.data != (1, 1):
            raise ValueError("课程入口要求公开的原始绕障题面")
        p, b = question.observation.state.data
        rows, _ = sample_route(self.policy, heads, np.asarray([p]), np.asarray([b]), [seed])
        return to_chain(rows[0], heads.setting == "B")

    def generate_discrete(self, question: Question, seed: int) -> Chain:
        """Check that group B uses a categorical checkpoint before generating its fully discrete
        chain.
        """
        if self.require_heads().setting != "B":
            raise ValueError("全离散组权重不匹配")
        return self._neural_route(question, seed)

    def supervised_loss(self, question: Question, target: Chain, setting: Experiment) -> Tensor:
        """Sum supervised budget, stop and answer losses for one physical-unit demonstration."""
        from .autodiff import np
        from .route_dynamics import WITHIN

        heads = self.require_heads()
        if (
            setting.value != heads.setting
            or len(target.steps) not in (2, 3)
            or target.answer is None
        ):
            raise ValueError("不完整或模型设置不匹配")
        p, b = question.observation.state.data
        y = target.steps[0].result.data[0]
        args = (
            p,
            b,
            1 if y > 0 else -1,
            abs(y),
            target.steps[1].decision.subtask.ids.data[0] == WITHIN,
            target.answer.data[0],
        )
        return sum(heads.losses(*(np.asarray([x]) for x in args)))

    def generate(self, question: Question, setting: Experiment, seed: int) -> Chain:
        """Generate a complete chain for one question and only emit an answer after a predicted
        stop.
        """
        if question.goal.ids.shape[0] != 1:
            raise ValueError("整链检查按单题调用")
        if setting is Experiment.LATENT:
            return self.generate_latent(question, seed)
        if setting is Experiment.DISCRETE:
            return self.generate_discrete(question, seed)
        if setting not in (Experiment.BASELINE, Experiment.FEEDBACK):
            raise ValueError("未知课程设置")

        if self.route_heads is not None:
            if self.route_heads.setting != setting.value:
                raise ValueError("任务头设置不符")
            return self._neural_route(question, seed)
        steps: tuple[ChainStep, ...] = ()
        visible: tuple[VisibleStep, ...] = ()
        for k in range(self.policy.config.chain_limit):
            subtask = self.next_subtask(question, visible)
            actions = self.policy.sample_actions(question.observation, subtask, seed + 2 * k)
            decision = Decision(subtask, actions)
            result = self.predict_result(question, steps, decision, seed + 2 * k + 1)
            visible += (visible_step(decision, result, setting),)
            stop = self.predict_stop(question, visible)
            steps += (ChainStep(decision, result, stop),)
            if stop:
                return Chain(steps, self.predict_answer(question, steps))
        return Chain(steps, None)
