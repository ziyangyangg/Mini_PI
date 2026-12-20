"""Separate simulator observations and closed-loop action execution from the course sampler."""

from __future__ import annotations

from dataclasses import dataclass

from .autodiff import np
from .episode_data import TrainingStatistics, normalize
from .mini_pi_policy import MiniPi
from .tensor_contracts import Decision, Observation, Question


@dataclass(frozen=True)
class Execution:
    """Record a policy decision, the executed prefix length, new observation and termination flag."""

    decision: Decision  # Original predicted skill and full action chunk.
    executed_rows: int  # Number of rows actually consumed by the simulator.
    next_observation: Observation  # Observation after the last executed command.
    environment_done: bool  # True after either task termination or time truncation.


class RobotAdapter:
    """Adapt the original Reacher simulator to the policy using frozen training statistics."""

    def __init__(self, env, stats):
        """Keep the caller-owned environment and the normalization bounds for this robot."""
        self.env, self.stats = env, stats
        self.state = None
        self.ended = False

    def reset(self, seed):
        """Reset the simulator with a reproducible seed and capture the initial observation."""
        self.state, _ = self.env.reset(seed=seed)
        self.ended = False
        return self.observe()

    def observe(self):
        """Read the current RGB frame, normalized robot state and available motor channels."""
        if self.state is None:
            raise RuntimeError("请先重置环境")
        state = normalize(self.state, self.stats.state_low, self.stats.state_high)[None, :]
        return Observation(
            self.env.render()[None, None],
            np.ones((1, 1), bool),
            state,
            np.ones_like(state, bool),
            np.ones((1, len(self.stats.action_low)), bool),
        )

    def execute(self, actions, rows, stats):
        """Invert action normalization, clip native commands and stop immediately at an
        environment boundary.
        """
        if (
            self.ended
            or self.state is None
            or not 1 <= rows <= actions.shape[1]
            or actions.shape[0] != 1
        ):
            raise ValueError("无效的执行请求")
        # Invert the frozen training quantiles before applying the simulator's native actuator
        # limits.
        controls = stats.action_low + (np.clip(actions[0, :rows], -1, 1) + 1) * 0.5 * (
            stats.action_high - stats.action_low
        )
        space = self.env.action_space
        if not np.isfinite(controls).all() or controls.shape[1:] != space.shape:
            raise ValueError("控制值非有限或通道错误")
        for i, command in enumerate(controls, 1):
            self.state, _, done, limit, _ = self.env.step(np.clip(command, space.low, space.high))
            self.ended = bool(done or limit)
            if self.ended:
                return i, True
        return rows, False


def replan(
    model: MiniPi, question: Question, previous: Decision | None, refresh_subtask: bool, seed: int
) -> Decision:
    """Refresh the high-level skill when requested or reuse it with a fresh observation for new
    actions.
    """
    if previous is None or refresh_subtask:
        return model.decide(question, seed)
    actions = model.sample_actions(question.observation, previous.subtask, seed)
    return Decision(previous.subtask, actions)


def execute_chunk(
    adapter: RobotAdapter, decision: Decision, rows: int, stats: TrainingStatistics
) -> Execution:
    """Execute a prefix of the predicted chunk and capture feedback before making the next
    decision.
    """
    if not 1 <= rows <= decision.actions.shape[1]:
        raise ValueError("执行行数超出当前动作块")
    count, done = adapter.execute(decision.actions, rows, stats)
    return Execution(decision, count, adapter.observe(), done)
