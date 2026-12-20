"""Define read permissions and update order for the optional recurrent state used by experiment D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .tensor_contracts import Decision, Observation, Tensor, Tokens, TrainingWindow


@dataclass(frozen=True)
class LatentAccess:
    """Control high-level and action access independently while keeping the same state transition."""

    high: bool = True  # Allow the high-level skill decoder to see the current state.
    action: bool = True  # Allow the low-level action expert to see the same state.


@dataclass(frozen=True)
class PrefixMemory:
    """Carry a visible state [B,Z] and any permitted past skill tokens into prefix construction."""

    state: Tensor | None  # [B,Z] Optional recurrent state visible to this reader.
    past_subtasks: tuple[
        Tokens, ...
    ] = ()  # Earlier skills in chronological order for the high-level reader.


@dataclass(frozen=True)
class LatentContext:
    """Keep the state and discrete history that existed before the current decision was generated."""

    state: Tensor  # [B,Z] State immediately before the current decision.
    past_subtasks: tuple[
        Tokens, ...
    ] = ()  # Completed skills only, excluding the current prediction.
    access: LatentAccess = LatentAccess()  # Independent high-level and low-level permissions.

    def high_memory(self) -> PrefixMemory:
        """Expose permitted state and past skills to the planner while withholding previous
        actions.
        """
        return PrefixMemory(self.state if self.access.high else None, self.past_subtasks)

    def action_memory(self) -> PrefixMemory | None:
        """Give the action branch the current latent state only when its access switch is enabled."""
        return PrefixMemory(self.state) if self.access.action else None

    def advance(
        self, dynamics: LatentDynamics, decision: Decision, control_valid: Tensor
    ) -> LatentContext:
        """Advance once after a complete action chunk and append the generated skill to the
        history.
        """
        state = dynamics.transition(self.state, decision, control_valid)
        if state.shape != self.state.shape:
            raise ValueError("状态转移前后的批量和隐空间宽度必须相同")
        return LatentContext(state, self.past_subtasks + (decision.subtask,), self.access)


@dataclass(frozen=True)
class ConditionedWindow:
    """Pair a demonstration with the state available before its first control is taken."""

    window: TrainingWindow  # Teacher actions and labels of the current step.
    context: LatentContext  # Information available before those targets were observed.


class LatentDynamics(Protocol):
    """Define the recurrent interface implemented by the small route dynamics model."""

    def initialize(self, observation: Observation) -> Tensor:
        """Encode the initial observation into state [B,Z] without consulting future frames or
        labels.
        """
        ...

    def transition(self, state: Tensor, decision: Decision, control_valid: Tensor) -> Tensor:
        """Predict the next state from the preceding state, the generated decision and control
        availability.
        """
        ...

    def read_result(self, state: Tensor) -> Tensor:
        """Decode a verifiable result [B,R] from the updated state."""
        ...

    def should_stop(self, state: Tensor) -> bool:
        """Read the learned stop flag from the updated state."""
        ...

    def answer(self, state: Tensor) -> Tensor:
        """Read a final answer [B,Y] only for a state at which the policy has stopped."""
        ...
