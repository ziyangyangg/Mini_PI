"""Define the two training stages, masked discrete losses and conditional velocity regression."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .autodiff import Value, np, value
from .tensor_contracts import Tensor, Tokens


class Stage(Enum):
    """Choose between discrete-only pretraining and joint post-training with an action expert."""

    PRETRAIN = "pretrain"
    POSTTRAIN = "posttrain"


@dataclass(frozen=True)
class LossTerms:
    """Report scalar skill, action code and optional flow losses alongside the differentiable
    total.
    """

    subtask: Tensor  # Mean negative log probability of valid skill tokens.
    fast: Tensor  # Mean negative log probability of valid action codes.
    flow: Tensor | None  # Optional masked mean squared velocity error.
    total: Tensor  # Differentiable scalar used for backpropagation.


class Objectives:
    """Normalize each training objective by its own count of valid supervised elements."""

    def cross_entropy(self, logits: Tensor, target: Tokens) -> Tensor:
        """Compute stable cross-entropy over valid target IDs and attach the exact logit gradient."""
        x = value(logits)
        mask = np.asarray(target.valid, bool)
        labels = np.where(mask, target.ids, 0)
        if (
            x.shape[:-1] != mask.shape
            or mask.sum() == 0
            or np.any(labels < 0)
            or np.any(labels >= x.shape[-1])
        ):
            raise ValueError("标签越界、空监督或维数错误")
        flat = x.data.reshape(-1, x.shape[-1])
        # Subtract a row maximum before exponentiation. The target class probability is unchanged.
        shifted_logits = flat - flat.max(axis=-1, keepdims=True)
        exponentials = np.exp(shifted_logits)
        partition = exponentials.sum(axis=1, keepdims=True)
        target_indices = np.arange(len(flat)), labels.reshape(-1)
        loss = (
            (np.log(partition[:, 0]) - shifted_logits[target_indices]) * mask.ravel()
        ).sum() / mask.sum()
        # The logit gradient is softmax minus the target indicator, averaged over valid labels.
        grad = exponentials / partition
        grad[target_indices] -= 1
        grad *= mask.reshape(-1, 1) / mask.sum()
        return Value(loss, edges=((x, lambda g: grad.reshape(x.shape) * g),))

    def flow_error(
        self, predicted: Tensor, target: Tensor, time_valid: Tensor, control_valid: Tensor
    ) -> Tensor:
        """Average squared velocity errors only over the intersection of valid time steps and
        motor channels.
        """
        # Broadcast [B,K,1] and [B,1,A] into the joint [B,K,A] supervision mask.
        active = time_valid[:, :, None] & control_valid[:, None, :]
        valid_count = int(active.sum())
        if valid_count == 0 or active.shape != predicted.shape or predicted.shape != target.shape:
            raise ValueError("没有有效速度监督或形状错误")
        masked_error = (value(predicted) - target) * active
        return (masked_error * masked_error).sum() / valid_count

    def combine(self, text: Tensor, fast: Tensor, flow: Tensor | None, alpha: float) -> Tensor:
        """Add skill and action-code losses and weight the optional velocity loss by alpha."""
        return text + fast if flow is None else text + fast + flow * alpha
