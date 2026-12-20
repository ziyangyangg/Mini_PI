"""Score generated chains independently of training and retain malformed and incomplete attempts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .course_chain import Chain
from .route_checker import check_route, failed, number
from .tensor_contracts import Question


@dataclass(frozen=True)
class Verdict:
    """Track parsing, answer accuracy, chain validity, first failure, absolute error and
    generation cost.
    """

    parsed: bool  # Whether all expected output fields have valid types.
    answer_ok: bool  # Whether the absolute length error meets the tolerance.
    chain_ok: bool  # Whether the full path, branching and termination are valid.
    first_error: str | None  # Earliest detected failure category, if any.
    continuous_error: float | None  # Absolute length error in physical units when measurable.
    elapsed_seconds: float  # Time charged to this generation attempt.
    velocity_calls: int  # Number of velocity evaluations, zero for categorical sampling.

    @property
    def joint_success(self) -> bool:
        """Require a parseable output, a correct answer and a semantically valid complete chain."""
        return self.parsed and self.answer_ok and self.chain_ok


def check_prediction(
    question: Question, output: Chain | None, elapsed_seconds: float, velocity_calls: int
) -> Verdict:
    """Evaluate a continuous route against its own generated prefix, accepting multiple legal
    solutions.
    """
    return check_course_chain(question, output, elapsed_seconds, velocity_calls, discrete=False)


def check_course_chain(question, output, elapsed_seconds, velocity_calls, *, discrete):
    """Validate native A/B/C tensors and convert them to the record format expected by the
    geometry checker.
    """
    labels = {3: "UP", 4: "DOWN", 5: "WITHIN", 6: "OVER", 7: "EXIT"}
    result = failed("native_format")
    try:
        if (
            question.goal.ids.data != (8,)
            or question.goal.valid.data != (1,)
            or question.observation.state_valid.data != (1, 1)
        ):
            raise ValueError("只支持课程多解题面")
        spacing, budget = question.observation.state.data
        record = []
        for step in output.steps:
            decision = step.decision
            code = decision.subtask.ids.data[0]
            if (
                decision.subtask.valid.shape != (1, 1)
                or decision.subtask.valid.data != (1,)
                or type(decision.subtask.valid.data[0]) is not int
                or decision.subtask.ids.shape != (1, 1)
                or type(code) is not int
                or decision.actions.shape != (1, 1, 1)
                or not number(decision.actions.data[0], discrete)
                or step.result.shape != (1, 2)
            ):
                raise ValueError("技能、掩码或动作格式错误")
            # Restore physical y only for continuous actions. The checker interprets integer codes
            # itself.
            record.append(
                dict(
                    op=labels[code],
                    y=decision.actions.data[0] * (1 if discrete else 1.25),
                    result=list(step.result.data),
                    stop=step.stop,
                )
            )
        if output.answer.shape != (1, 1):
            raise ValueError("答案格式错误")
        result = check_route(
            spacing, budget, dict(steps=record, answer=output.answer.data[0]), discrete=discrete
        )
    except (KeyError, IndexError, AttributeError, ValueError, TypeError, OverflowError):
        pass
    return Verdict(
        result["parsed"],
        result["answer_ok"],
        result["chain_ok"],
        result["first_error"],
        result["error"],
        elapsed_seconds,
        velocity_calls,
    )


def summarize(records: Sequence[Verdict]) -> dict[str, float | None]:
    """Compute rates over all attempts and report the number of measurable absolute errors
    separately.
    """
    n = len(records)
    if not n:
        raise ValueError("空评测没有成功率")
    # Unparseable attempts stay in the rate denominator even when a length error is unavailable.
    errors = [r.continuous_error for r in records if r.continuous_error is not None]
    return dict(
        n=n,
        parsed=sum(r.parsed for r in records) / n,
        answer_ok=sum(r.answer_ok for r in records) / n,
        chain_ok=sum(r.chain_ok for r in records) / n,
        joint=sum(r.joint_success for r in records) / n,
        error_n=len(errors),
        mae=sum(errors) / len(errors) if errors else None,
        latency_ms=sum(r.elapsed_seconds for r in records) * 1000 / n,
        velocity_calls=sum(r.velocity_calls for r in records) / n,
    )
