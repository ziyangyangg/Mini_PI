"""Inspect the original scheduling interface with shape-only objects. Run monitor_network.py for
numerical checks.
"""

from __future__ import annotations

from typing import NamedTuple
from unittest.mock import create_autospec

from mini_pi.action_expert import Suffix
from mini_pi.flow_matching import FlowPair
from mini_pi.layers.attention_mask import (
    ACTION_READ,
    FAST_READ,
    PREFIX_READ,
    SUBTASK_READ,
)
from mini_pi.mini_pi_config import MiniPiConfig
from mini_pi.mini_pi_policy import MiniPi
from mini_pi.tensor_contracts import (
    LayerKV,
    Observation,
    Prefix,
    PrefixCache,
    Question,
    Tokens,
    TrainingWindow,
)
from mini_pi.training_objectives import Stage


class ShapeOnly(NamedTuple):
    """Represent a tensor by its axis sizes without allocating data or computing predictions."""

    shape: tuple[int, ...]  # Axis lengths only. No backing storage.


def token_slots(batch: int, length: int) -> Tokens:
    """Create matching token-ID and validity shapes for a batch with a fixed sequence capacity."""
    return Tokens(ShapeOnly((batch, length)), ShapeOnly((batch, length)))


def example_window(c: MiniPiConfig, batch: int = 1) -> TrainingWindow:
    """Build one shape-only demonstration with observations, teacher skills and a masked action
    chunk.
    """
    # This shape trace allocates neither pixels nor parameters.
    size = c.image_size
    obs = Observation(
        rgb=ShapeOnly((batch, c.cameras, size, size, 3)),
        camera_valid=ShapeOnly((batch, c.cameras)),
        state=ShapeOnly((batch, c.state_dim)),
        state_valid=ShapeOnly((batch, c.state_dim)),
        control_valid=ShapeOnly((batch, c.action_dim)),
    )
    return TrainingWindow(
        Question(obs, token_slots(batch, c.goal_tokens)),
        token_slots(batch, c.subtask_tokens),
        ShapeOnly((batch, c.horizon, c.action_dim)),
        ShapeOnly((batch, c.horizon)),
    )


def inspection_policy(c: MiniPiConfig, batch: int = 1) -> MiniPi:
    """Wrap the real policy scheduler in test doubles for the numerical kernels."""
    model = MiniPi(c)
    model.vlm = create_autospec(model.vlm, spec_set=True)
    model.expert = create_autospec(model.expert, spec_set=True)
    model.fast = create_autospec(model.fast, spec_set=True)
    model.flow = create_autospec(model.flow, spec_set=True)
    model.objectives = create_autospec(model.objectives, spec_set=True)

    def prefix_slots(observation, prompt, memory=None):
        """Describe the concatenated prefix after image, state and prompt embedding."""
        if observation.rgb.shape != (batch, c.cameras, c.image_size, c.image_size, 3):
            raise ValueError("图像接口与配置不一致")
        if prompt.ids.shape != prompt.valid.shape or prompt.ids.shape[0] != batch:
            raise ValueError("提示 ID 和掩码必须同形且批量正确")
        length = c.prefix_length(prompt.ids.shape[1])
        if memory is not None:
            length += sum(item.ids.shape[1] for item in memory.past_subtasks)
            length += int(memory.state is not None)
        return Prefix(
            ShapeOnly((batch, length, c.language_width)),
            ShapeOnly((batch, length)),
            ShapeOnly((batch, length)),
        )

    def cache_slots(prefix, mask):
        """Allocate placeholder keys and values at each layer with a single shared key/value head."""
        if mask != PREFIX_READ:
            raise ValueError("前缀不能读取后缀")
        dims = (batch, prefix.hidden.shape[1], 1, c.head_dim)
        layers = tuple(LayerKV(ShapeOnly(dims), ShapeOnly(dims)) for _ in range(c.layers))
        return PrefixCache(layers, prefix.valid)

    def teacher_scores(cache, target, mask):
        """Return the expected batch, target length and vocabulary size of teacher-forced scores."""
        vocab = {SUBTASK_READ: c.text_vocab, FAST_READ: c.fast_vocab}[mask]
        return ShapeOnly((*target.ids.shape, vocab))

    def suffix_slots(noisy_actions, time):
        """Describe the per-step action features and the shared flow-time embedding."""
        if noisy_actions.shape != (batch, c.horizon, c.action_dim) or time.shape != (batch,):
            raise ValueError("动作块或流时间维度不一致")
        return Suffix(
            ShapeOnly((batch, c.horizon, c.expert_width)), ShapeOnly((batch, c.expert_width))
        )

    model.vlm.embed_prefix.side_effect = prefix_slots
    model.vlm.prefill.side_effect = cache_slots
    model.vlm.teacher_logits.side_effect = teacher_scores
    model.vlm.generate_subtask.return_value = token_slots(batch, c.subtask_tokens)
    model.fast.encode.return_value = token_slots(batch, c.fast_tokens)
    action = ShapeOnly((batch, c.horizon, c.action_dim))
    model.flow.training_pair.return_value = FlowPair(action, ShapeOnly((batch,)), action)
    model.flow.initial_noise.return_value = action
    model.flow.batch_time.return_value = ShapeOnly((batch,))
    model.flow.euler_step.return_value = action
    model.expert.embed_suffix.side_effect = suffix_slots
    model.expert.velocity.return_value = action
    model.objectives.cross_entropy.return_value = ShapeOnly(())
    model.objectives.flow_error.return_value = ShapeOnly(())
    model.objectives.combine.return_value = ShapeOnly(())
    return model


def main() -> None:
    """Print the shape trace for pretraining, post-training and inference."""
    config = MiniPiConfig()
    sample = example_window(config)
    model = inspection_policy(config)
    decision = model.decide(sample.question, seed=7)
    high, low = model.vlm.prefill.call_args_list
    cache = model.expert.velocity.call_args_list[0].args[0]
    print("Mini π₀.₅  |  框架预览  |  形状替身，无数值计算、无训练")
    print("输入图像", sample.question.observation.rgb.shape)
    print("高层前缀", high.args[0].hidden.shape, "→ 子任务", decision.subtask.ids.shape)
    print("低层前缀", low.args[0].hidden.shape, "→ 单层 K", cache.layers[0].key.shape)
    print("专家调用", model.expert.velocity.call_count, "次 → 动作块", decision.actions.shape)
    print("采样期间 FAST 编码", model.fast.encode.call_count, "次")
    for stage in Stage:
        trial = inspection_policy(config)
        trial.compute_loss(sample, stage, seed=7)
        print(
            stage.value,
            "文本与 FAST 监督",
            trial.vlm.teacher_logits.call_count,
            "次，流监督",
            trial.objectives.flow_error.call_count,
            "次",
        )
    for plan in (PREFIX_READ, SUBTASK_READ, FAST_READ, ACTION_READ):
        keys = " ".join(key.value for key in plan.keys)
        print(
            plan.query.value, "可读取", keys, "（本段因果）" if plan.causal_self else "（本段双向）"
        )


if __name__ == "__main__":
    main()
