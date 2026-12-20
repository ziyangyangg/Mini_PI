"""Connect skill prediction, action token supervision and continuous action generation in a single
policy.
"""

from __future__ import annotations

from .action_expert import ActionExpert
from .fast_action_codec import FastActionCodec
from .flow_matching import ConditionalFlow
from .latent_dynamics import LatentContext, PrefixMemory
from .layers.attention_mask import ACTION_READ, FAST_READ, PREFIX_READ, SUBTASK_READ
from .mini_pi_config import MiniPiConfig
from .parameters import Parameters
from .tensor_contracts import (
    Decision,
    Observation,
    PrefixCache,
    Question,
    Tensor,
    Tokens,
    TrainingWindow,
)
from .training_objectives import LossTerms, Objectives, Stage
from .vision_language import VisionLanguage


class MiniPi:
    """Use one vision-language backbone for goal-to-skill and observation-plus-skill conditioning."""

    def __init__(self, config: MiniPiConfig) -> None:
        """Assemble policy components without allocating weights until the training stage is
        selected.
        """
        self.config = config
        self.vlm = VisionLanguage(config)
        self.fast = FastActionCodec(config)
        self.expert = ActionExpert(config)
        self.flow = ConditionalFlow(config)
        self.objectives = Objectives()

    def initialize(self, stage: Stage, seed: int) -> None:
        """Create the backbone from a seed and retain it when adding the independently initialized
        action expert.
        """
        if not isinstance(stage, Stage):
            raise ValueError("未知的训练阶段")
        if stage == Stage.PRETRAIN or not hasattr(self, "parameters"):
            self.parameters = Parameters(seed)
            self.vlm.build(self.parameters)
            self.expert = ActionExpert(self.config)
        if stage == Stage.POSTTRAIN and not hasattr(self.expert, "blocks"):
            # The expert has a separate initialization stream so adding it leaves the learned
            # backbone intact.
            extra = Parameters(seed + 101)
            self.expert.build(extra)
            self.parameters.items.update(extra.items)
        self.stage = stage

    def named_parameters(self, stage: Stage) -> dict[str, Tensor]:
        """Return each named parameter once, excluding the expert during discrete pretraining."""
        if not hasattr(self, "parameters"):
            raise ValueError("须先初始化神经参数")
        return {
            k: v
            for k, v in self.parameters.items.items()
            if stage == Stage.POSTTRAIN or not k.startswith("expert.")
        }

    def cache_prefix(
        self, observation: Observation, prompt: Tokens, memory: PrefixMemory | None = None
    ) -> PrefixCache:
        """Build per-layer condition keys and values for a fixed observation, prompt and optional
        memory.
        """
        if memory is not None and memory.state is not None:
            expected = (prompt.ids.shape[0], self.config.latent_dim)
            if memory.state.shape != expected:
                raise ValueError(f"连续状态应为 {expected}，实际为 {memory.state.shape}")
        if memory is None:
            prefix = self.vlm.embed_prefix(observation, prompt)
        else:
            prefix = self.vlm.embed_prefix(observation, prompt, memory=memory)
        return self.vlm.prefill(prefix, PREFIX_READ)

    def predict_subtask(
        self, question: Question, *, seed: int = 0, context: LatentContext | None = None
    ) -> Tokens:
        """Decode a skill from the current observation, goal and any permitted history."""
        memory = context.high_memory() if context is not None else None
        high = self.cache_prefix(question.observation, question.goal, memory)
        return self.vlm.generate_subtask(high, SUBTASK_READ, seed=seed)

    def predict_velocity(
        self, cache: PrefixCache, x: Tensor, time: Tensor, control_valid: Tensor
    ) -> Tensor:
        """Predict a velocity [B,K,A] from fixed condition keys, noisy controls and one flow time
        per example.
        """
        suffix = self.expert.embed_suffix(x, time)
        return self.expert.velocity(cache, suffix, ACTION_READ, control_valid)

    def compute_loss(
        self,
        window: TrainingWindow,
        stage: Stage,
        seed: int,
        *,
        context: LatentContext | None = None,
    ) -> LossTerms:
        """Train the high-level skill and low-level codes, adding velocity loss only during
        post-training.
        """
        if not isinstance(stage, Stage):
            raise ValueError("必须指定预训练或后训练")
        question = window.question
        observation = question.observation

        # The planner learns from the goal. The action branch conditions on the demonstrated skill.
        high_memory = context.high_memory() if context is not None else None
        low_memory = context.action_memory() if context is not None else None
        goal_cache = self.cache_prefix(observation, question.goal, high_memory)
        skill_logits = self.vlm.teacher_logits(goal_cache, window.subtask, SUBTASK_READ)
        text_loss = self.objectives.cross_entropy(skill_logits, window.subtask)

        skill_cache = self.cache_prefix(observation, window.subtask, low_memory)
        labels = self.fast.encode(window.actions, window.time_valid, observation.control_valid)
        code_logits = self.vlm.teacher_logits(skill_cache, labels, FAST_READ)
        fast_loss = self.objectives.cross_entropy(code_logits, labels)

        # Reuse the low-level prefix before any teacher action codes enter the decoder.
        flow_loss = None
        if stage is Stage.POSTTRAIN:
            pair = self.flow.training_pair(
                window.actions, window.time_valid, observation.control_valid, seed
            )
            velocity = self.predict_velocity(
                skill_cache, pair.noisy, pair.time, observation.control_valid
            )
            flow_loss = self.objectives.flow_error(
                velocity, pair.target_velocity, window.time_valid, observation.control_valid
            )

        # Each loss is already averaged over its own valid elements. Only flow gets the factor of
        # ten.
        flow_weight = 0.0 if stage is Stage.PRETRAIN else 10.0
        total = self.objectives.combine(text_loss, fast_loss, flow_loss, flow_weight)
        return LossTerms(text_loss, fast_loss, flow_loss, total)

    def sample_actions(
        self,
        observation: Observation,
        subtask: Tokens,
        seed: int,
        *,
        context: LatentContext | None = None,
    ) -> Tensor:
        """Integrate a Gaussian chunk from time one to zero with one fixed low-level prefix cache."""
        memory = context.action_memory() if context is not None else None
        cache = self.cache_prefix(observation, subtask, memory)
        # Start at time one and integrate toward the clean chunk at time zero with a negative
        # step.
        chunk = self.flow.initial_noise(observation.control_valid, seed)
        steps = self.config.flow_steps
        for i in range(steps):
            flow_time = self.flow.batch_time(chunk.shape[0], 1.0 - i / steps)
            velocity = self.predict_velocity(cache, chunk, flow_time, observation.control_valid)
            chunk = self.flow.euler_step(chunk, velocity, dt=-1.0 / steps)
        return chunk

    def decide(
        self, question: Question, seed: int, *, context: LatentContext | None = None
    ) -> Decision:
        """Generate a skill first and condition the action sampler on that prediction using the
        same initial state.
        """
        subtask = self.predict_subtask(question, seed=seed, context=context)
        actions = self.sample_actions(question.observation, subtask, seed, context=context)
        return Decision(subtask, actions)
