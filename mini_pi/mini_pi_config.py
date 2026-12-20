"""Configure the tensor dimensions and generation limits without allocating model weights."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MiniPiConfig:
    """Specify the vision, language and expert sizes and the capacities of each discrete or
    continuous stream.
    """

    cameras: int = 2  # V camera slots per observation.
    image_size: int = 32  # Side length of each square RGB frame in pixels.
    patch_size: int = 8  # Side length of one non-overlapping image patch in pixels.
    state_dim: int = 8  # S scalar state channels per observation.
    goal_tokens: int = 24  # Maximum token count for an instruction.
    subtask_tokens: int = 8  # Maximum tokens in the generated high-level skill.
    fast_tokens: int = 33  # Up to 4 x 8 unmerged coefficients plus EOS.
    text_vocab: int = 1024  # Number of instruction and skill token IDs.
    fast_vocab: int = 512  # Capacity for quantized actions, special IDs and merges.
    vision_width: int = 64  # Feature width inside the patch encoder.
    vision_layers: int = 2  # Number of per-view Transformer blocks.
    language_width: int = 128  # Feature width D of the shared multimodal prefix.
    expert_width: int = 64  # Feature width of the continuous action branch.
    layers: int = 3  # Paired language and action blocks, one cache per depth.
    query_heads: int = 4  # Number of queries sharing each key and value vector.
    head_dim: int = 32  # Width of one query head and the single shared key/value head.
    action_dim: int = 8  # A motor channels per control row.
    horizon: int = 4  # K control rows per predicted action chunk.
    flow_steps: int = 10  # Number of negative Euler updates used to sample one chunk.
    chain_limit: int = 6  # Maximum decisions per question. Reaching it cannot produce a stop token.
    latent_dim: int = 16  # Width of the optional recurrent state.
    result_dim: int = 4  # R entries in the verifiable per-step readout.
    answer_dim: int = 1  # Y scalar entries in the terminal answer.

    def __post_init__(self) -> None:
        """Reject nonpositive dimensions, incomplete patches and widths that cannot form frequency
        pairs.
        """
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("所有模型尺寸和预算都必须为正整数")
        if self.image_size % self.patch_size:
            raise ValueError("图像边长必须能被 patch_size 整除")
        if self.head_dim % 2 or self.expert_width % 2:
            raise ValueError("旋转编码和时间编码要求 head_dim 与 expert_width 为偶数")

    @property
    def image_tokens(self) -> int:
        """Count all image slots across views, including those masked out for unavailable cameras."""
        return self.cameras * (self.image_size // self.patch_size) ** 2

    def prefix_length(self, prompt_length: int) -> int:
        """Count prefix slots occupied by image patches, state channels and a prompt of the given
        length.
        """
        return self.image_tokens + self.state_dim + prompt_length
