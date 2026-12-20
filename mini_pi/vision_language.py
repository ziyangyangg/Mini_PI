"""Encode images, quantized states and prompts and decode shifted skill or action tokens."""

from __future__ import annotations

from dataclasses import dataclass

from .autodiff import array, concatenate, np
from .layers.attention_mask import FAST_READ, PREFIX_READ, SUBTASK_READ, segment_mask
from .layers.linear_and_embedding import embedding, linear
from .layers.normalization_and_regularization import rms_norm
from .layers.position_and_time import token_positions
from .layers.transformer_block import transformer_block
from .mini_pi_config import MiniPiConfig
from .tensor_contracts import Prefix, PrefixCache, Tokens


@dataclass
class VisionLanguage:
    """Share backbone blocks between prompts and tie each token embedding to its output
    projection.
    """

    config: MiniPiConfig  # Image layout, vocabulary sizes and Transformer dimensions.

    def build(self, parameters):
        """Allocate patch and positional parameters, vision and language blocks and three lookup
        tables.
        """
        config, allocate = self.config, parameters.param
        vision_width, text_width, grid_size = (
            config.vision_width,
            config.language_width,
            config.image_size // config.patch_size,
        )
        self.patch = allocate("vision.patch", 3 * config.patch_size**2, vision_width)
        # Broadcast independent row, column and camera embeddings across the patch grid.
        self.rows = allocate("vision.row", grid_size, 1, vision_width, scale=0.2)
        self.cols = allocate("vision.column", 1, grid_size, vision_width, scale=0.2)
        self.views = allocate("vision.view", config.cameras, 1, vision_width, scale=0.2)
        self.vision = [
            parameters.block(
                f"vision.{i}", vision_width, config.query_heads, config.head_dim, "vision"
            )
            for i in range(config.vision_layers)
        ]
        self.align = allocate("vision.align", vision_width, text_width)
        self.words = allocate("language.words", config.text_vocab, text_width)
        self.symbols = allocate("language.codes", config.fast_vocab, text_width)
        self.states = allocate("language.state", 256, text_width)
        self.latent = allocate("language.latent", config.latent_dim, text_width)
        self.blocks = [
            parameters.block(
                f"language.{i}", text_width, config.query_heads, config.head_dim, "text"
            )
            for i in range(config.layers)
        ]
        self.final = allocate("language.final.scale", text_width, fill=1)

    def patchify(self, rgb):
        """Convert channel-last RGB bytes to non-overlapping patches in row-major order with
        values in [-1,1].
        """
        config = self.config
        batch_size, views, height, width, channels = rgb.shape
        if (views, height, width, channels) != (
            config.cameras,
            config.image_size,
            config.image_size,
            3,
        ):
            raise ValueError("相机几何不符")
        patch_size = config.patch_size
        pixels = np.asarray(rgb, dtype="f") / 127.5 - 1
        return (
            pixels.reshape(
                batch_size,
                views,
                height // patch_size,
                patch_size,
                width // patch_size,
                patch_size,
                channels,
            )
            .swapaxes(3, 4)
            .reshape(batch_size, views, -1, patch_size * patch_size * channels)
        )

    def encode_images(self, patches):
        """Attend within each camera independently, then concatenate views and project to the
        language width.
        """
        batch_size, views, patch_count, _ = patches.shape
        config = self.config
        hidden = (
            linear(patches, self.patch)
            + (self.rows + self.cols).reshape(1, 1, patch_count, -1)
            + self.views
        )
        # Fold views into the batch only during vision attention. Each camera keeps its own patch
        # grid.
        hidden = hidden.reshape(batch_size * views, patch_count, config.vision_width)
        positions = np.broadcast_to(np.arange(patch_count), (batch_size * views, patch_count))
        mask = np.ones((batch_size * views, patch_count, patch_count), bool)
        for w in self.vision:
            hidden, _ = transformer_block(hidden, positions, mask, w)
        return linear(hidden.reshape(batch_size, views * patch_count, -1), self.align)

    def encode_state(self, state, valid):
        """Round normalized state values to 256 bins using a separate state embedding table."""
        valid = np.asarray(valid, bool)
        z = np.clip(np.where(valid, state, 0), -1.0, 1.0)
        return Tokens(np.rint((z + 1) * 127.5).astype(int), valid)

    def embed_prefix(self, observation, prompt, memory=None):
        """Join available views, state tokens, prompt, permitted history and an optional projected
        latent state.
        """
        if not hasattr(self, "blocks"):
            raise RuntimeError("请先初始化网络或加载参数")
        obs = observation
        visual_tokens = self.encode_images(self.patchify(obs.rgb))
        # Expand a missing-camera flag over all of that camera's patches.
        view_mask = np.repeat(
            obs.camera_valid, self.config.image_tokens // self.config.cameras, axis=1
        )
        state_tokens = self.encode_state(obs.state, obs.state_valid)
        parts = [visual_tokens, embedding(state_tokens.ids, self.states)]
        masks = [view_mask, state_tokens.valid]
        for txt in (prompt,) + (() if memory is None else memory.past_subtasks):
            parts.append(embedding(np.where(txt.valid, txt.ids, 0), self.words))
            masks.append(txt.valid)
        if memory is not None and memory.state is not None:
            parts.append(linear(memory.state, self.latent).reshape(visual_tokens.shape[0], 1, -1))
            masks.append(np.ones((visual_tokens.shape[0], 1), bool))
        valid = np.concatenate(masks, axis=1).astype(bool)
        return Prefix(concatenate(parts, 1) * valid[:, :, None], valid, token_positions(valid))

    def prefill(self, prefix, mask):
        """Encode the bidirectional prefix once, caching every layer's keys and values for later
        queries.
        """
        if mask != PREFIX_READ:
            raise ValueError("错误前缀权限")
        x, layers = prefix.hidden, []
        allowed = segment_mask(mask, prefix.valid)
        for w in self.blocks:
            x, kv = transformer_block(x, prefix.positions, allowed, w)
            layers.append(kv)
        return PrefixCache(
            tuple(layers), prefix.valid, rms_norm(x, self.final) * prefix.valid[:, :, None]
        )

    def teacher_logits(self, cache, target, mask):
        """Right-shift target tokens behind BOS before computing the logits for teacher-forced
        supervision.
        """
        if mask not in (SUBTASK_READ, FAST_READ):
            raise ValueError("只能预测语言或压缩动作")
        ids = np.zeros_like(target.ids)
        # BOS predicts the first label. Position i subsequently sees only the preceding label.
        ids[:, 0] = 1
        ids[:, 1:] = np.where(target.valid[:, :-1], target.ids[:, :-1], 0)
        return self.decode_inputs(cache, ids, target.valid, mask)

    def decode_inputs(self, cache, ids, valid, mask):
        """Score already shifted inputs with the appropriate causal mask and tied vocabulary
        projection.
        """
        if mask not in (SUBTASK_READ, FAST_READ):
            raise ValueError("词预测权限错误")
        table = self.words if mask == SUBTASK_READ else self.symbols
        x = embedding(ids, table)
        allowed = segment_mask(mask, valid, cache.valid)
        pos = token_positions(valid) + cache.valid.sum(axis=1, keepdims=True)
        for w, kv in zip(self.blocks, cache.layers):
            x, _ = transformer_block(x, pos, allowed, w, kv)
        return linear(rms_norm(x, self.final), table.swap(0, 1))

    def generate_subtask(self, cache, mask, *, seed=0):
        """Greedily decode each skill until EOS or capacity, masking finished rows in the batch."""
        batch_size = len(cache.valid)
        ids = np.zeros((batch_size, self.config.subtask_tokens), int)
        valid = np.zeros_like(ids, bool)
        # Each batch row stops independently and all positions after its EOS stay invalid.
        live = np.ones(batch_size, bool)
        for i in range(ids.shape[1]):
            valid[:, i] = live
            decoder_input = np.ones((batch_size, i + 1), int)
            decoder_input[:, 1:] = ids[:, :i]
            scores = self.decode_inputs(cache, decoder_input, valid[:, : i + 1], mask)
            next_id = 2 + array(scores)[:, -1, 2:].argmax(axis=1)
            ids[:, i] = np.where(live, next_id, 0)
            live &= next_id != 2
            if not live.any():
                break
        return Tokens(ids, valid)
