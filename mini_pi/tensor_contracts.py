"""Define data contracts across the policy, supervised windows and attention caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Tensor(Protocol):
    """Require a shape so numerical arrays and shape-only inspection objects share the same
    interface.
    """

    shape: tuple[int, ...]  # Length of each logical axis, including the batch axis.


@dataclass(frozen=True)
class Tokens:
    """Pair integer IDs [B,L] with a boolean mask that includes any valid end token."""

    ids: Tensor  # [B,L] Integer vocabulary indices.
    valid: Tensor  # [B,L] True on real tokens, including EOS when present.


@dataclass(frozen=True)
class Observation:
    """Expose measurements available before a control and the robot's fixed channel availability."""

    rgb: Tensor  # [B,V,H,W,3] Channel-last RGB pixels from V cameras.
    camera_valid: Tensor  # [B,V] True for each available camera view.
    state: Tensor  # [B,S] Current normalized state channels.
    state_valid: Tensor  # [B,S] True for each measured state entry.
    control_valid: Tensor  # [B,A] Available motors, independent of time padding.


@dataclass(frozen=True)
class Question:
    """Carry only the public observation and goal used to start inference."""

    observation: Observation  # Sensor measurements available at decision time.
    goal: Tokens  # Instruction tokens specifying the requested behavior.


@dataclass(frozen=True)
class TrainingWindow:
    """Store a labeled skill, its action chunk [B,K,A] and the training-only validity mask [B,K]."""

    question: Question  # Public input with no demonstration targets.
    subtask: Tokens  # Teacher skill tokens for this segment.
    actions: Tensor  # [B,K,A] Normalized target controls, zero-padded at the tail.
    time_valid: Tensor  # [B,K] Rows that remain inside the current skill and episode.


@dataclass(frozen=True)
class Prefix:
    """Hold encoded condition features [B,P,D] and their masks and positions [B,P]."""

    hidden: Tensor  # [B,P,D] Combined vision, state, prompt and optional memory.
    valid: Tensor  # [B,P] Visible prefix positions.
    positions: Tensor  # [B,P] Position IDs counting only unmasked tokens.


@dataclass(frozen=True)
class LayerKV:
    """Cache one key and one value per prefix position and head feature, both [B,P,1,d]."""

    key: Tensor  # [B,P,1,d] Rotated keys from this depth.
    value: Tensor  # [B,P,1,d] Values broadcast across the query heads.


@dataclass(frozen=True)
class PrefixCache:
    """Keep one KV pair per layer for a fixed prompt and observation, plus optional final hidden
    states.
    """

    layers: tuple[LayerKV, ...]  # Ordered KV pairs, one per Transformer depth.
    valid: Tensor  # [B,P] Reused to hide absent keys during decoding.
    hidden: Tensor | None = None  # Optional final prefix features [B,P,D].


@dataclass(frozen=True)
class Decision:
    """Return a predicted discrete skill sequence and a normalized continuous action chunk."""

    subtask: Tokens  # Generated skill tokens used to condition the expert.
    actions: Tensor  # [B,K,A] Predicted controls in normalized coordinates.
