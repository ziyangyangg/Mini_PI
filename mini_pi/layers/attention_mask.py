"""Specify which attention streams may read each other and construct boolean visibility matrices."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..tensor_contracts import Tensor


class Stream(Enum):
    """Identify prefix tokens, shifted skill tokens, shifted action codes and continuous action
    positions.
    """

    PREFIX = "P"
    TEXT = "H"
    FAST = "F"
    ACTION = "X"


@dataclass(frozen=True)
class ReadMask:
    """Store a reference visibility matrix in flattened batch, query, key order."""

    shape: tuple[int, int, int]  # Batch size, number of queries and total number of keys.
    data: tuple[bool, ...]  # Flattened permissions, true where a query may read a key.


@dataclass(frozen=True)
class MaskPlan:
    """List allowed key sources for one query stream and whether its own tokens are causal."""

    query: Stream  # Stream whose attention output is being computed.
    keys: tuple[Stream, ...]  # Streams that may supply keys and values to this query.
    causal_self: bool  # Whether future positions of the query stream are hidden.

    def materialize(
        self,
        query_valid: Tensor,
        key_valid: Tensor,
        *,
        key_streams: tuple[Stream, ...] | None = None,
        offset: int | None = None,
    ) -> ReadMask:
        """Build [B,Q,L] visibility from valid positions, key origins and the number of cached
        same-stream tokens.
        """
        batch_size, query_length = query_valid.shape
        key_batches, length = key_valid.shape
        if batch_size != key_batches or min(batch_size, query_length, length) <= 0:
            raise ValueError("掩码维度错误")
        if key_streams is None:
            if self.keys != (self.query,):
                raise ValueError("多流键必须显式标注来源")
            key_streams = (self.query,) * length
        if len(key_streams) != length or not all(isinstance(k, Stream) for k in key_streams):
            raise ValueError("键来源与长度不符")
        for mask, size in (
            (query_valid, batch_size * query_length),
            (key_valid, batch_size * length),
        ):
            if len(mask.data) != size or any(
                type(v) not in (int, bool) or v not in (0, 1) for v in mask.data
            ):
                raise ValueError("有效位只能为 0 或 1")
        # Causal offsets count keys from this stream alone, excluding all prefix positions.
        same_stream_count = key_streams.count(self.query)
        if offset is None:
            offset = same_stream_count - query_length if self.causal_self else 0
        if (
            type(offset) is not int
            or offset < 0
            or (self.causal_self and offset + query_length > same_stream_count)
        ):
            raise ValueError("本分支的缓存偏移越界")
        flags = []
        for batch in range(batch_size):
            for i in range(query_length):
                own_index = 0
                for j, stream in enumerate(key_streams):
                    visible = stream in self.keys
                    if stream is self.query:
                        if self.causal_self and own_index > offset + i:
                            visible = False
                        own_index += 1
                    flags.append(
                        bool(
                            visible
                            and query_valid.data[batch * query_length + i]
                            and key_valid.data[batch * length + j]
                        )
                    )
        return ReadMask((batch_size, query_length, length), tuple(flags))


# Each plan lists readable key streams. Action codes and velocities share only the prefix.
PREFIX_READ = MaskPlan(Stream.PREFIX, (Stream.PREFIX,), False)
SUBTASK_READ = MaskPlan(Stream.TEXT, (Stream.PREFIX, Stream.TEXT), True)
FAST_READ = MaskPlan(Stream.FAST, (Stream.PREFIX, Stream.FAST), True)
ACTION_READ = MaskPlan(Stream.ACTION, (Stream.PREFIX, Stream.ACTION), False)


def segment_mask(plan, valid, past=None):
    """Build the vectorized self-attention mask and prepend the optional prefix columns."""
    from ..autodiff import np

    valid = np.asarray(valid, dtype=bool)
    # Intersect valid queries (rows) with valid keys (columns) before imposing causality.
    own = valid[:, :, None] & valid[:, None, :]
    if plan.causal_self:
        i = np.arange(valid.shape[1])
        own &= i[:, None] >= i[None, :]
    if past is None:
        return own
    if Stream.PREFIX not in plan.keys or plan.query == Stream.PREFIX:
        raise ValueError("该分支不允许附加前缀")
    return np.concatenate((valid[:, :, None] & past[:, None, :], own), axis=-1)
