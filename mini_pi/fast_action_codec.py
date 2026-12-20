"""Encode action chunks with an orthonormal DCT, signed quantization and learned adjacent token
merges.
"""

from collections import Counter
from dataclasses import dataclass, field

from .autodiff import np
from .mini_pi_config import MiniPiConfig
from .tensor_contracts import Tokens


def merge(row, pair, token):
    """Replace non-overlapping occurrences of a symbol pair from left to right."""
    result, i = [], 0
    while i < len(row):
        if i + 1 < len(row) and (row[i], row[i + 1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(row[i])
            i += 1
    return result


@dataclass
class FastActionCodec:
    """Compress zero-padded chunks with a fixed coefficient range and training-only merge rules."""

    config: MiniPiConfig  # Horizon, action dimension, symbol budget and vocabulary size.
    merges: list = field(
        default_factory=list, init=False
    )  # Ordered pairs to replace, indexed by their learned ranks.

    def _basis(self):
        """Construct the orthonormal DCT-II matrix with a distinct scale for the constant
        coefficient.
        """
        horizon = self.config.horizon
        # Rows index frequencies, columns index physical control steps.
        basis = (
            np.cos(np.pi / horizon * np.arange(horizon)[:, None] * (np.arange(horizon) + 0.5))
            * (2 / horizon) ** 0.5
        )
        basis[0] /= 2**0.5
        return basis.astype("f")

    def _range(self):
        """Choose the maximum absolute quantization bin while reserving special IDs and merge
        capacity.
        """
        bin_limit = min(63, (self.config.fast_vocab - 4) // 3)
        if bin_limit < 2:
            raise ValueError("动作词表过小")
        return bin_limit

    def _symbols(self, actions, time_valid, control_valid):
        """Zero invalid time-channel pairs and emit quantized coefficients in frequency-major
        order.
        """
        bin_limit = self._range()
        masked_actions = np.where(time_valid[:, :, None] & control_valid[:, None, :], actions, 0)
        # Each column is a motor. Left multiplication transforms the time dimension only.
        coefficients = self._basis() @ masked_actions
        # The square-root factor bounds a coefficient for controls in [-1,1]. IDs start at 3.
        symbols = (
            np.rint(coefficients * (bin_limit / self.config.horizon**0.5))
            .clip(-bin_limit, bin_limit)
            .astype(int)
            + bin_limit
            + 3
        )
        return symbols.reshape(len(actions), -1).tolist()

    def fit(self, train):
        """Learn frequent symbol pairs from training windows, resolving frequency ties
        lexicographically.
        """
        rows = []
        self.merges.clear()
        for w in train:
            rows.extend(
                self._symbols(w.actions, w.time_valid, w.question.observation.control_valid)
            )
        if not rows:
            raise ValueError("空训练集")
        for code in range(2 * self._range() + 4, self.config.fast_vocab):
            # Count adjacent pairs within each chunk, never across two unrelated examples.
            counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
            if not counts:
                break
            best = min(counts, key=lambda p: (-counts[p], p))
            if counts[best] < 2:
                break
            rows = [merge(row, best, code) for row in rows]
            self.merges.append(best)

    def encode(self, actions, time_valid, control_valid):
        """Apply the stored merges in order and append EOS. Reject any sequence that would be
        truncated.
        """
        out = np.zeros((len(actions), self.config.fast_tokens), int)
        for i, row in enumerate(self._symbols(actions, time_valid, control_valid)):
            for k, pair in enumerate(self.merges, 2 * self._range() + 4):
                row = merge(row, pair, k)
            if len(row) >= out.shape[1]:
                raise ValueError("FAST 容量不足，至少容纳动作系数及 EOS")
            out[i, : len(row) + 1] = row + [2]
        return Tokens(out, out != 0)

    def decode(self, tokens):
        """Reverse merges, validate the symbol count and reconstruct actions with the transposed
        DCT basis.
        """
        cfg, bin_limit = self.config, self._range()
        rows = []
        for ids, valid in zip(tokens.ids, tokens.valid):
            row = ids[valid].tolist()
            if not row or row.pop() != 2:
                raise ValueError("动作序列缺少 EOS")
            # A later merge can contain an earlier merge, so expand the learned rules in reverse
            # order.
            for i in reversed(range(len(self.merges))):
                row = [
                    v for x in row for v in (self.merges[i] if x == 2 * bin_limit + 4 + i else (x,))
                ]
            if len(row) != cfg.horizon * cfg.action_dim or any(
                x < 3 or x > 2 * bin_limit + 3 for x in row
            ):
                raise ValueError("非法 DCT 词串")
            rows.append(row)
        coefficients = (
            np.asarray(rows, "f").reshape(-1, cfg.horizon, cfg.action_dim) - bin_limit - 3
        ) * (cfg.horizon**0.5 / bin_limit)
        return self._basis().T @ coefficients
