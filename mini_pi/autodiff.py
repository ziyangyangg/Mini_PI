"""Implement reverse-mode differentiation with NumPy arrays and explicit local gradient rules."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # Keep the standard-library reference model usable without NumPy.

_recording = ContextVar("recording", default=True)


@contextmanager
def inference():
    """Disable edge recording in this context and restore the previous mode even after an
    exception.
    """
    key = _recording.set(False)
    try:
        yield
    finally:
        _recording.reset(key)


def array(x):
    """Unwrap a Value or coerce ordinary input to an array without using ndarray.data as a tensor."""
    return x.data if isinstance(x, Value) else np.asarray(x)


def value(x):
    """Wrap constants as non-trainable nodes while preserving the graph of an existing Value."""
    return x if isinstance(x, Value) else Value(x)


def unbroadcast(g, shape):
    """Sum upstream gradient g over axes added or expanded when the operand was broadcast."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Value:
    """Represent a tensor and the local pullbacks that send its gradient to differentiable
    parents.
    """

    __array_priority__ = 1000

    def __init__(self, data, trainable=False, edges=()):
        """Store the forward array and retain each (parent, pullback) edge only when gradients are
        needed.
        """
        if np is None:
            raise RuntimeError("神经路径需要 NumPy，请使用 README 指定的解释器")
        self.data = np.asarray(data)
        # Each pullback maps the loss gradient at this node to one parent contribution.
        self.edges = (
            tuple((v, fn) for v, fn in edges if v.requires_grad) if _recording.get() else ()
        )
        self.requires_grad = trainable or bool(self.edges)
        self.grad = None

    @property
    def shape(self):
        """Expose the axis sizes of the underlying NumPy array."""
        return self.data.shape

    def backward(self):
        """Backpropagate a scalar loss, adding contributions from every use of a shared parameter."""
        if self.data.size != 1 or not self.requires_grad:
            raise ValueError("反传起点必须是带梯度的标量损失")
        # The postorder list has parents first. Reversing it accumulates all children before a
        # parent.
        order, seen = [], set()

        def visit(v):
            """Append a node after its parents and visit each shared ancestor only once."""
            if v not in seen:
                seen.add(v)
                for parent, _ in v.edges:
                    visit(parent)
                order.append(v)

        visit(self)
        # Retain leaf gradients for accumulation, but clear intermediates from any earlier
        # backward call.
        for node in order:
            if node.edges:
                node.grad = None
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            for parent, pull in node.edges:
                contribution = unbroadcast(np.asarray(pull(node.grad)), parent.shape)
                parent.grad = (
                    contribution.copy() if parent.grad is None else parent.grad + contribution
                )

    def __add__(self, other):
        """Pass the same upstream gradient to both operands, reducing broadcast dimensions later."""
        b = value(other)
        return Value(self.data + b.data, edges=((self, lambda g: g), (b, lambda g: g)))

    __radd__ = __add__

    def __neg__(self):
        """Negate both the forward value and its incoming gradient."""
        return Value(-self.data, edges=((self, lambda g: -g),))

    def __sub__(self, other):
        """Subtract another operand by composing addition and negation."""
        return self + (-other)

    def __rsub__(self, other):
        """Subtract this node from a scalar or array on the left."""
        return -self + other

    def __mul__(self, other):
        """Multiply elementwise and weight each local gradient by the opposite operand."""
        b = value(other)
        return Value(
            self.data * b.data, edges=((self, lambda g: g * b.data), (b, lambda g: g * self.data))
        )

    __rmul__ = __mul__

    def __pow__(self, power):
        """Raise each entry to a constant exponent and differentiate the power rule."""
        return Value(
            self.data**power, edges=((self, lambda g: g * power * self.data ** (power - 1)),)
        )

    def __truediv__(self, other):
        """Multiply by a reciprocal, retaining the denominator gradient for a trainable divisor."""
        return self * (other**-1 if isinstance(other, Value) else 1.0 / other)

    def __matmul__(self, other):
        """Multiply the final two axes, folding all positions together for a shared 2-D weight
        matrix.
        """
        b = value(other)
        x, w = self.data, b.data
        if min(x.ndim, w.ndim) < 2:
            raise ValueError("矩阵相乘要求至少两个轴")
        if w.ndim == 2:
            # Flatten batch and token axes so the shared matrix receives one summed gradient.
            flat_input = x.reshape(-1, x.shape[-1])
            out = (flat_input @ w).reshape(*x.shape[:-1], w.shape[-1])
            return Value(
                out,
                edges=(
                    (self, lambda g: (g.reshape(-1, w.shape[1]) @ w.T).reshape(x.shape)),
                    (b, lambda g: flat_input.T @ g.reshape(-1, w.shape[1])),
                ),
            )
        return Value(
            x @ w,
            edges=((self, lambda g: g @ w.swapaxes(-1, -2)), (b, lambda g: x.swapaxes(-1, -2) @ g)),
        )

    def reshape(self, *shape):
        """Change the layout in the forward pass and restore the input shape in the backward pass."""
        return Value(self.data.reshape(*shape), edges=((self, lambda g: g.reshape(self.shape)),))

    def swap(self, a, b):
        """Exchange axes a and b. Applying the same exchange again inverts the operation."""
        return Value(self.data.swapaxes(a, b), edges=((self, lambda g: g.swapaxes(a, b)),))

    def __getitem__(self, key):
        """Gather tensor entries and accumulate gradients for every occurrence of a repeated token
        ID.
        """

        def scatter(g):
            """Scatter the upstream slice into an array with the same dimensions as the original
            operand.
            """
            out = np.zeros_like(self.data)
            if isinstance(key, np.ndarray) or (
                isinstance(key, tuple) and any(isinstance(k, np.ndarray) for k in key)
            ):
                # Buffered indexed addition would drop contributions when a word occurs twice.
                np.add.at(out, key, g)
            else:
                out[key] += g
            return out

        return Value(self.data[key], edges=((self, scatter),))

    def sum(self, axis=None, keepdims=False):
        """Sum over the chosen axis and distribute the gradient over all contributing entries."""

        def expand(g):
            """Restore a dropped reduction axis before broadcasting the gradient to the input
            shape.
            """
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, self.shape)

        return Value(self.data.sum(axis=axis, keepdims=keepdims), edges=((self, expand),))

    def mean(self, axis=None, keepdims=False):
        """Average over one axis or over all entries if no axis is supplied."""
        return self.sum(axis, keepdims) / (self.data.size if axis is None else self.shape[axis])


def concatenate(seq, axis):
    """Join tensors along an axis and send the matching slice of the gradient back to each input."""
    xs = [value(x) for x in seq]
    edges, left = [], 0
    for x in xs:
        right = left + x.shape[axis]
        index = [slice(None)] * len(x.shape)
        # Bind the slice now so each pullback keeps its own half-open interval.
        index[axis] = slice(left, right)
        edges.append((x, lambda g, index=tuple(index): g[index]))
        left = right
    return Value(np.concatenate([x.data for x in xs], axis=axis), edges=edges)
