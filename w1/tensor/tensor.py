"""Day 2 — tensor autograd on numpy.

Port the graph machinery you wrote in `w1/autograd/value.py`. Only the *local
derivative rules* change: each becomes a vector-Jacobian product (VJP).

See `w1/autograd/AUTOGRAD.md` Appendix A for the rules and the shape reasoning.

Do not re-derive the engine. The sweep you ended Day 1 with — enumerate reachable
nodes once, derive `pending` from the graph's edges, fire from a ready queue —
works unchanged. Copy it.

The tests in `test_tensor.py` are the contract. Read them, don't edit them.
"""

from __future__ import annotations

import numpy as np


class Tensor:
    """A numpy array that remembers how it was computed."""

    def __init__(self, data, _children=(), _op=""):
        """Store data as a float ndarray; grad starts as zeros of the same shape."""
        raise NotImplementedError

    # ---------------- arithmetic ----------------
    # `other` may be a Tensor or a python/numpy scalar. Promote scalars to
    # Tensor so every child is a node.
    def __add__(self, other):
        """Elementwise, with numpy broadcasting."""
        raise NotImplementedError

    def __radd__(self, other):
        raise NotImplementedError

    def __sub__(self, other):
        raise NotImplementedError

    def __rsub__(self, other):
        raise NotImplementedError

    def __mul__(self, other):
        """Elementwise (NOT matmul)."""
        raise NotImplementedError

    def __rmul__(self, other):
        raise NotImplementedError

    def __truediv__(self, other):
        raise NotImplementedError

    def __rtruediv__(self, other):
        raise NotImplementedError

    def __matmul__(self, other):
        """(B, K) @ (K, N) -> (B, N)."""
        raise NotImplementedError

    def __pow__(self, other):
        """Integer or float exponent, applied elementwise. See Appendix A."""
        raise NotImplementedError

    # ---------------- nonlinearities and reductions ----------------
    def relu(self):
        """max(0, x) elementwise; derivative 0 at exactly 0."""
        raise NotImplementedError

    def exp(self):
        raise NotImplementedError

    def log(self):
        raise NotImplementedError

    def sum(self, axis=None):
        """Reduce to a scalar (axis=None) or along one axis. grad must broadcast back."""
        raise NotImplementedError

    @property
    def T(self):
        """Transpose (2-D only is fine)."""
        raise NotImplementedError

    # ---------------- engine ----------------
    def backward(self):
        """Zero grads, seed 1.0, fire each node once after its consumers."""
        raise NotImplementedError

    # ---------------- niceties ----------------
    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, grad=...)"
