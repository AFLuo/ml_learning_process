"""Day 1 — scalar autograd engine.

Fill in every `NotImplementedError`. Do not import torch here; the point is to
build the thing once by hand.

The tests in `test_value.py` are the contract — read them, don't edit them.

Design constraints (tests don't check these, but they're what make the code good):

  * every op returns a NEW Value; never mutate an input
  * each result remembers the Values it came from and which op produced it,
    so backward() can walk the graph
  * backward() is called on exactly one output: it
      1. zeroes .grad on every node reachable from that output,
      2. sets the output's grad to 1.0,
      3. walks nodes in reverse topological order, applying the chain rule
  * gradients accumulate (+=) on shared nodes
"""

from __future__ import annotations

import math


class Value:
    """A scalar that remembers how it was computed."""

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        grad = 0.0
        children = set(_children)
        op = _op
        data = float(0.0)
        raise NotImplementedError("store data as float, grad as 0.0, children, op")

    # ---------------- arithmetic ----------------
    def __add__(self, other):
        raise NotImplementedError

    def __radd__(self, other):
        raise NotImplementedError

    def __mul__(self, other):
        raise NotImplementedError

    def __rmul__(self, other):
        raise NotImplementedError

    def __neg__(self):
        raise NotImplementedError

    def __sub__(self, other):
        raise NotImplementedError

    def __rsub__(self, other):
        raise NotImplementedError

    def __truediv__(self, other):
        raise NotImplementedError

    def __rtruediv__(self, other):
        raise NotImplementedError

    def __pow__(self, other):
        raise NotImplementedError

    # ---------------- nonlinearities ----------------
    def relu(self):
        """max(0, x). Define the derivative at 0 as 0."""
        raise NotImplementedError

    def exp(self):
        raise NotImplementedError

    def log(self):
        raise NotImplementedError

    # ---------------- engine ----------------
    def backward(self):
        raise NotImplementedError

    # ---------------- niceties ----------------
    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
