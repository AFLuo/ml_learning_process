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

def unbroadcast(g, shape):
    # this function is used for undo the broadcast in np
    # how broadcast works in np
    #   1. from the end to the beginning
    #   2. match if: (i) dimensions match, or (ii) one of the dimension is 1, and (iii) missing part is treated as 1
    #   3. the output is maximized
    #   4. the "1" dimension is repeated
    #   (2, 3) + (1, 3) --> (2, 3) + (2, 3) --> (2, 3)
    #   (4, 1, 3) + (4, 5, 3) --> (4, 5, 3) + (4, 5, 3) --> (4, 5, 3)

    # g.ndim is the dimension of g, i.e., a vector is 1, a matrix is 2
    # from the beginning, sum all axes to keep ndim equal
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    # now ndim is the same, if one of specific axes is "1", continue summing
    for i, n in enumerate(shape):
        # the dimension that has been repeated
        if n==1 and g.shape[i] != 1:
            # keepdims keep the dimension, but becomes 1
            g=g.sum(axis=i, keepdims=True)
    return g

class Tensor:
    """A numpy array that remembers how it was computed."""

    def __init__(self, data, _children=(), _op=""):
        """Store data as a float ndarray; grad starts as zeros of the same shape."""
        if isinstance(data, np.ndarray):
            self.data = data
        else:
            self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros(self.data.shape)
        self.children = _children
        self.op = _op
        self._backward = lambda: None
        self.n_consumers = 0
        

    # ---------------- arithmetic ----------------
    # `other` may be a Tensor or a python/numpy scalar. Promote scalars to
    # Tensor so every child is a node.
    def __add__(self, other):
        """Elementwise, with numpy broadcasting."""
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(self.data + other.data, (self, other), "+")
        def _backward():
            # Jij = 1
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __radd__(self, other):
        return (self.__add__(other))

    def __sub__(self, other):
        # self - other
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(self.data - other.data, (self, other), "-")
        def _backward():
            # Jij = 1 for self, -1 for other
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += -unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __rsub__(self, other):
        # other - self
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(other.data - self.data, (self, other), "-")
        def _backward():
            # Jij = 1 for other, -1 for self
            self.grad += -unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out
        

    def __mul__(self, other):
        """Elementwise (NOT matmul)."""
        # out[i, j] = self[i, j] * other[i, j]
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(other.data * self.data, (self, other), "*")
        def _backward():
            # self.Jij=other.data[i,j], other.Jij=self.data[i,j]
            self.grad += unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __rmul__(self, other):
        # out[i, j] = other[i, j] * self[i, j]
        return self.__mul__(other)

    def __truediv__(self, other):
        # out[i, j] = self[i, j] / other[i, j]
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        if np.any(other.data == 0):
            raise ValueError("Division by zero is not allowed.")
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(self.data/other.data, (self, other), "/")
        def _backward():
            self.grad += unbroadcast(out.grad/other.data, self.data.shape)
            other.grad += unbroadcast(-out.grad * self.data/(other.data ** 2), other.data.shape)
        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        # out[i, j] = other[i, j] / self[i, j]
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        if np.any(self.data == 0):
            raise ValueError("Division by zero is not allowed.")
        self.n_consumers += 1
        other.n_consumers += 1
        out = Tensor(other.data/self.data, (self, other), "/")
        def _backward():
            other.grad += unbroadcast(out.grad/self.data, other.data.shape)
            self.grad += unbroadcast(-out.grad * other.data/(self.data ** 2), self.data.shape)
        out._backward = _backward
        return out

    def __matmul__(self, other):
        """(B, K) @ (K, N) -> (B, N)."""
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        assert self.data.ndim == 2 and other.data.ndim == 2, (
            f"matmul expects 2-D tensors, got {self.data.shape} and {other.data.shape}"
        )
        out = Tensor(self.data @ other.data, (self, other), "@")
        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        """Integer or float exponent, applied elementwise. See Appendix A."""
        # out[i, j] = self[i, j] ** other[i, j]
        other = other if isinstance(other, Tensor) else Tensor(float(other))
        if np.any((self.data < 0) & (other.data != np.floor(other.data))):
            raise ValueError("Negative base requires an integer exponent.")
        # for self, it is power function, i.e., y=x^a
        self.n_consumers += 1
        other.n_consumers += 1

        out = Tensor(self.data**other.data, (self, other), "**")
        def _backward():
            self.grad += unbroadcast((other.data * self.data ** (other.data-1))*out.grad, self.data.shape)
            # d/d(exponent) needs log(base), which exists only for base > 0;
            # entries with base <= 0 contribute nothing to that term.
            positive = self.data > 0
            if np.any(positive):
                log_base = np.zeros_like(self.data, dtype=float)
                log_base[positive] = np.log(self.data[positive])
                other.grad += unbroadcast((self.data**other.data * log_base) * out.grad, other.data.shape)
        out._backward = _backward
        return out
        

    # ---------------- nonlinearities and reductions ----------------
    def relu(self):
        """max(0, x) elementwise; derivative 0 at exactly 0."""
        # for relu, when self.data>0, then dy/d(self)=1, otherwise dy/d(self)=0
        self.n_consumers += 1
        out = Tensor(np.maximum(self.data, 0.0),(self,),"relu")
        def _backward():
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward   
        return out
        

    def exp(self):
        # y = e ** self, therefore dy/d(self) = e ** self
        self.n_consumers += 1
        out = Tensor(np.exp(self.data), (self,), "exp")
        def _backward():
            # since out.data = e ** self, therefore dy/d(self) = out.data
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        # y = log(self) (natural base), therefore dy/d(self) = 1/self
        if np.any(self.data <= 0):
            raise ValueError("Logarithm requires positive input.")
        self.n_consumers += 1
        out = Tensor(np.log(self.data), (self,), "log")
        def _backward():
            self.grad += (1/self.data) * out.grad
        out._backward = _backward
        return out 

    def sum(self, axis=None):
        """Reduce to a scalar (axis=None) or along one axis. grad must broadcast back."""
        out = Tensor(self.data.sum(axis=axis), (self,), "sum")
        def _backward():
            g = out.grad
            if axis is not None:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape)
        out._backward = _backward
        return out

    @property
    def T(self):
        """Transpose (2-D only is fine)."""
        assert self.data.ndim == 2, (
            f"transpose expects 2-D tensors, got {self.data.shape}"
        )
        self.n_consumers += 1
        out = Tensor(self.data.T, (self,), "T")
        def _backward():
            self.grad += out.grad.T
        out._backward = _backward
        return out

    # ---------------- engine ----------------
    def backward(self):
        """Zero grads, seed 1.0, fire each node once after its consumers."""
        reachable, stack =dict(), [self]
        while stack:
            node = stack.pop()
            if node in reachable:
                continue
            reachable[node] = True
            for child in node.children:
                if child not in reachable:
                    stack.append(child)

        for node in reachable:
            node.grad=np.zeros(node.data.shape)

        self.grad=np.ones(self.data.shape)

        pending = {n: 0 for n in reachable}
        for node in pending:
            for child in node.children:
                pending[child] += 1
        ready = [n for n in reachable if pending[n] == 0]
        fired = 0
        while ready:
            node = ready.pop()
            node._backward()
            fired += 1
            for child in node.children:
                pending[child] -= 1
                if pending[child]==0:
                    ready.append(child)
        assert fired == len(reachable)

    # ---------------- niceties ----------------
    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, grad=...)"
