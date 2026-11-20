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
        self._backward = lambda: None  
    
    # ---------------- arithmetic ----------------
    # very important hint:
    #   every Value instance, its gradients, for example, a.grad, represents gradients from final L down to a, i.e., ∂L/∂a, therefore for every variable, the updating rule for a operator in the form of y=a \circ b is ∂L/∂a = ∂L/∂y * ∂y/∂a 
    def __add__(self, other):
        """
         operator of addition
         four things to keep in record:
            data, tree structure or children (i.e., who this operator consumes), operator, and the backward function that computes the gradient of the operator with respect to its inputs.
        for addition, it is in the form of y = a + b
        therefore, the gradient is from y to a, and b, which means that for backward function, is to compute a and b's gradients from y, i.e., out's gradient.
        """
        # the other could be a simple scalar, rather than a Value instance, therefore transform it into a Value instance if necessary
        other = other if isinstance(other, Value) else Value(float(other))
        # for forward process, out is the y value, it should be a Value instance with added data, children is (self, other), operator is addition
        out = Value(self.data+other.data, (self, other),"+")
        def _backward():
            # ∂L/∂self = ∂L/∂y * ∂y/∂a, where ∂y/∂a = 1
            # the operator "+=" is used since the gradients could come from multi-path   
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        # default addition is left addition, i.e., in the form of self + other, but if the left operand is not a Value instance, then it will call this function, which is right addition, i.e., in the form of other + self. Therefore, we can just call the left addition function to implement this.
        return self.__add__(other)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(float(other))
        out = Value(self.data*other.data, (self, other),"*")
        def _backward():
            # ∂L/∂self = ∂L/∂y * ∂y/∂self, where ∂y/∂self = other.data and ∂y/∂other = self.data
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
        

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        # negation is in the form of y = -x, therefore the updating rule is ∂L/∂self = ∂L/∂y * ∂y/∂x = -∂L/∂y
        out = Value(-self.data, (self), "-")
        def _backward():
            self.grad += -out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        # default as self - other
        # y = self - other
        other = other if isinstance(other, Value) else Value(float(other))
        out = Value(self.data-other.data, (self,other),"-")
        def _backward():
            self.grad += out.grad
            other.grad += -out.grad
        out._backward = _backward
        return out

    def __rsub__(self, other):
        # y = other - self
        other = other if isinstance(other,Value) else Value(float(other))
        out = Value(other.data-self.data, (other,self), "-")
        def _backward():
            self.grad += -out.grad
            other.grad += out.grad
        return out

    def __truediv__(self, other):
        # y = self/other
        # dy/d(self)=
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
