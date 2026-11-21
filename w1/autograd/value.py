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
        self.grad = 0.0
        self.children = set(_children)
        self.op = _op
        self._backward = lambda: None
        self.n_consumers = 0  # number of consumers of this node, used for topological sorting  
    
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
        self.n_consumers += 1
        other.n_consumers += 1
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
        self.n_consumers += 1
        other.n_consumers += 1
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
        self.n_consumers += 1
        out = Value(-self.data, (self,), "-")
        def _backward():
            self.grad += -out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        # default as self - other
        # y = self - other
        other = other if isinstance(other, Value) else Value(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Value(self.data-other.data, (self,other),"-")
        def _backward():
            self.grad += out.grad
            other.grad += -out.grad
        out._backward = _backward
        return out

    def __rsub__(self, other):
        # y = other - self
        other = other if isinstance(other,Value) else Value(float(other))
        self.n_consumers += 1
        other.n_consumers += 1
        out = Value(other.data-self.data, (other,self), "-")
        def _backward():
            self.grad += -out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        # y = self/other
        # dy/d(self) = 1/other, dy/d(other) = -self/(other^2)

        # avoid division by zero
        other = other if isinstance(other, Value) else Value(float(other))
        if other.data == 0:
            raise ValueError("Division by zero is not allowed.")
        self.n_consumers += 1
        other.n_consumers += 1
        out = Value(self.data/other.data, (self, other), "/")
        def _backward():
            self.grad += (1/other.data) * out.grad
            other.grad += (-self.data/(other.data**2)) * out.grad
        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        # y = other/self
        # dy/d(self) = -other/(self^2), dy/d(other) = 1/self
        other = other if isinstance(other, Value) else Value(float(other))
        if self.data == 0:
            raise ValueError("Division by zero is not allowed.")
        self.n_consumers += 1
        other.n_consumers += 1
        out = Value(other.data/self.data, (other, self), "/")
        def _backward():
            self.grad += (-other.data/(self.data**2)) * out.grad
            other.grad += (1/self.data) * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        # y = self ** other
        # for self, it is in the form of y = x ** a, a polynomial function, therefore dy/d(self) = a * x ** (a - 1), i.e., dy/d(self) = other * self ** (other - 1)
        # for other, it is in the form if y = a ** x, an exponential function, therefore dy/d(other) = a ** x * log(a), i.e., dy/d(other) = self ** other * log(self), with a >= 0.
        # when it is a exponential function, self.data should be greater than 0, otherwise the log function of negative number is in the complex domain, which is not considered in this implementation.
        other = other if isinstance(other, Value) else Value(float(other))
        if self.data < 0 and other.data == int(other.data):
            raise ValueError("Base must be no less than 0 for non-integer exponents.")
        self.n_consumers += 1
        other.n_consumers += 1
        # for most cases
        # dy/d(self) = other * self ** (other - 1), dy/d(other) = self ** other * log(self)
        
        out = Value(self.data**other.data, (self, other), "**")
        def _backward():
            self.grad += (other.data * self.data**(other.data - 1)) * out.grad
            other.grad += (self.data**other.data * math.log(self.data)) * out.grad
        out._backward = _backward
        return out
        

    # ---------------- nonlinearities ----------------
    def relu(self):
        """max(0, x). Define the derivative at 0 as 0."""
        # for relu, when self.data>0, then dy/d(self)=1, otherwise dy/d(self)=0
        self.n_consumers += 1
        out = Value(max(0,self.data),(self,),"relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward   
        return out

    def exp(self):
        # y = e ** self, therefore dy/d(self) = e ** self
        self.n_consumers += 1
        out = Value(math.exp(self.data), (self,), "exp")
        def _backward():
            # since out.data = e ** self, therefore dy/d(self) = out.data
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        # y = log(self) (natural base), therefore dy/d(self) = 1/self
        if self.data <=0:
            raise ValueError("Logarithm requires positive input.")
        self.n_consumers += 1
        out = Value(math.log(self.data), (self,), "log")
        def _backward():
            self.grad += (1/self.data) * out.grad
        out._backward = _backward
        return out 

    # ---------------- engine ----------------
    def backward(self):
        # three steps:
        # 1. zeroes .grad on every node reachable from that output,
        # 2. sets the output's grad to 1.0,
        # 3. walks nodes in reverse topological order, applying the chain rule

        # constructing reverse topological order
        # key insight: if a node is seen while its children has not been seen, then it is still not complete, we have to wait
        # constructing reverse topological order equals to traversing the tree with certain conditions, the below code is a general code for traversing the tree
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
            node.grad=0.0

        self.grad=1.0

        # pending is the property of the graph, not node, therefore, we need to derive it from the graph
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

        # step 2: sets the output's grad to 1.0

        # step 3: walks nodes in reverse topological order, applying the chain rule
        # pre-order DFS leads to two fundamental problems:
        #   1.first, propagation happens before complete gradients are computed, resulting in incorrect gradient values
        #   2.second, shared nodes are visited multiple times, leading to redundant computations and potential inconsistencies in gradient accumulation.
        #   so, for each variable, you have to wait until all gradients are completed before you can propagate the gradients to its children, and for shared nodes, you have to make sure that they are only visited once.

    # ---------------- niceties ----------------
    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
