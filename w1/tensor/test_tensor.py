"""Day 2 contract — DO NOT EDIT. Make it pass.

    .venv/bin/python -m pytest w1/tensor -q

Every `gradcheck` below compares your analytic gradients against central finite
differences on the same graph, so it does not depend on the answer key.
"""

import numpy as np
import pytest

from tensor import Tensor


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def numeric_grads(fn, leaves, eps=1e-6):
    """Central differences, one element at a time, on each leaf."""
    out = []
    for leaf in leaves:
        g = np.zeros_like(np.asarray(leaf.data, dtype=float))
        flat = np.asarray(leaf.data, dtype=float).reshape(-1)
        gflat = g.reshape(-1)
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + eps
            f_plus = float(fn().data)
            flat[i] = orig - eps
            f_minus = float(fn().data)
            flat[i] = orig
            gflat[i] = (f_plus - f_minus) / (2 * eps)
        out.append(g)
    return out


def gradcheck(fn, leaves, atol=1e-4):
    out = fn()
    assert np.size(out.data) == 1, "gradcheck needs a scalar output — end the fn with .sum()"
    out.backward()
    for leaf, num in zip(leaves, numeric_grads(fn, leaves)):
        assert np.shape(leaf.grad) == np.shape(leaf.data), (
            f"grad shape {np.shape(leaf.grad)} != data shape {np.shape(leaf.data)}"
        )
        assert np.allclose(leaf.grad, num, atol=atol, rtol=1e-3), (
            f"analytic\n{leaf.grad}\nnumeric\n{num}"
        )


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------

def test_construction_and_grad_shape():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert isinstance(t.data, np.ndarray)
    assert t.data.shape == (2, 2)
    assert np.issubdtype(t.data.dtype, np.floating)
    assert t.grad.shape == t.data.shape
    assert np.all(t.grad == 0.0)


# --------------------------------------------------------------------------
# arithmetic
# --------------------------------------------------------------------------

def test_add_scalar():
    x = Tensor([1.0, 2.0, 3.0])
    (x + 1.0).sum().backward()
    assert np.allclose(x.grad, 1.0)


def test_add_bias_broadcast_sums_grad():
    """(4,3) + (3,) -> bias grad must be summed over the batch."""
    X = Tensor(np.ones((4, 3)))
    b = Tensor(np.zeros(3))
    (X + b).sum().backward()
    assert np.allclose(X.grad, 1.0)
    assert b.grad.shape == (3,)
    assert np.allclose(b.grad, 4.0)


def test_mul_elementwise_and_scalar():
    x = Tensor([1.0, 2.0, 3.0])
    (x * x).sum().backward()
    assert np.allclose(x.grad, [2.0, 4.0, 6.0])

    y = Tensor([1.0, 2.0])
    (3.0 * y).sum().backward()
    assert np.allclose(y.grad, 3.0)


def test_sub_and_div():
    a = Tensor([4.0, 6.0])
    b = Tensor([2.0, 3.0])
    ((a - b) / b).sum().backward()
    assert np.allclose(a.grad, 1.0 / b.data)
    assert np.allclose(b.grad, -a.data / b.data ** 2)


def test_matmul_shapes_and_grads():
    rng = np.random.default_rng(0)
    X = Tensor(rng.standard_normal((2, 3)))
    W = Tensor(rng.standard_normal((3, 4)))
    Y = X @ W
    assert Y.data.shape == (2, 4)

    Y.sum().backward()
    assert np.allclose(X.grad, np.ones((2, 4)) @ W.data.T)
    assert np.allclose(W.grad, X.data.T @ np.ones((2, 4)))

    gradcheck(lambda: (X @ W).sum(), [X, W])


def test_pow_integer_negative_base():
    """(-3)**2 is real and differentiable — don't guard integer exponents."""
    x = Tensor(np.array([2.0, -3.0]))
    (x ** 2).sum().backward()
    assert np.allclose(x.grad, [4.0, -6.0])


# --------------------------------------------------------------------------
# nonlinearities and reductions
# --------------------------------------------------------------------------

def test_relu_mask():
    x = Tensor(np.array([-1.0, 0.5, -2.0, 3.0]))
    x.relu().sum().backward()
    assert np.allclose(x.grad, [0.0, 1.0, 0.0, 1.0])


def test_sum_axis_broadcasts_grad_back():
    x = Tensor(np.arange(6.0).reshape(2, 3))
    x.sum(axis=0).sum().backward()
    assert np.allclose(x.grad, np.ones((2, 3)))

    y = Tensor(np.arange(6.0).reshape(2, 3))
    y.sum(axis=1).sum().backward()
    assert np.allclose(y.grad, np.ones((2, 3)))


def test_exp_and_log():
    x = Tensor(np.array([0.5, 1.0]))
    x.exp().sum().backward()
    assert np.allclose(x.grad, np.exp(x.data))

    y = Tensor(np.array([2.0, 4.0]))
    y.log().sum().backward()
    assert np.allclose(y.grad, [0.5, 0.25])


def test_transpose():
    X = Tensor(np.arange(6.0).reshape(2, 3))
    Y = X.T
    assert Y.data.shape == (3, 2)
    Y.sum().backward()
    assert np.allclose(X.grad, np.ones((2, 3)))


# --------------------------------------------------------------------------
# graph behaviour
# --------------------------------------------------------------------------

def test_shared_tensor_accumulates():
    x = Tensor(np.array([2.0, 3.0]))
    (x * x + x).sum().backward()
    assert np.allclose(x.grad, 2.0 * x.data + 1.0)


def test_repeated_backward_is_stable():
    x = Tensor(np.array([1.0, 2.0]))
    y = (x * x).sum()
    y.backward()
    first = x.grad.copy()
    y.backward()
    assert np.allclose(x.grad, first)


# --------------------------------------------------------------------------
# end-to-end
# --------------------------------------------------------------------------

def test_two_layer_mlp_gradcheck():
    """relu(X @ W1 + b1) @ W2 -> sum, checked against finite differences."""
    rng = np.random.default_rng(1)
    X = Tensor(rng.standard_normal((4, 3)))
    W1 = Tensor(rng.standard_normal((3, 5)) * 0.5)
    b1 = Tensor(np.zeros(5))
    W2 = Tensor(rng.standard_normal((5, 1)) * 0.5)

    fn = lambda: ((X @ W1 + b1).relu() @ W2).sum()
    gradcheck(fn, [W1, b1, W2])
