"""Day 1 contract — DO NOT EDIT. Make it pass.

Run from the repo root:

    .venv/bin/python -m pytest w1/autograd/test_value.py -q
"""

import math

import pytest

from value import Value


# --------------------------------------------------------------------------
# helper: check analytic gradients against central finite differences
# --------------------------------------------------------------------------

def gradcheck(fn, values, tol=1e-4, eps=1e-6):
    out = fn(values)
    out.backward()
    analytic = [v.grad for v in values]

    for i, v in enumerate(values):
        orig = v.data
        v.data = orig + eps
        f_plus = fn(values).data
        v.data = orig - eps
        f_minus = fn(values).data
        v.data = orig

        numeric = (f_plus - f_minus) / (2 * eps)
        assert analytic[i] == pytest.approx(numeric, abs=tol), (
            f"value[{i}]: analytic {analytic[i]} != numeric {numeric}"
        )


# --------------------------------------------------------------------------
# construction
# --------------------------------------------------------------------------

def test_construction():
    a = Value(2.0)
    assert a.data == 2.0
    assert a.grad == 0.0


def test_int_input_becomes_float():
    assert Value(3).data == 3.0


# --------------------------------------------------------------------------
# arithmetic + gradients
# --------------------------------------------------------------------------

def test_add():
    a, b = Value(2.0), Value(3.0)
    c = a + b
    assert c.data == 5.0
    c.backward()
    assert a.grad == pytest.approx(1.0)
    assert b.grad == pytest.approx(1.0)


def test_radd_with_float():
    a = Value(2.0)
    c = 1.0 + a
    assert c.data == 3.0
    c.backward()
    assert a.grad == pytest.approx(1.0)


def test_mul():
    a, b = Value(2.0), Value(3.0)
    c = a * b
    assert c.data == 6.0
    c.backward()
    assert a.grad == pytest.approx(3.0)
    assert b.grad == pytest.approx(2.0)


def test_rmul_with_float():
    a = Value(2.0)
    c = 3.0 * a
    c.backward()
    assert c.data == 6.0
    assert a.grad == pytest.approx(3.0)


def test_neg_and_sub():
    a, b = Value(5.0), Value(2.0)
    c = -a
    c.backward()
    assert c.data == -5.0
    assert a.grad == pytest.approx(-1.0)

    a2, b2 = Value(5.0), Value(2.0)
    d = a2 - b2
    d.backward()
    assert d.data == 3.0
    assert a2.grad == pytest.approx(1.0)
    assert b2.grad == pytest.approx(-1.0)


def test_rsub_with_float():
    a = Value(5.0)
    c = 10.0 - a
    assert c.data == 5.0
    c.backward()
    assert a.grad == pytest.approx(-1.0)


def test_truediv():
    a, b = Value(6.0), Value(3.0)
    c = a / b
    assert c.data == pytest.approx(2.0)
    c.backward()
    assert a.grad == pytest.approx(1 / 3)
    assert b.grad == pytest.approx(-6 / 9)

    a2 = Value(6.0)
    d = a2 / 2.0
    d.backward()
    assert d.data == pytest.approx(3.0)
    assert a2.grad == pytest.approx(0.5)


def test_pow_int_and_float():
    a = Value(2.0)
    c = a ** 3
    assert c.data == 8.0
    c.backward()
    assert a.grad == pytest.approx(12.0)

    b = Value(4.0)
    d = b ** 0.5
    assert d.data == pytest.approx(2.0)
    d.backward()
    assert b.grad == pytest.approx(0.25)


# --------------------------------------------------------------------------
# nonlinearities
# --------------------------------------------------------------------------

def test_relu():
    a = Value(-2.0)
    y = a.relu()
    y.backward()
    assert y.data == 0.0
    assert a.grad == 0.0

    b = Value(3.0)
    z = b.relu()
    z.backward()
    assert z.data == 3.0
    assert b.grad == 1.0

    c = Value(0.0)
    w = c.relu()
    w.backward()
    assert w.data == 0.0
    assert c.grad == 0.0  # derivative at 0 defined as 0


def test_exp_and_log():
    a = Value(1.0)
    y = a.exp()
    y.backward()
    assert y.data == pytest.approx(math.e)
    assert a.grad == pytest.approx(math.e)

    b = Value(math.e)
    z = b.log()
    z.backward()
    assert z.data == pytest.approx(1.0)
    assert b.grad == pytest.approx(1 / math.e)


def test_log_then_exp_roundtrip():
    a = Value(0.7)
    y = a.log().exp()
    assert y.data == pytest.approx(0.7)
    y.backward()
    assert a.grad == pytest.approx(1.0)


# --------------------------------------------------------------------------
# graph behaviour
# --------------------------------------------------------------------------

def test_shared_node_accumulates():
    a = Value(3.0)
    y = a + a
    y.backward()
    assert a.grad == pytest.approx(2.0)


def test_backward_is_repeatable():
    a, b = Value(2.0), Value(3.0)
    y = a * b + a
    y.backward()
    first = (a.grad, b.grad)
    y.backward()
    assert (a.grad, b.grad) == pytest.approx(first)


def test_unrelated_nodes_keep_zero_grad():
    a, b, c = Value(1.0), Value(2.0), Value(3.0)
    y = a * b
    y.backward()
    assert c.grad == 0.0


def test_deep_graph_no_recursion_limit():
    x = Value(1.0)
    y = x
    for _ in range(1500):
        y = y * 1.0
    y.backward()
    assert x.grad == pytest.approx(1.0)


def test_compound_gradcheck():
    a, b = Value(0.5), Value(1.5)

    def f(vs):
        return ((vs[0] * vs[1]).relu() + vs[0].exp()) / (vs[1] + 1.0)

    gradcheck(f, [a, b])


def test_mlp_like_gradcheck():
    """One neuron: relu(w*x + b) — the shape you'll need tomorrow."""
    x, w, b = Value(0.8), Value(1.3), Value(0.4)

    def f(vs):
        return (vs[1] * vs[0] + vs[2]).relu()

    out = f([x, w, b])
    assert out.data > 0, "pick inputs so the relu is active"
    gradcheck(f, [x, w, b])
