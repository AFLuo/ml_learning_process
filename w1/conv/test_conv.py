"""Day 4 contract — DO NOT EDIT.

    .venv/bin/python -m pytest w1/conv -q
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conv import col2im, conv2d_backward, conv2d_forward, im2col, naive_conv2d


def torch_conv(x, w, b, stride=1, pad=0, dy=None):
    tx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    tw = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    y = F.conv2d(tx, tw, tb, stride=stride, padding=pad)
    gx = gw = gb = None
    if dy is not None:
        y.backward(torch.tensor(dy, dtype=torch.float64))
        gx, gw, gb = tx.grad.numpy(), tw.grad.numpy(), tb.grad.numpy()
    return y.detach().numpy(), gx, gw, gb


# --------------------------------------------------------------------------
# im2col / col2im
# --------------------------------------------------------------------------

def test_im2col_patch_order():
    x = np.arange(9.0).reshape(1, 1, 3, 3)
    cols = im2col(x, 2, 2)
    expected = np.array([
        [0.0, 1.0, 3.0, 4.0],
        [1.0, 2.0, 4.0, 5.0],
        [3.0, 4.0, 6.0, 7.0],
        [4.0, 5.0, 7.0, 8.0],
    ])
    assert cols.shape == (4, 4)
    assert np.allclose(cols, expected)


def test_im2col_with_padding():
    x = np.arange(4.0).reshape(1, 1, 2, 2)
    cols = im2col(x, 3, 3, stride=1, pad=1)
    assert cols.shape == (4, 9)
    assert np.allclose(cols[0], [0, 0, 0, 0, 0, 1, 0, 2, 3])


def test_col2im_sums_overlaps():
    cols = np.ones((4, 4))
    dx = col2im(cols, (1, 1, 3, 3), 2, 2)
    expected = np.array([[[[1.0, 2.0, 1.0],
                           [2.0, 4.0, 2.0],
                           [1.0, 2.0, 1.0]]]])
    assert np.allclose(dx, expected)


# --------------------------------------------------------------------------
# forward
# --------------------------------------------------------------------------

def test_forward_matches_torch():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 7, 7))
    w = rng.standard_normal((4, 3, 3, 3))
    b = rng.standard_normal(4)
    y_ref, *_ = torch_conv(x, w, b, stride=1, pad=1)
    assert np.allclose(conv2d_forward(x, w, b, 1, 1), y_ref, atol=1e-10)


def test_forward_stride2_no_pad():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3, 8, 8))
    w = rng.standard_normal((5, 3, 3, 3))
    b = rng.standard_normal(5)
    y = conv2d_forward(x, w, b, 2, 0)
    y_ref, *_ = torch_conv(x, w, b, stride=2, pad=0)
    assert y.shape == (2, 5, 3, 3)
    assert np.allclose(y, y_ref, atol=1e-10)


def test_naive_matches_im2col():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 2, 5, 5))
    w = rng.standard_normal((3, 2, 3, 3))
    b = rng.standard_normal(3)
    assert np.allclose(
        naive_conv2d(x, w, b, 1, 1), conv2d_forward(x, w, b, 1, 1), atol=1e-10
    )


# --------------------------------------------------------------------------
# backward
# --------------------------------------------------------------------------

def test_backward_matches_torch():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 3, 6, 6))
    w = rng.standard_normal((4, 3, 3, 3))
    b = rng.standard_normal(4)
    dy = rng.standard_normal((2, 4, 6, 6))
    dx, dw, db = conv2d_backward(dy, x, w, b, 1, 1)
    _, gx, gw, gb = torch_conv(x, w, b, 1, 1, dy=dy)
    assert np.allclose(dx, gx, atol=1e-10)
    assert np.allclose(dw, gw, atol=1e-10)
    assert np.allclose(db, gb, atol=1e-10)


def test_backward_stride2():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 3, 8, 8))
    w = rng.standard_normal((5, 3, 3, 3))
    b = rng.standard_normal(5)
    y_ref, *_ = torch_conv(x, w, b, 2, 0)
    dy = rng.standard_normal(y_ref.shape)
    dx, dw, db = conv2d_backward(dy, x, w, b, 2, 0)
    _, gx, gw, gb = torch_conv(x, w, b, 2, 0, dy=dy)
    assert np.allclose(dx, gx, atol=1e-10)
    assert np.allclose(dw, gw, atol=1e-10)
    assert np.allclose(db, gb, atol=1e-10)


def test_backward_gradcheck():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 1, 4, 4))
    w = rng.standard_normal((1, 1, 2, 2))
    b = rng.standard_normal(1)
    dy = rng.standard_normal(conv2d_forward(x, w, b, 1, 0).shape)
    dx, dw, db = conv2d_backward(dy, x, w, b, 1, 0)

    eps = 1e-6

    def loss(xx, ww, bb):
        return float((naive_conv2d(xx, ww, bb, 1, 0) * dy).sum())

    for idx in np.ndindex(*x.shape):
        p, m = x.copy(), x.copy()
        p[idx] += eps
        m[idx] -= eps
        assert abs(dx[idx] - (loss(p, w, b) - loss(m, w, b)) / (2 * eps)) < 1e-5

    for idx in np.ndindex(*w.shape):
        p, m = w.copy(), w.copy()
        p[idx] += eps
        m[idx] -= eps
        assert abs(dw[idx] - (loss(x, p, b) - loss(x, m, b)) / (2 * eps)) < 1e-5

    for idx in np.ndindex(*b.shape):
        p, m = b.copy(), b.copy()
        p[idx] += eps
        m[idx] -= eps
        assert abs(db[idx] - (loss(x, w, p) - loss(x, w, m)) / (2 * eps)) < 1e-5
