"""Day 4 — convolution from scratch.

Convolution is a matmul in disguise: cut every patch out of the image, lay the
patches out as rows of a matrix, and multiply by the flattened kernel.

    cols   (N*OH*OW, C*kh*kw)  @  w_flat (C*kh*kw, O)  ->  y_flat (N*OH*OW, O)

Implement the four functions below. `naive_conv2d` is complete and is your
shape reference; `torch.nn.functional.conv2d` in the tests is the numeric one.

    .venv/bin/python -m pytest w1/conv -q
"""

import numpy as np


def im2col(x, kh, kw, stride=1, pad=0):
    """x (N,C,H,W) -> cols (N*OH*OW, C*kh*kw).

    Row (n, i, j) is the patch at output position (i, j) for batch n, flattened
    in C-major order: channel first, then kernel row, then kernel column.
    """
    # compute the output shape
    N, C, H, W = x.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    raise NotImplementedError


def col2im(cols, x_shape, kh, kw, stride=1, pad=0):
    """Adjoint of im2col: (N*OH*OW, C*kh*kw) -> (N,C,H,W).

    Each patch is scattered back to where it came from, and overlapping
    positions are SUMMED. The padding border is dropped at the end.
    """
    raise NotImplementedError


def conv2d_forward(x, w, b, stride=1, pad=0):
    """x (N,C,H,W), w (O,C,kh,kw), b (O,) -> y (N,O,OH,OW)."""
    raise NotImplementedError


def conv2d_backward(dy, x, w, b, stride=1, pad=0):
    """Return (dx, dw, db) given dy, which has the shape of y.

    All three are needed: dx for the upstream layer, dw and db for the optimizer.
    """
    raise NotImplementedError


def naive_conv2d(x, w, b, stride=1, pad=0):
    """Explicit-loop convolution. Complete — use it to check shapes."""
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    y = np.zeros((N, O, OH, OW))
    for n in range(N):
        for o in range(O):
            for i in range(OH):
                for j in range(OW):
                    patch = xp[n, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
                    y[n, o, i, j] = np.sum(patch * w[o]) + b[o]
    return y
