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
    # im2col converts the whole batch of N images into a 2D array, including each channel.

    # compute how many jumps in cols and rows
    N, C, H, W = x.shape
    # pad data with zeros
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    cols = np.zeros((N * OH * OW, C * kh * kw), dtype = x.dtype)

    # each image
    for n in range(N):
        # slide from top to bottom
        for oh in range(OH):
            # slide from left to right
            for ow in range(OW):
                patches = xp[n, :, oh * stride:oh * stride + kh, ow * stride:ow * stride + kw]
                cols[n * OH * OW + oh * OW + ow] = patches.flatten()
    return cols


def col2im(cols, x_shape, kh, kw, stride=1, pad=0):
    """Adjoint of im2col: (N*OH*OW, C*kh*kw) -> (N,C,H,W).

    Each patch is scattered back to where it came from, and overlapping
    positions are SUMMED. The padding border is dropped at the end.
    """
    N, C, H, W = x_shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    assert cols.shape == (N * OH * OW, C * kh * kw), f"{cols.shape} vs {(N*OH*OW, C*kh*kw)}"
    # prepare padded xp
    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype = cols.dtype)
    for n in range(N):
        for oh in range(OH):
            for ow in range(OW):
                patch = cols[n * OH * OW + oh * OW + ow].reshape(C, kh, kw)
                # here we use "+=" to sum overlapping grads
                xp[n, :, oh * stride:oh * stride + kh, ow * stride:ow * stride + kw] += patch
    if pad:
        return xp[:, :, pad:-pad, pad:-pad]
    else:
        return xp

def conv2d_forward(x, w, b, stride=1, pad=0):
    """x (N,C,H,W), w (O,C,kh,kw), b (O,) -> y (N,O,OH,OW)."""
    N, C, H, W = x.shape
    kh = w.shape[2]
    kw = w.shape[3]
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    cols = im2col(x, kh, kw, stride=stride, pad=pad)
    w_flat = w.reshape((w.shape[0], -1))  # (O, C*kh*kw)
    y_flat = cols @ w_flat.T + b
    return y_flat.reshape((N, OH, OW, w.shape[0])).transpose(0, 3, 1, 2)  # (N,O,OH,OW)

def conv2d_backward(dy, x, w, b, stride=1, pad=0):
    """Return (dx, dw, db) given dy, which has the shape of y.

    All three are needed: dx for the upstream layer, dw and db for the optimizer.
    """
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros_like(b)

    # (M, K) = (N*OH*OW, C*kh*kw), (K, O) = (C*kh*kw, O)
    cols = im2col(x, kh, kw, stride=stride, pad=pad)
    # (M, O) = (N*OH*OW, O)
    dy_flat =dy.transpose(0,2,3,1).reshape(N * OH * OW, O)
    # (M, O) @ (O, K) = (M, K)
    dcols = dy_flat @ w.reshape(O, -1)
    # (M, K).T * (M, O) = (K, O) --> (O, K) --> (O, C, kh, kw)
    dw = (cols.T @ dy_flat).T.reshape(w.shape)
    # (M, O) -> (O, )
    db = dy_flat.sum(axis=0)
    # (N*OH*OW, C*kh*kw) -> (N,C,H,W)
    dx = col2im(dcols, x.shape, kh, kw, stride=stride, pad=pad)

    return dx, dw, db
    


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
