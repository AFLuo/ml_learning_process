"""Day 4 benchmark: three ways to compute the same convolution.

    .venv/bin/python w1/conv/bench.py

Config: N=32, C=3, H=W=64, O=16, k=3, s=1, p=1 (the plan's target size).
The loop version is measured on a smaller batch and scaled linearly, because it
takes minutes at full size.
"""

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view

from conv import im2col, naive_conv2d

N, C, H, W, O, k = 32, 3, 64, 64, 16, 3
S, P = 1, 1
OH = (H + 2 * P - k) // S + 1

rng = np.random.default_rng(0)
x = rng.standard_normal((N, C, H, W))
w = rng.standard_normal((O, C, k, k))
b = rng.standard_normal(O)

w_flat = w.reshape(O, -1).T                        # (K, O)
win = sliding_window_view(x, (k, k), axis=(2, 3))  # (N,C,OH,OW,k,k), a view, 0 bytes


def best(fn, repeat=3):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def im2col_matmul():
    cols = im2col(x, k, k, S, P)
    return (cols @ w_flat + b).reshape(N, OH, OH, O).transpose(0, 3, 1, 2)


def window_einsum():
    return np.einsum("ncijab,ocab->noij", win, w, optimize=True) + b[None, :, None, None]


def torch_ref():
    return F.conv2d(torch.tensor(x), torch.tensor(w), torch.tensor(b), stride=S, padding=P)


naive_small = best(lambda: naive_conv2d(x[:4], w, b, S, P), repeat=1)

rows = [
    ("torch F.conv2d (reference)", best(torch_ref, 2), "full batch, float64 CPU"),
    ("sliding_window_view + einsum", best(window_einsum), "full batch, patches never materialised"),
    ("im2col + matmul", best(im2col_matmul), "full batch, 28 MB patch buffer"),
    ("naive Python loops", naive_small * (N / 4), "measured on N=4, scaled x8"),
]

naive_time = rows[-1][1]
print(f"\nconfig: N={N}, C={C}, H=W={H}, O={O}, k={k}, s={S}, p={P}")
print(f"cols would be {(N * OH * OH) * (C * k * k) * 8 / 1e6:.1f} MB")
print(f"MACs: {(N * OH * OH) * (C * k * k) * O / 1e6:.1f} M\n")
print("| implementation | time | speedup vs naive | note |")
print("|---|---|---|---|")
for name, t, note in rows:
    print(f"| {name} | {t * 1e3:.1f} ms | {naive_time / t:.0f}x | {note} |")
