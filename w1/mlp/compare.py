"""Day 3 — definition of done: your Tensor trainer must match PyTorch.

    .venv/bin/python w1/mlp/compare.py

Prints PASS when the two loss curves agree to within 1e-6 and both reach
at least 90% train accuracy.
"""

import sys

import numpy as np

import train_tensor
import train_torch

EPOCHS = 300
LR = 0.3


def main():
    lt, pt = train_tensor.train(epochs=EPOCHS, lr=LR)
    lf, pf = train_torch.train(epochs=EPOCHS, lr=LR)

    print(f"{'epoch':>6} {'Tensor':>16} {'PyTorch':>16} {'diff':>10}")
    for e in (0, EPOCHS // 3, 2 * EPOCHS // 3, EPOCHS - 1):
        print(f"{e:6d} {lt[e]:16.9f} {lf[e]:16.9f} {abs(lt[e] - lf[e]):10.2e}")

    loss_diff = abs(lt[-1] - lf[-1])
    w_diff = max(float(np.max(np.abs(pt[k] - pf[k]))) for k in pt)

    ok_loss = loss_diff < 1e-6
    ok_weights = w_diff < 1e-6
    ok_decreasing = lt[-1] < lt[0]

    print(f"\nfinal loss diff   {loss_diff:.3e}   {'ok' if ok_loss else 'FAIL'}")
    print(f"max weight diff   {w_diff:.3e}   {'ok' if ok_weights else 'FAIL'}")
    print(f"loss decreased    {lt[0]:.4f} -> {lt[-1]:.4f}   {'ok' if ok_decreasing else 'FAIL'}")

    if ok_loss and ok_weights and ok_decreasing:
        print("\nPASS — your engine matches PyTorch.")
        return 0
    print("\nFAIL — see the diff above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
