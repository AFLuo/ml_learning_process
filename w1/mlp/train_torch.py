"""Day 3 reference: the same MLP, same init, same loss, in PyTorch.

This file is complete — read it when your Tensor version disagrees.
"""

import warnings

import numpy as np
import torch

# Same workaround as train_tensor.py: this BLAS sets bogus FP flags in matmul.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from data import init_params, make_moons


def train(epochs=300, lr=0.3, width=16, seed=0, verbose=False):
    X, y = make_moons(seed=seed)
    p = init_params(width)

    X_t = torch.tensor(X, dtype=torch.float64)
    t = torch.tensor(y.reshape(-1, 1), dtype=torch.float64)
    W1 = torch.tensor(p["W1"], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor(p["b1"], dtype=torch.float64, requires_grad=True)
    W2 = torch.tensor(p["W2"], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor(p["b2"], dtype=torch.float64, requires_grad=True)
    leaves = (W1, b1, W2, b2)
    N = X.shape[0]

    losses = []
    for epoch in range(epochs):
        z1 = torch.relu(X_t @ W1 + b1)
        logits = z1 @ W2 + b2
        loss = torch.log1p(torch.exp(t * logits * -1.0)).sum() / N
        loss.backward()
        with torch.no_grad():
            for leaf in leaves:
                leaf -= lr * leaf.grad
                leaf.grad.zero_()
        losses.append(float(loss.detach()))
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}   loss {losses[-1]:.6f}")

    trained = {k: leaf.detach().numpy() for k, leaf in zip(("W1", "b1", "W2", "b2"), leaves)}
    return losses, trained


if __name__ == "__main__":
    losses, params = train(verbose=True)
    X, y = make_moons(seed=0)
    logits = np.maximum(X @ params["W1"] + params["b1"], 0.0) @ params["W2"] + params["b2"]
    acc = float(((logits.reshape(-1) > 0) == (y > 0)).mean())
    print(f"\nloss {losses[0]:.6f} -> {losses[-1]:.6f}")
    print(f"train accuracy {acc:.3f}")
