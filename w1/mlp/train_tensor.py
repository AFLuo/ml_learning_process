"""Day 3 — train an MLP with YOUR Tensor engine.

Fill in the TODO block inside the training loop. Nothing else needs changing.

    .venv/bin/python w1/mlp/train_tensor.py

then check it against the PyTorch reference:

    .venv/bin/python w1/mlp/compare.py
"""

import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tensor"))

import numpy as np

# macOS Accelerate BLAS reports bogus FP flags on some matmul shapes
# (e.g. (200,2) @ (2,16)). Silence only that message; real overflow elsewhere
# still warns, and a diverging loss still shows up as inf/nan.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from tensor import Tensor

from data import init_params, make_moons


def accuracy(logits, y):
    """logits: (N,1) or (N,), y: (N,) in {-1,+1}."""
    pred = (np.asarray(logits).reshape(-1) > 0).astype(float) * 2.0 - 1.0
    return float((pred == y).mean())


def train(epochs=300, lr=0.3, width=16, seed=0, verbose=False):
    X, y = make_moons(seed=seed)
    p = init_params(width)

    X_t = Tensor(X)                       # (N, 2)
    t = Tensor(y.reshape(-1, 1))          # (N, 1), entries in {-1, +1}
    W1, b1, W2, b2 = (Tensor(p[k]) for k in ("W1", "b1", "W2", "b2"))
    leaves = (W1, b1, W2, b2)
    N = X.shape[0]

    losses = []
    for epoch in range(epochs):
        # ------------------------------------------------------------------
        # TODO — implement these four steps. `loss` must end up a Tensor.
        #
        # 1. forward:   z1 = X_t @ W1 + b1
        #               h = z1.relu()
        #               logits = h @ W2 + b2
        
        #
        # 2. loss:      loss = (1.0 + (t * logits * -1.0).exp()).log().sum() / N
        #               (no unary minus on Tensor, so multiply by -1.0)
        #
        # 3. backward:  loss.backward()
        #
        # 4. step:      for leaf in leaves:
        #                   leaf.data -= lr * leaf.grad
        #               (backward() zeroes grads itself — no manual zeroing)
        # ------------------------------------------------------------------
        # forward pass
        z1 = X_t @ W1 + b1
        h = z1.relu()
        logits = h @ W2 + b2
        # computing loss
        loss = ((1 + (t*logits*(-1.0)).exp()).log()).sum() / N
        # backward pass
        loss.backward()
        # update params
        for leaf in leaves:
            leaf.data -= lr * leaf.grad
        
        losses.append(float(loss.data))
        if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}   loss {losses[-1]:.6f}")

    trained = {"W1": W1.data, "b1": b1.data, "W2": W2.data, "b2": b2.data}
    return losses, trained


if __name__ == "__main__":
    losses, params = train(verbose=True)
    X, y = make_moons(seed=0)
    logits = np.maximum(X @ params["W1"] + params["b1"], 0.0) @ params["W2"] + params["b2"]
    print(f"\nloss {losses[0]:.6f} -> {losses[-1]:.6f}")
    print(f"train accuracy {accuracy(logits, y):.3f}")
