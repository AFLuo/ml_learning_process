"""Day 3 data: two moons, generated locally (no downloads, deterministic)."""

import numpy as np


def make_moons(n_samples=200, noise=0.15, seed=0):
    """Two interleaving half-circles. Returns X (n,2) and y (n,) in {-1,+1}."""
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out

    t = rng.uniform(0.0, np.pi, n_out)
    outer = np.stack([np.cos(t), np.sin(t)], axis=1)

    t = rng.uniform(0.0, np.pi, n_in)
    inner = np.stack([1.0 - np.cos(t), 0.5 - np.sin(t)], axis=1)

    X = np.vstack([outer, inner])
    X = X + noise * rng.standard_normal(X.shape)
    y = np.concatenate([np.ones(n_out), -np.ones(n_in)])

    order = rng.permutation(n_samples)
    return X[order], y[order]


def init_params(width=16, seed=1):
    """He-style init. Both trainers use these exact arrays, so the runs must match."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((2, width)) * np.sqrt(2.0 / 2.0),
        "b1": np.zeros(width),
        "W2": rng.standard_normal((width, 1)) * np.sqrt(2.0 / width),
        "b2": np.zeros(1),
    }
