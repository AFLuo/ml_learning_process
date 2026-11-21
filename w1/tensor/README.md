# Day 2 — Tensor autograd on numpy

**Timebox:** 2–3 h. **Done:** `pytest w1/tensor -q` → 14 passed.

```bash
.venv/bin/python -m pytest w1/tensor -q
```

You already built the engine. This day is about what changes when a node holds an
**array** instead of a float: the local derivative becomes a **VJP**, and the
sweep itself doesn't change at all.

## What changes, what doesn't

| | Day 1 (`Value`) | Day 2 (`Tensor`) |
|---|---|---|
| node holds | float | ndarray |
| per-node grad | float | ndarray, **same shape as data** |
| local derivative | a number | a VJP rule: `grad_out → grad_in` |
| enumerate / `pending` / ready queue | ✓ | **copy it verbatim** |

The one rule that catches most bugs: **`grad` always has the shape of `data`.** If
a backward produces a different shape, you forgot to undo a broadcast (sum) or a
reduction (broadcast back).

## The VJP rules you need

| forward | backward |
|---|---|
| `y = x + b` (b broadcasts) | `dx = dy`, `db = dy.sum(over broadcast axes)` |
| `y = x * c` elementwise | `dx = c * dy` |
| `Y = X @ W` | `dX = dY @ W.T`, `dW = X.T @ dY` |
| `y = relu(x)` | `dx = dy * (x > 0)` |
| `y = x.sum(axis)` | `dx = broadcast(dy, x.shape)` |
| `y = x.T` | `dx = dy.T` |
| `y = log(x)` | `dx = dy / x` |

Full table with notes: [../autograd/AUTOGRAD.md](../autograd/AUTOGRAD.md) Appendix A.

The formal version — Jacobians, adjoints, and why the transpose is *forced* rather
than conventional — is in [MATH.md](MATH.md). Read it before writing the backward
rules if "VJP" still feels like a recipe.

## Three traps

1. **Broadcasting is undone by summing**, not by ignoring. $(4,3) + (3,)$ gives
   the bias a gradient summed over the batch. A helper like `unbroadcast(g, shape)`
   — sum leading axes, then sum axes where the target dim is 1, `keepdims=True` —
   keeps the rest of the code short and consistent.
2. **Reductions broadcast back.** `sum(axis=0)` removes an axis, so the gradient
   must re-insert it (`expand_dims`) before broadcasting to the input shape.
3. **`__pow__` must not guard integer exponents.** `(-3)**2` is real and
   differentiable; only fractional exponents of negative bases are undefined.
   This is the Day 1 defect, now with a test on it.

## Hints

- `np.asarray(data, dtype=float)` in `__init__`; never mutate `.data` afterwards.
- Promote scalars: `other = other if isinstance(other, Tensor) else Tensor(other)`.
- `sum(axis=None)` should accept both `None` and an int; the test uses both.
- Keep the `assert fired == len(reachable)` — it caught the leaf-reuse bug on Day 1
  and will catch a missed increment here.
- Don't touch `w1/autograd/value.py`; if you find a bug there, fix it there.

## Checks only you can answer

1. Why is `dW = X.T @ dY` and not `X @ dY`? (Write the shapes.)
2. `X` is $(4,3)$, `b` is $(3,)$. Why is `db` the *sum* of `dY` rows?
3. A reduction removes an axis. What must the backward do to put it back?
4. Why does the sweep need no changes at all when nodes hold arrays?

## What Day 3 does with this

Train an MLP with **your** `Tensor` on real data (manual SGD, own cross-entropy),
then reproduce the same run in PyTorch and check the losses match. That comparison
is the real proof the engine is correct — and it's where `pending`-per-graph starts
to matter, because every SGD step rebuilds the graph from the same parameters.
