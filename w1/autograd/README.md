# Day 1 — Autograd from scratch

> New to autograd? Read [AUTOGRAD.md](AUTOGRAD.md) first — it derives the whole
> algorithm, works two examples by hand, and explains why reverse mode wins.
> Then come back here and implement.

> **After your first attempt**, read [RETROSPECTIVE.md](RETROSPECTIVE.md) — it
> records the six mistakes made on the first pass, with the reasoning behind each
> and the rule that prevents it. Worth more than the tests.

**Timebox:** 2 h. **Definition of done:** `pytest` green, and you can answer the
three questions at the bottom without looking anything up.

```bash
.venv/bin/python -m pytest w1/autograd/test_value.py -q
```

Right now every test fails with `NotImplementedError`. That's the exercise.

## What you're actually building

A **reverse-mode differentiation engine**. Two halves, and only the second one
is interesting:

1. **The easy half** — local derivatives. For each op, `d(out)/d(in)`:

   | op | $out$ | $\partial out/\partial a$ | $\partial out/\partial b$ |
   |---|---|---|---|
   | $a + b$ | $a + b$ | $1$ | $1$ |
   | $a - b$ | $a - b$ | $1$ | $-1$ |
   | $a \, b$ | $ab$ | $b$ | $a$ |
   | $a / b$ | $a/b$ | $1/b$ | $-a/b^{2}$ |
   | $a^{n}$ | $a^{n}$ | $n\,a^{n-1}$ | — |
   | $\operatorname{relu}(a)$ | $\max(0, a)$ | $\mathbf{1}[a > 0]$ | — |
   | $\exp(a)$ | $e^{a}$ | $e^{a}$ | — |
   | $\log(a)$ | $\ln a$ | $1/a$ | — |

2. **The interesting half** — the chain rule over a graph. Each `Value` stores
   the values it was made from. `backward()` must visit nodes so that a node is
   only processed after everything downstream of it has pushed its gradient in.
   That ordering is a **reverse topological sort** — and it must be *iterative*,
   because `test_deep_graph_no_recursion_limit` builds 1500 nodes.

The one-liner that makes it click: a node's gradient is

$$
\bar{n} = \sum_{\text{consumers } c} \frac{\partial c}{\partial n}\; \bar{c}
$$

where $\bar{c} = \partial L / \partial c$ is that consumer's own gradient.

## Hints, not solutions

- Write a helper `_coerce(x)` that turns `3` into `Value(3.0)` so `a + 1` works.
- For the sort: iterative DFS with an explicit stack and a visited set, then
  reverse the order. `networkx` is not allowed, and neither is recursion.
- In `backward()`, zero all grads first (see the repeatability test), then
  `self.grad = 1.0`, then walk.
- `__radd__`, `__rmul__`, `__rsub__`, `__rtruediv__` exist because `1 + a` calls
  `int.__add__` first, which returns `NotImplemented`.

## Checks only you can answer

1. Why does $a + a$ give $\bar{a} = 2$ while $a \cdot 2$ gives $2$?
2. Why must `backward()` zero the grads first, rather than just setting the
   output's grad to 1?
3. In `test_deep_graph_no_recursion_limit`, what exactly breaks if you use
   recursion — and why does the error appear at *backward* time, not build time?

## Stretch (only if the tests went fast)

Reimplement the same engine over numpy arrays: `Value` wraps an `(n,)` vector and
every op does elementwise math, with `backward()` propagating vectors. Same
topology logic, and it's a 20-minute step from scalars to tensors. Do it only
after the scalar version is green.

## What this buys you

Day 2 trains an MLP on MNIST with **this engine** (manual SGD, no torch), then
repeats it in PyTorch so you can watch `.backward()` do what you just wrote.
Everything in the month — attention, KV cache, quantization — assumes this
picture is solid.
