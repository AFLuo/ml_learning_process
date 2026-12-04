# Day 3 — train an MLP with your own Tensor engine

> What an MLP actually is, formulated with the exact shapes used here:
> [MLP_MATH.md](MLP_MATH.md). Read it before the four steps if the goal isn't clear.

**Done when** this prints `PASS`:

```bash
.venv/bin/python w1/mlp/compare.py
```

It trains the same model twice — once with your `Tensor`, once with PyTorch —
from *identical* initial weights, and checks the loss curves and final weights
agree to $10^{-6}$.

## Files

| file | what it is |
|---|---|
| `data.py` | two-moons dataset + He init. Given, don't change: both trainers must share it |
| `train_tensor.py` | **your job** — one TODO block inside the loop |
| `train_torch.py` | the reference, complete. Read it when you disagree |
| `compare.py` | the check |
| `fig/mlp_tikz.tex` → `fig/mlp_tikz.pdf` | architecture figure, TikZ |

## Figure

The $2 \to 16 \to 1$ network, as a PDF in [fig/mlp_tikz.pdf](fig/mlp_tikz.pdf); the
TikZ source sits next to it.

```bash
bash w1/mlp/fig/build.sh        # -> w1/mlp/fig/mlp_tikz.pdf
```

PDF only, so Markdown previews will not inline it — open the file, or use
`\includegraphics{fig/mlp_tikz.pdf}` from LaTeX. Change `16` by editing the
`\foreach` bound and the label together.

## What to implement

Inside the loop in `train_tensor.py`, four steps:

1. **forward** — `z1 = X_t @ W1 + b1`, `h = z1.relu()`, `logits = h @ W2 + b2`
2. **loss** — mean over examples of $\log\left(1+e^{-y z}\right)$, i.e. logistic
   loss on the logits, with $y\in\{-1,+1\}$
3. **backward** — `loss.backward()`
4. **step** — for each parameter, `leaf.data -= lr * leaf.grad`

`X_t` and `t` are already wrapped as `Tensor`s, and `leaves` is the tuple of the
four parameters, so you don't need to touch anything outside the loop.

## Hints

- **Shapes:** `X_t` is `(200,2)`, `W1` is `(2,16)`, `b1` is `(16,)`, `h` is `(200,16)`,
  `W2` is `(16,1)`, `b2` is `(1,)`, `logits` is `(200,1)`, `t` is `(200,1)`. The bias
  broadcast is the only place shapes differ.
- **No unary minus:** `Tensor` has no `__neg__`, so write `t * logits * -1.0`, not
  `-(t * logits)`.
- **`mean` doesn't exist:** use `.sum() / N`.
- **No manual zeroing:** `backward()` zeroes every gradient at the start, so each
  epoch starts clean. (In PyTorch you must zero manually — that's why the reference
  has `leaf.grad.zero_()`.)
- **Print inside the loop** while debugging: loss should fall smoothly from about
  $0.7$ toward $0.1$. If it goes to `nan`, lower `lr`.
- If `compare.py` fails on weights but not loss, the step rule differs: check you
  update **after** `backward()` and use the same `lr`.

## Stretch (only if it went fast)

- Minibatches of 32 instead of full-batch: slice `X_t.data` and `t.data`, rebuild the
  graph per batch, and step per batch.
- Print the decision boundary by evaluating the model on a grid.
- Change `width` and watch how the loss curve changes.
