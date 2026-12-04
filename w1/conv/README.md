# Day 4 — convolution as `im2col` + matmul

**Done when** this prints `9 passed`:

```bash
.venv/bin/python -m pytest w1/conv -q
```

The idea in one line: a convolution is a matrix multiply between **every image
patch** and the **flattened kernel**.

$${\underbrace{\text{cols}}_{(N \cdot O_H O_W)\ \times\ (C k_h k_w)}} \; @ \; {\underbrace{w_{\text{flat}}}_{(C k_h k_w)\ \times\ O}} \;=\; {\underbrace{y_{\text{flat}}}{(N \cdot O_H O_W)\ \times\ O}}$$

## Files

| file | what it is |
|---|---|
| `conv.py` | **your job**: four functions |
| `test_conv.py` | the contract, against `torch.nn.functional.conv2d` |
| `naive_conv2d` (in `conv.py`) | complete loop version, for shape checks |

## What to implement

1. `im2col(x, kh, kw, stride, pad)` — `(N,C,H,W)` → `(N·OH·OW, C·kh·kw)`.
   Row `(n, i, j)` is the patch at output position `(i, j)` of batch `n`, flattened
   **channel first**, then kernel row, then kernel column.
2. `col2im(cols, x_shape, kh, kw, stride, pad)` — the adjoint: scatter each row back
   to its patch position and **sum** where patches overlap, then drop the padding.
3. `conv2d_forward(x, w, b, stride, pad)` — build `cols`, flatten `w` to
   `(C·kh·kw, O)`, matmul, add `b`, reshape back to `(N,O,OH,OW)`.
4. `conv2d_backward(dy, x, w, b, stride, pad)` — return `(dx, dw, db)`.

## Hints

- Output size: $O_H=\lfloor (H + 2p - k_h)/s \rfloor + 1$, same for $W$.
- `np.pad(x, ((0,0),(0,0),(p,p),(p,p)))` gives you the padded image.
- The tricky part is **layout**, not calculus. `y_flat` is `(N·OH·OW, O)`; to get
  `(N,O,OH,OW)` you reshape to `(N,OH,OW,O)` and then transpose axes `(0,3,1,2)`.
  Every backward step has to undo exactly that.
- With `dyf = dy.transpose(0,2,3,1).reshape(N*OH*OW, O)` and `wf = w.reshape(O,-1).T`:
  `dcols = dyf @ wf.T`, `dw = (cols.T @ dyf).T.reshape(w.shape)`, `db = dyf.sum(0)`.
- `col2im` is where `dx` comes from, and it is the only place where the sum over
  overlapping patches appears. If `dx` is wrong only at the borders, suspect the
  padding removal.
- Sanity check before the tests: `naive_conv2d` and your forward must agree exactly.

## Stretch (only after the tests pass)

Benchmark the two on a real size: `x (32,3,64,64)`, `w (16,3,3,3)`, stride 1, pad 1.
The loop version will take seconds; the im2col version should be 10–100× faster.
Write the numbers in `w1/conv/benchmarks.md` — this is the first time the plan asks
you to measure rather than just implement, and it is exactly what cuDNN does
internally ("implicit GEMM").
