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
| `MATH.md` | the definition, the index rules, the backward derivation |
| `fig/im2col_mpl.pdf` | stride 1 and stride 2 side by side, the patch matrix, the matmul, and why the size uses floor |
| `naive_conv2d` (in `conv.py`) | complete loop version, for shape checks |

## What each function takes and returns

| function | input | returns | what it means |
|---|---|---|---|
| `im2col(x, kh, kw, stride, pad)` | `x (N,C,H,W)` | `cols (N·OH·OW, C·kh·kw)` | one **patch per row**, flattened channel-first, then kernel row, then kernel column |
| `col2im(cols, x_shape, kh, kw, stride, pad)` | `cols (N·OH·OW, C·kh·kw)`, `x_shape = (N,C,H,W)` | `dx (N,C,H,W)` | scatter each patch back to where it came from, **summing** overlaps, then crop the padding |
| `conv2d_forward(x, w, b, stride, pad)` | `x (N,C,H,W)`, `w (O,C,kh,kw)`, `b (O,)` | `y (N,O,OH,OW)` | im2col → matmul → add bias → reshape/transpose |
| `conv2d_backward(dy, x, w, b, stride, pad)` | `dy` with the shape of `y` | `(dx, dw, db)` | same shapes as `x`, `w`, `b` |

`kh`, `kw` are the **kernel's** height and width — they are not a target shape for
`x`. `im2col` does not reshape `x`; it *extracts patches* from `x` and stacks them.
The clearest way to see it is the $3\times3$, $k=2$ table in
[MATH.md](MATH.md#3-im2col-patches-become-rows): a $3\times3$ image with a $2\times2$
kernel becomes a $4\times4$ matrix of four patches.

Read [MATH.md](MATH.md) before starting; it has the exact index rules.

## Order to implement them

1. `im2col` → `pytest w1/conv -q -k im2col` (2 tests)
2. `col2im` → `-k col2im` (1 test)
3. `conv2d_forward` → `-k "forward or naive"` (3 tests)
4. `conv2d_backward` → `-k backward` (3 tests)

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

## Benchmark

Results for `x (32,3,64,64)`, `w (16,3,3,3)`, stride 1, pad 1: [benchmarks.md](benchmarks.md).
Reproduce with `bash w1/conv/bench.py` (~30 s).

The measured ordering is torch 2.1 ms < window-view + einsum 4.6 ms < im2col 74 ms
< naive 4.0 s. The `im2col` number is dominated by its Python loop, not by the
memory copy — [benchmarks.md](benchmarks.md) explains why, and why `einsum` beating
it is the CPU echo of cuDNN's implicit GEMM.
