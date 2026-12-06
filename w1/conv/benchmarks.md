# Day 4 benchmarks

One convolution, four implementations. Measured on Apple M5, 24 GB, macOS 26.5,
Python 3.9.6, numpy 2.0.2, torch 2.8.0 (CPU, float64).

**Config:** $N=32$, $C=3$, $H=W=64$, $O=16$, $k=3$, $s=1$, $p=1$.

| implementation | time | speedup vs naive | note |
|---|---|---|---|
| `torch F.conv2d` | 2.1 ms | 1908× | reference, float64 CPU |
| `sliding_window_view + einsum` | 4.6 ms | 876× | patches never materialised |
| `im2col + matmul` | 73.9 ms | 55× | 28.3 MB patch buffer |
| `naive_conv2d` (Python loops) | 4038 ms | 1× | measured on $N=4$, scaled ×8 |

Derived quantities: `cols` would be 28.3 MB, and the convolution is 56.6 M MACs.

## What the numbers actually say

**The `im2col` line is not a fair indictment of `im2col`.** It runs 131k Python
iterations to fill `cols`, so 73.9 ms is mostly interpreter overhead, not memory
traffic. Written in C or on a GPU, the same patch copy would take a few
milliseconds — the 28.3 MB write at ~10 GB/s is roughly 3 ms. The lesson is about
*where* the loop lives, not about the algorithm.

**The honest ranking for this codebase:**

1. `torch` (2.1 ms) — fused, vectorised kernels, no Python loop.
2. `window_view + einsum` (4.6 ms) — no patch buffer at all; numpy's `einsum`
   (with `optimize=True`) contracts over the strided view directly. 16× faster
   than our `im2col` for the same reason torch is: less Python.
3. `im2col + matmul` (73.9 ms) — correct, readable, and dominated by a loop that
   should not be in Python.
4. `naive` (4.0 s) — 2000× slower than torch, and the phase is almost entirely
   Python interpreter time.

**Scaling intuition:** naive is $O(N O O_H O_W C k^2)$ Python-level operations;
`im2col` moves the inner loops into BLAS, leaving only $O(N O_H O_W)$ Python
iterations; `einsum` and torch eliminate the Python-level loops entirely. Each
step is one fewer interpreter boundary.

## Why this matters for the infra goal

- The patch buffer is **28.3 MB for a 3.1 MB input** — 9× memory amplification for
  $k=3$, $C=3$. It grows with $C$, which is why deeper layers hurt more.
- `einsum` beating `im2col + matmul` is the CPU echo of **implicit GEMM**: same
  arithmetic, no materialisation. cuDNN/CUTLASS take the same idea further by
  tiling into shared memory so the patches are generated *inside* the GEMM loop.
- On a GPU the ranking would be sharper still: the naive version would be
  thousands of times slower, and the difference between materialising and not
  materialising would show up as a bandwidth wall.

## Reproducing

```bash
.venv/bin/python w1/conv/bench.py
```

Caveats: single machine, float64 CPU, `naive` extrapolated from $N=4$, times are
the minimum of 3 runs. Absolute numbers are not comparable to GPU literature;
the ratios are the point.
