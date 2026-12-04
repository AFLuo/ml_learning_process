# Convolution: the math

## 1. The definition

Convolution slides a kernel over the image and takes a dot product at each
position. With batch $n$, output channel $o$, output position $(i, j)$:

$$y[n,o,i,j]=\sum_{c}\sum_{a}\sum_{b} x[n,\,c,\,is+a-p,\; js+b-p]\; w[o,c,a,b] + b[o]$$

Positions outside the image count as $0$ (that is what padding means). Output size:

$$O_H=\left\lfloor\frac{H+2p-k_h}{s}\right\rfloor+1 \qquad O_W=\left\lfloor\frac{W+2p-k_w}{s}\right\rfloor+1$$

## 2. Shapes

| name | shape | meaning |
|---|---|---|
| $x$ | $(N, C, H, W)$ | batch, channels, height, width |
| $w$ | $(O, C, k_h, k_w)$ | filters |
| $b$ | $(O,)$ | one bias per output channel |
| $y$ | $(N, O, O_H, O_W)$ | output |
| cols | $(N O_H O_W,\; C k_h k_w)$ | one patch per row |
| $w_{\text{flat}}$ | $(C k_h k_w,\; O)$ | filters, flattened |

## 3. `im2col`: patches become rows

Every output position corresponds to one patch of the input. `im2col` lays those
patches out as rows, so a whole convolution becomes one matrix multiply.

Two index rules define it completely:

$$\text{row}=n\,(O_H O_W)+i\,O_W+j \qquad \text{col}=c\,(k_h k_w)+a\,k_w+b$$

Row order: batch first, then output row $i$, then output column $j$.
Column order: channel first, then kernel row $a$, then kernel column $b$.

Hand example, $x$ is $3\times3$ with values $0..8$, $k=2$, $s=1$, $p=0$:

| patch position | patch | row of `cols` |
|---|---|---|
| $(0,0)$ | $\begin{pmatrix}0&1\\3&4\end{pmatrix}$ | $[0,1,3,4]$ |
| $(0,1)$ | $\begin{pmatrix}1&2\\4&5\end{pmatrix}$ | $[1,2,4,5]$ |
| $(1,0)$ | $\begin{pmatrix}3&4\\6&7\end{pmatrix}$ | $[3,4,6,7]$ |
| $(1,1)$ | $\begin{pmatrix}4&5\\7&8\end{pmatrix}$ | $[4,5,7,8]$ |

So `cols` is $(4, 4)$: four patches, each flattened to four numbers.

## 4. `col2im`: the reverse, but summing

Going back, several patches can cover the same pixel, so the reverse operation
**adds** their contributions instead of overwriting. With `cols` all ones,
$k=2$, $s=1$, $p=0$ on a $3\times3$ image, every pixel is covered

$$1, 2, 1 \quad\text{/}\quad 2, 4, 2 \quad\text{/}\quad 1, 2, 1$$

times, which is exactly the array `col2im` must return.

`col2im` is the adjoint of `im2col`, and that is why the gradient flows back
through it: $\bar{x}=\text{col2im}(\bar{\text{cols}})$.

## 5. Forward: one matmul

Flattening the filters to $w_{\text{flat}}$ of shape $(C k_h k_w, O)$:

$$\underbrace{\text{cols}}_{M\times K} \; @ \; \underbrace{w_{\text{flat}}}_{K\times O} + b \;=\; \underbrace{y_{\text{flat}}}_{M\times O}$$

with $M=N O_H O_W$ and $K=C k_h k_w$. To get $y$ back in image layout:

$$y_{\text{flat}}\,(M,O)\;\to\;(N,O_H,O_W,O)\;\xrightarrow{\text{transpose }(0,3,1,2)}\;(N,O,O_H,O_W)$$

## 6. Backward

Given $\bar{y}$ with the shape of $y$, undo the same three steps:

$$\bar{y}_{\text{flat}} = \bar{y}\text{.transpose}(0,2,3,1)\text{.reshape}(M, O)$$

Then the three gradients are the linear-layer rules you already used on Day 3:

$$\bar{\text{cols}} = \bar{y}_{\text{flat}}\, w_{\text{flat}}^{\top} \qquad \bar{w}_{\text{flat}} = \text{cols}^{\top}\,\bar{y}_{\text{flat}} \qquad \bar{b} = \sum_{n,i,j}\bar{y}_{\text{flat}}$$

and finally $\bar{x} = \text{col2im}(\bar{\text{cols}}, \text{shape of }x)$.

Note what is *not* needed: no per-pixel loop, no new derivative. Convolution is
linear in $x$, in $w$ and in $b$, so it reuses the matmul rules exactly.

## 7. Cost, and why this is the "infra" day

`cols` holds $N O_H O_W C k_h k_w$ numbers. For a $32\times3\times64\times64$ batch
with 16 filters of $3\times3$ that is about $32\times64\times64\times3\times9\approx3.5\text{M}$ numbers — more memory than the input itself. Materialising patches is
the price of turning convolution into GEMM. cuDNN avoids the copy with *implicit
GEMM*: same arithmetic, patches generated on the fly inside the kernel. That is the
gap the Day 4 benchmark measures.

## 8. Checks you can do by hand

1. The $3\times3$ / $k=2$ table in §3 must match `im2col` exactly.
2. `col2im` on all-ones `cols` must give the $1,2,1/2,4,2/1,2,1$ array.
3. With $p=1$ on a $2\times2$ image and $k=3$, the first patch is
   $\begin{pmatrix}0&0&0\\0&0&1\\0&2&3\end{pmatrix}$.
4. If `dx` is wrong only at the borders, the padding crop in `col2im` is off by one.
