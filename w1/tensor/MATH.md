# Tensor autograd: the minimum

Day 1 differentiated scalars. Day 2 does the same with arrays. Exactly two things
change: the local derivative becomes a table (the **Jacobian**), and the chain rule
becomes a matrix product. That is the whole delta.

## 1. Derivative = sensitivity

For a scalar loss $L$ and an array $x$, the gradient $\partial L/\partial x$ is an
array **of the same shape as $x$**: entry $j$ answers "if I nudge $x_j$, how much
does $L$ move?"

For one op $y=f(x)$ with $x\in\mathbb{R}^n$, $y\in\mathbb{R}^m$, the local
derivative is the table of all pairwise partials:

$$J\in\mathbb{R}^{m\times n},\qquad J_{ij}=\frac{\partial y_i}{\partial x_j}$$

Every entry is an ordinary one-variable derivative: freeze all other inputs,
differentiate with respect to one.

## 2. The one rule the engine uses

Backward receives $g_y=\partial L/\partial y$ (same shape as $y$) and must produce
$g_x=\partial L/\partial x$ (same shape as $x$):

$$g_x=J^{\top}g_y$$

Component by component:

$$(g_x)_j=\sum_i\frac{\partial y_i}{\partial x_j}\,(g_y)_i$$

Read it as: **each input collects a weighted sum over all outputs**, and the weight
is how much the loss cares about that output. The transpose is forced by shapes:
$J^{\top}$ is $n\times m$, $g_y$ is $m$, so $g_x$ is $n$. There is nothing deeper to
it than that.

## 3. Why $J$ is never built

$J$ has $m\cdot n$ entries. For a $4096\to16384$ layer that is about 67 million per
op, and for the weights it is far worse. Nobody materialises it. Instead each op
ships a closed form for $J^{\top}g_y$, which costs about the same as the forward pass:

| op | forward | backward |
|---|---|---|
| elementwise $y_i=f(x_i)$ | $y_i=f(x_i)$ | $g_x=g_y\odot f'(x)$ |
| add, $b$ broadcast | $y=x+b$ | $g_x=g_y$, $g_b=\sum_{\text{batch}}g_y$ |
| linear $Y=XW$ | $Y=XW$ | $g_X=g_Y\,W^{\top}$, $g_W=X^{\top}g_Y$ |
| reduce $y=\sum_{\text{axis}}x$ | sum | $g_x=\mathrm{broadcast}(g_y,\ x.\mathrm{shape})$ |
| transpose $y=x^{\top}$ | transpose | $g_x=g_y^{\top}$ |
| relu $y=\max(0,x)$ | max | $g_x=g_y\odot\mathbf{1}[x>0]$ |

## 4. Worked example: $y=xW$

With $y_j=\sum_i x_i W_{ij}$, $x=(2,3)$, $W=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, we
get $y=(11,16)$.

The local table is $J_{ji}=\partial y_j/\partial x_i=W_{ij}$, i.e. $J=W^{\top}$.

**Case A, $L=y_1+y_2$**, so $g_y=(1,1)$:

$$g_x=J^{\top}g_y=W g_y=\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}1\\1\end{pmatrix}=\begin{pmatrix}3\\7\end{pmatrix}$$

**Case B, $L=2y_1-y_2$**, so $g_y=(2,-1)$:

$$g_x=W g_y=\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}2\\-1\end{pmatrix}=\begin{pmatrix}0\\2\end{pmatrix}$$

Check the first component by hand: $2\cdot W_{11}+(-1)\cdot W_{12}=2\cdot 1-2=0$. ✓

**Weights of the same op:** $\partial L/\partial W_{ij}=x_i\,(g_y)_j$, so

$$g_W=x^{\top}g_y=\begin{pmatrix}2\\3\end{pmatrix}\begin{pmatrix}2&-1\end{pmatrix}=\begin{pmatrix}4&-2\\6&-3\end{pmatrix}$$

So a linear layer has exactly two rules: $g_X=g_Y W^{\top}$ and $g_W=X^{\top}g_Y$.

## 5. The only invariant worth asserting

$$\mathrm{shape}(\text{grad})=\mathrm{shape}(\text{data})\quad\text{for every node}$$

Two cases where it is easy to get wrong:

- **broadcast:** $X$ is $(4,3)$ and $b$ is $(3,)$, so $g_b$ must be summed over the
  four rows and come out as $(3,)$;
- **reduction:** $x.\text{sum}()$ returns a scalar, so $g_x$ must be broadcast back
  to the shape of $x$.

A mismatch means a missing sum or a missing transpose. That single assert catches
most bugs in a tensor engine.

## 6. Five things to remember

1. A derivative is a sensitivity: "nudge this, how much does the loss move".
2. Chain rule: multiply sensitivities along a path, **add** across paths.
3. The backward rule is $g_x=J^{\top}g_y$, with shapes forcing the transpose.
4. Gradients accumulate, so zero them before each backward.
5. Every gradient has the shape of its own tensor.

## 7. Optional: the names

Some texts call $g_x=J^{\top}g_y$ a "vector-Jacobian product" and $Jv$ a
"Jacobian-vector product". The names describe which side the vector enters from;
they do not change any computation. Nothing about dual spaces, tangents or
cotangents is needed for this project.
