# The mathematics of scalar → tensor autograd

Day 1's engine differentiates functions $f : \mathbb{R} \to \mathbb{R}$. Day 2's
differentiates $f : \mathbb{R}^n \to \mathbb{R}^m$. This note is the formal version
of that step: what the derivative *becomes*, and why every backward rule you are
about to write is forced rather than chosen.

## 1. The setting

Every node is a vector (a rectangular grid of reals); the loss is always a single
number:

$$
L = \ell(\dots) \in \mathbb{R},
\qquad
v \in \mathbb{R}^{n_1 \times \dots \times n_k}
$$

So composition still gives $f : \mathbb{R}^N \to \mathbb{R}$, where $N$ is the total
element count. Scalars are the special case $N = 1$.

## 2. The derivative is promoted from a number to a matrix

For one op $y = f(x)$ with $x \in \mathbb{R}^n$, $y \in \mathbb{R}^m$:

$$
J = \frac{\partial y}{\partial x} \in \mathbb{R}^{m \times n},
\qquad
J_{ij} = \frac{\partial y_i}{\partial x_j}
$$

The chain rule becomes matrix multiplication:

$$
z = g(y), \;\; y = f(x)
\quad \Longrightarrow \quad
\frac{\partial z}{\partial x}
= \frac{\partial z}{\partial y} \, \frac{\partial y}{\partial x}
= J_g \, J_f
$$

For scalars $m = n = 1$ and this is ordinary multiplication. **Same theorem, one
rank up.** That is the entire conceptual delta — everything else is bookkeeping
about which contraction to perform.

## 3. What the backward pass computes: the adjoint, not the Jacobian

Define the **cotangent** of a node as $\bar{v} = \partial L / \partial v$, always
shaped like $v$. For an op $y = f(x)$:

$$
\boxed{\;\bar{x} = J^{\top} \bar{y}\;}
\tag{VJP}
$$

Proof, one line:

$$
\frac{\partial L}{\partial x_i}
= \sum_j \frac{\partial y_j}{\partial x_i} \frac{\partial L}{\partial y_j}
= \left( J^{\top} \bar{y} \right)_i
$$

So backward applies the **transpose** of the local Jacobian to the incoming
cotangent. The Jacobian itself is never formed: for a $4096 \to 16384$ layer it
would be $67$M entries, while the VJP is a single matrix–vector product.

The forward-mode mirror image is the **JVP**,

$$
\dot{y} = J \, \dot{x}
$$

which propagates tangent vectors forward. Reverse mode produces VJPs; that is all
"backprop" means.

## 4. Why it is a transpose: the inner-product identity

With $\langle \cdot, \cdot \rangle$ the Euclidean (or Frobenius) inner product, the
adjoint of a linear map $A$ is the unique $A^{\top}$ satisfying, for every $\dot{x}$,

$$
\left\langle \bar{y},\, A \dot{x} \right\rangle
= \left\langle A^{\top} \bar{y},\, \dot{x} \right\rangle
\tag{adjoint}
$$

Every backward rule in the table below is the unique map satisfying this identity.
And because transposition reverses composition,

$$
(J_1 J_2)^{\top} = J_2^{\top} J_1^{\top}
$$

the sweep must run in **reverse** order. Day 1's topological requirement and Day 2's
firing order are two shadows of this one algebraic fact.

## 5. The rules are adjoints of specific linear maps

| forward map | linear in | adjoint | appears as |
|---|---|---|---|
| $x \mapsto f(x)$, elementwise | $x$ locally | $\bar{y} \mapsto f'(x) \odot \bar{y}$ | diagonal $J$ |
| $x \mapsto (x, \dots, x)$, replicate $B$ times | $x$ | $(v_1, \dots, v_B) \mapsto \sum_b v_b$ | **broadcast grads sum** |
| $x \mapsto \mathbf{1}^{\top} x$, sum | $x$ | $u \mapsto u \mathbf{1}$ | **reduction grads broadcast** |
| $W \mapsto XW$, $X$ fixed | $W$ | $\bar{Y} \mapsto X^{\top} \bar{Y}$ | $dW = X^{\top} dY$ |
| $X \mapsto XW$, $W$ fixed | $X$ | $\bar{Y} \mapsto \bar{Y} W^{\top}$ | $dX = dY \, W^{\top}$ |
| $x \mapsto x^{\top}$, transpose | $x$ | $\bar{Y} \mapsto \bar{Y}^{\top}$ | permutation matrix |
| $x \mapsto \operatorname{softmax}(x)$ | — locally | $\bar{y} \mapsto y \odot \left(\bar{y} - \langle y, \bar{y}\rangle \mathbf{1}\right)$ | dense $J = \operatorname{diag}(y) - y y^{\top}$ |

The matmul row, verified with the adjoint identity:

$$
\langle \bar{Y}, X\, dW \rangle_F
= \operatorname{tr}\!\left( \bar{Y}^{\top} X \, dW \right)
= \operatorname{tr}\!\left( (X^{\top}\bar{Y})^{\top} dW \right)
= \langle X^{\top}\bar{Y}, dW \rangle_F
\qquad \blacksquare
$$

That is why it is $dW = X^{\top} dY$ and not $dW = X\, dY$: the transpose is not a
convention, it is the adjoint. When in doubt, write the inner product and the
answer is forced.

## 6. Why shapes differ, and why the cotangent matches the node

Broadcast and reduction are maps $\mathbb{R}^n \to \mathbb{R}^m$ with $m \neq n$,
so $J$ is rectangular and $J^{\top} : \mathbb{R}^m \to \mathbb{R}^n$ — **back to the
input's shape**. Hence the invariant enforced in the Day 2 tests:

$$
\operatorname{shape}(\bar{v}) = \operatorname{shape}(v)
\qquad \text{for every node } v
$$

Formally, $\bar{v}$ lives in the cotangent space of $v$, identified with
$\mathbb{R}^{\operatorname{shape}(v)}$ through the inner product. A gradient whose
shape differs is not "slightly off": it is an element of the wrong space.

## 7. Batch dimensions are a product structure

A batch is $B$ independent copies, so the Jacobian is block-diagonal along the
batch axis, and the gradient with respect to a *shared* parameter is the sum of the
per-example gradients:

$$
\frac{\partial L}{\partial W} = \sum_{b=1}^{B} \frac{\partial L_b}{\partial W}
$$

This is row 2 of §5 again: the batch index is a summed-out coordinate. Hence
$db = \sum_b dY_b$ for a broadcast bias — an adjoint, not a convention.

## 8. Cost, in the same language

| object | size | formed? |
|---|---|---|
| Jacobian $J$ | $m \cdot n$ | never |
| VJP result $J^{\top}\bar{y}$ | $n$ | one per node |
| full gradient over $N$ parameters | $N$ | $\sim 2$–$3$ forward passes |

Reverse mode's cost is independent of $N$ because it computes one VJP per node and
composes them; forward mode would need one JVP per input direction.

## 9. What stays exactly true

| scalar engine | tensor engine |
|---|---|
| local derivative $f'(x)$ | local Jacobian $J$ |
| multiply by $\bar{y}$ | apply $J^{\top}$ |
| add over paths | add cotangents (same shape) |
| reverse topological order | identical — transposition reverses composition |
| $\bar{v} = \partial L / \partial v$ | identical — a cotangent, not a property of the op |

Nothing conceptual is added on Day 2. The scalar engine is the $1 \times 1$ case of
the tensor engine.

## 10. Exercises

**E1.** Derive $dX = dY \, W^{\top}$ from the inner-product identity, without
writing indices.

<details><summary>answer</summary>

$$
\langle \bar{Y}, dX \, W \rangle_F
= \operatorname{tr}\!\left( \bar{Y}^{\top} dX \, W \right)
= \operatorname{tr}\!\left( W \bar{Y}^{\top} dX \right)
= \langle \bar{Y} W^{\top}, dX \rangle_F
$$

so the adjoint sends $\bar{Y} \mapsto \bar{Y} W^{\top}$.
</details>

**E2.** $X \in \mathbb{R}^{4 \times 3}$, $b \in \mathbb{R}^{3}$, and
$y = \sum (X + b)$. What is $db$, and which adjoint produces it?

<details><summary>answer</summary>

$db = (4, 4, 4) \in \mathbb{R}^3$ — the sum of the four rows. The replication
$x \mapsto (x, x, x, x)$ has adjoint "sum the copies"; the batch is the replicated
coordinate.
</details>

**E3.** Why is the softmax Jacobian dense while relu's is diagonal?

<details><summary>answer</summary>

relu acts elementwise, so $\partial y_i / \partial x_j = 0$ for $i \neq j$ —
diagonal. softmax normalises across an axis, so every output depends on every input:
$\partial y_i / \partial x_j = y_i (\delta_{ij} - y_j)$ — dense (and rank-deficient,
but dense).
</details>

**E4.** If $J \in \mathbb{R}^{m \times n}$, why does the VJP cost the same order as
the forward pass even when $mn \gg n$?

<details><summary>answer</summary>

Because $J$ is never formed: the backward applies the op's adjoint once, e.g. a
single product $dY \, W^{\top}$ with the same FLOP count as $XW$. Materialising $J$
would cost $mn$ memory and time.
</details>
