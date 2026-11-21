# The mathematics of scalar → tensor autograd

Day 1's engine differentiates functions `R → R`. Day 2's differentiates
`Rⁿ → Rᵐ`. This note is the formal version of that step: what the derivative
*becomes*, and why every backward rule you're about to write is forced.

## 1. The setting

Every node is a vector (a grid of reals); the loss is always a single number:

```
L = ℓ(…)  ∈ R,        nodes v ∈ R^{n₁ × … × n_k}
```

So composition still gives `f: R^N → R`, where `N` is the total element count.
Scalars are the special case `N = 1`.

## 2. The derivative is promoted from a number to a matrix

For one op `y = f(x)` with `x ∈ Rⁿ`, `y ∈ Rᵐ`:

```
J = ∂y/∂x ∈ R^{m×n},    J_ij = ∂y_i / ∂x_j
```

The chain rule becomes matrix multiplication:

```
z = g(y),  y = f(x)   ⟹   ∂z/∂x = (∂z/∂y)(∂y/∂x) = J_g · J_f
```

For scalars `m = n = 1` and this is ordinary multiplication. **Same theorem, one
rank up.** That's the entire conceptual delta — the rest is bookkeeping about
which contraction to perform.

## 3. What the backward pass computes: the adjoint, not the Jacobian

Define the **cotangent** of a node: `v̄ = ∂L/∂v`, always shaped like `v`. For an op
`y = f(x)`:

```
x̄ = Jᵀ ȳ                              (VJP)
```

Proof, one line:

```
∂L/∂x_i = Σ_j (∂y_j/∂x_i)(∂L/∂y_j) = (Jᵀ ȳ)_i
```

So backward applies the **transpose** of the local Jacobian to the incoming
cotangent. The Jacobian itself is never formed — for a `(4096 → 16384)` layer it
would be 67M entries, while the VJP is one matmul.

The forward-mode mirror image is the **JVP**, `ẏ = J ẋ`, which propagates tangent
vectors forward. Reverse mode gives VJPs; that's all "backprop" means.

## 4. Why it is a transpose: the inner-product identity

With `⟨·,·⟩` the Euclidean (or Frobenius) inner product, the adjoint of a linear
map `A` is the unique `Aᵀ` satisfying, for all `ẋ`:

```
⟨ȳ, A ẋ⟩ = ⟨Aᵀ ȳ, ẋ⟩
```

Every backward rule you will write is the unique map satisfying this identity.
And because transposition reverses composition,

```
(J₁ J₂)ᵀ = J₂ᵀ J₁ᵀ
```

the sweep runs in **reverse** order. Day 1's topological requirement and Day 2's
ordering requirement are both shadows of this one identity.

## 5. The rules fall out as adjoints of specific linear maps

| forward map | linear in | its adjoint | appears as |
|---|---|---|---|
| `x ↦ f(x)`, elementwise | `x` locally | `ȳ ↦ f'(x) ⊙ ȳ` | diagonal `J` |
| `x ↦ (x, x, …, x)` replication | `x` | `(v₁,…,v_B) ↦ Σ_b v_b` | **broadcast grads sum** |
| `x ↦ 1ᵀx` sum | `x` | `u ↦ u·1` | **reduction grads broadcast** |
| `W ↦ XW` | `W` | `Ȳ ↦ Xᵀ Ȳ` | `dW = Xᵀ dY` |
| `X ↦ XW` | `X` | `Ȳ ↦ Ȳ Wᵀ` | `dX = dY Wᵀ` |
| `x ↦ xᵀ` transpose | `x` | `Ȳ ↦ Ȳᵀ` | permutation matrix |
| `x ↦ softmax(x)` | — | `ȳ ↦ y ⊙ (ȳ − ⟨y, ȳ⟩1)` | dense `J = diag(y) − yyᵀ` |

The matmul row, verified with the identity:

```
⟨Ȳ, X dW⟩_F = tr(Ȳᵀ X dW) = tr((XᵀȲ)ᵀ dW) = ⟨XᵀȲ, dW⟩_F      ∎
```

That is why `dW = Xᵀ dY` and not `X dY` — the transpose isn't a convention, it's the
adjoint. If you're ever unsure which side to transpose, write the inner product.

## 6. Why shapes differ, and why `grad` matches `data`

Broadcast and reduction are maps `Rⁿ → Rᵐ` with `m ≠ n`, so `J` is rectangular
and `Jᵀ` maps `Rᵐ → Rⁿ` — **back to the input's shape**. That's the origin of the
invariant you're enforcing in the tests:

```
grad(v) has the shape of data(v)   for every node v
```

Formally, `v̄` lives in the cotangent space of `v`, identified with `R^{shape(v)}`
by the inner product. A gradient whose shape doesn't match is not "slightly off" —
it is the wrong element of the wrong space.

## 7. Batch dimensions are a product structure

A batch is `B` independent copies, so the Jacobian is block-diagonal along the
batch axis, and the gradient w.r.t. a *shared* parameter is the sum of the per-
example gradients. That's the same fact as row 2 of §5: the batch index is a
coordinate you sum out. Hence `db = dY.sum(axis=0)` for a broadcast bias — not a
convention but the adjoint of replication.

## 8. Cost, in the same language

| object | size | formed? |
|---|---|---|
| Jacobian `J` | `m·n` | never |
| VJP result `Jᵀȳ` | `n` | always — one per node |
| full gradient, `N` params | `N` | ~2–3 forward passes |

Reverse mode's cost is independent of `N` because it computes one VJP per node and
composes them; forward mode would need a JVP per input direction. Same reason as
Day 1's §6, restated with matrices.

## 9. What stays exactly true

| scalar engine | tensor engine |
|---|---|
| local derivative `f'(x)` | local Jacobian `J` |
| multiply by `ȳ` | apply `Jᵀ` |
| add over paths | add cotangents (same shape) |
| reverse topological order | identical — because transposition reverses composition |
| `grad` is `∂L/∂v` | identical — a cotangent, not a function of the op |

Nothing conceptual is added on Day 2. The scalar engine is the `1×1` case; the
tensor engine is the same algorithm with `Jᵀ` in place of a scalar factor.

## 10. Exercises

**E1.** Derive `dX = dY Wᵀ` from the inner-product identity, without writing indices.
<details><summary>answer</summary>

`⟨Ȳ, dX W⟩_F = tr(Ȳᵀ dX W) = tr(W Ȳᵀ dX) = ⟨Ȳ Wᵀ, dX⟩_F`. Hence the adjoint sends
`Ȳ ↦ Ȳ Wᵀ`.
</details>

**E2.** `X` is `(4,3)`, `b` is `(3,)`, `y = (X + b).sum()`. What is `db`, and which
adjoint produces it?
<details><summary>answer</summary>

`db = (4,4,4)` — the sum of the four rows. The replication `x ↦ (x,x,x,x)` has
adjoint "sum the copies"; the batch is the replicated coordinate.
</details>

**E3.** Why is `softmax`'s Jacobian dense while `relu`'s is diagonal?
<details><summary>answer</summary>

`relu` acts elementwise, so `∂y_i/∂x_j = 0` for `i ≠ j` — diagonal. `softmax`
normalises across the axis, so every output depends on every input:
`∂y_i/∂x_j = y_i(δ_ij − y_j)` — dense (rank-deficient, but dense).
</details>

**E4.** If `J` is `m×n`, why does the VJP cost the same order as the forward pass
even when `m·n ≫ n`?
<details><summary>answer</summary>

Because it never forms `J`: it applies the op's adjoint once, e.g. one matmul
`dY Wᵀ` of the same FLOP count as `XW`. Materialising `J` would cost `m·n` memory
and time.
</details>
