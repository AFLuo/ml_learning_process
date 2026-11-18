# Autograd, From the Ground Up

Read §1–6 first, then go implement. §7–10 are for when tests fail and you need to
know *why* rather than *what*.

**TL;DR.** Every computed value becomes a node in a DAG. Each op records (a) the
values it consumed and (b) how sensitive its output is to each of them. To
differentiate, start at the output with gradient 1, walk the DAG in reverse
topological order, and at each node multiply the arriving gradient by each local
sensitivity and add it to that input's gradient. The additions are the chain rule
summing over paths. That's the whole algorithm.

---

## 1. The problem

You write `loss = cross_entropy(softmax(model(x)), y)` — hundreds of ops and, in
a real model, millions of parameters. You need `∂loss/∂θ` for every parameter θ.

Three ways to get derivatives:

| Method | How | Cost | Problem |
|---|---|---|---|
| symbolic | manipulate the expression algebraically | explodes | expression blowup, no loops/branches |
| numeric | `(f(x+ε) − f(x−ε)) / 2ε` | `2n` evaluations | too slow for `n = 10⁶`; rounding noise |
| **automatic** | apply the chain rule to the program itself | ~2–3× one forward | what every framework does |

The insight: a program is already a composition of functions, so it already
contains everything needed to differentiate it — you just have to record the
structure while it runs, then walk it backwards.

## 2. Derivative = sensitivity

Treat `∂y/∂a` as: *if I nudge `a` up by a tiny amount, how much does `y` move?*
Notation convenience only — this picture is what makes the chain rule obvious.

```
y = a * b,  a = 2, b = 3
∂y/∂a = b = 3    →  nudge a by 0.001, y moves by 0.003
∂y/∂b = a = 2
```

## 3. The chain rule, and why graphs have many paths

**Single path.** `y = f(g(a))`:

```
∂y/∂a = ∂y/∂g · ∂g/∂a
```

Sensitivities multiply along a path. `y = (a + b) * c`: the path `a → s → y` has
`∂s/∂a = 1` and `∂y/∂s = c`, so `∂y/∂a = c`.

**Many paths.** If `a` reaches `y` along several routes, the sensitivities
*add* — a small nudge in `a` travels along every route simultaneously and the
effects pile up:

```
y = a*b + a        path 1: a → (a*b) → y      ∂y/∂a = b
                   path 2: a ─────────→ y      ∂y/∂a = 1
                   total: ∂y/∂a = b + 1
```

> **The theorem the entire algorithm rests on.** For any value `v` in the graph,
> `∂L/∂v` = sum over all paths `v → L` of the product of local derivatives
> along that path.

The backward pass computes this sum without enumerating paths — it's a
dynamic program over the DAG, and that's why it's cheap.

## 4. The computational graph

```
a ──┐
    ├─[+]─ s ──┐
b ──┘          ├─[*]─ y
c ─────────────┘
```

- **Node** = a value (`data`) plus its gradient (`grad`, starts at 0).
- **Edge** = a primitive op with a known local derivative.
- **DAG, not a tree, not a cycle.** A value can feed several ops (`a` appears
  twice above). Immutability is what guarantees acyclicity: since every op
  returns a *new* value and never mutates, no node can become its own ancestor.

Two things each op must record for backward to work:

1. **who it consumed** — `_children = (self, other)`
2. **how to push gradient back** — a function computing
   `child.grad += local_derivative × out.grad` for each child

## 5. The backward pass

Three steps, in this order:

**1. Order the nodes.** Parents must be processed before children, so reverse a
children-first ordering. (§7.)

**2. Zero all gradients.** Because propagation *accumulates* (§8).

**3. Seed and propagate.**

```
out.grad = 1.0                      # ∂L/∂L = 1
for node in reversed(topo):         # output → inputs
    for each child c of node:       # loop is implicit in _backward()
        c.grad += (∂node/∂c) * node.grad
```

The `+=` is the multi-path rule from §3. The multiply is the single-path rule.
Those two lines, plus an ordering, are autograd.

### Worked example, by hand

`y = (a + b) * c` with `a=1, b=2, c=3`:

| step | node | op | incoming grad | computes | result |
|---|---|---|---|---|---|
| 0 | `y` | — | — | seed | `1.0` |
| 1 | `y` | `s*c` | 1.0 | `∂y/∂s = c = 3` → `s += 3` | |
| | | | | `∂y/∂c = s = 3` → `c += 3` | `c.grad=3` |
| 2 | `s` | `a+b` | 3.0 | `∂s/∂a = 1` → `a += 3` | `a.grad=3` |
| | | | | `∂s/∂b = 1` → `b += 3` | `b.grad=3` |

Check by hand: `y = (1+2)*3 = 9`, `∂y/∂a = c = 3` ✓, `∂y/∂c = a+b = 3` ✓.

### Worked example with a shared node

`y = a*b + a` with `a=2, b=3` (the case your tests hammer):

```
y.grad = 1
  add: t.grad += 1,  a.grad += 1          # a.grad now 1  (path 2)
  mul: a.grad += b*1 = 3                  # a.grad now 4  (path 1)
       b.grad += a*1 = 2
```

`∂y/∂a = b + 1 = 4`, `∂y/∂b = a = 2` ✓. Note `a` received contributions from two
different ops — had either used `=` instead of `+=`, one path would vanish and
the gradient would be quietly wrong.

## 6. Why reverse mode, specifically

Let `f: Rⁿ → R` (n parameters, one loss), and let a forward pass cost `C`.

| method | passes needed | cost |
|---|---|---|
| numeric | `2n` forward | `2nC` |
| forward-mode AD | `n` (one per input) | `nC` |
| **reverse-mode AD** | 2 (forward + backward) | `≈ 2–3C` |

Reverse mode's cost is **independent of n**. That's the entire reason deep
learning is feasible: a million parameters cost the same as one backward sweep.

Symmetry: forward mode is cheap when *outputs* are few and inputs many; reverse
mode when inputs are many and outputs few. Training is `Rᵐ → R`, so it's reverse.

## 7. Topological order, and why recursion bites

For `c.grad += local · node.grad` to be correct, `node.grad` must be **final** —
every downstream path already added. That's exactly "children first", i.e. a
reverse topological order of the DAG.

A depth of 1,500 (as in `test_deep_graph_no_recursion_limit`) exceeds Python's
~1,000-frame recursion limit, so a naive recursive post-order fails *at backward
time* — the graph builds fine, then blows up. Hence an explicit stack:

```
push (output, finished=False)
while stack:
    node, finished = pop
    if finished: append node to topo; continue
    if node already visited: continue
    mark visited
    push (node, finished=True)          # runs AFTER its children
    push each unvisited child (finished=False)
```

Because a node's `finished=True` frame sits *below* its children's frames, it
pops after them → children land in `topo` first. Reverse `topo` → output first.

Set iteration order is arbitrary; the algorithm must not depend on it, and it
doesn't — any valid topological order gives identical gradients.

## 8. Why grads get zeroed

Gradients are *accumulators*, not storage. Two consequences:

- Inside one backward pass: multiple paths must add (§5).
- Across backward passes: leftovers from the last pass would be added to the
  new ones, silently doubling. So `backward()` zeroes first.
  PyTorch makes you do this manually (`optimizer.zero_grad()`) — same reason,
  and forgetting it is the most common training bug in the field.

`test_backward_is_repeatable` exists solely to catch this.

## 9. Checking your own math

Your test suite compares analytic gradients to central finite differences:

```
numeric ≈ ( f(a + ε) − f(a − ε) ) / 2ε
```

Two competing errors: truncation (`O(ε²)`, wants small ε) and floating-point
cancellation (`O(ε₀/ε)`, wants large ε). They cross near `ε ≈ 10⁻⁶` for float64,
which is why the tests use that and a tolerance of `1e-4`.

This is a *property test*: it needs no reference implementation, so it works for
any op you invent, in any language. It's the single most reusable idea in this
document — it's also how you verify a Triton kernel later.

## 10. From scalars to tensors

Everything above holds; only the local derivative changes shape.

For a tensor op, the local derivative is a Jacobian, and backward computes
`vᵀJ` — a **vector-Jacobian product** (VJP) — not the full Jacobian. The VJP is
exactly the `_backward` closure, generalized:

| op | VJP anyone can write by hand |
|---|---|
| elementwise `y = f(x)` | Jacobian is diagonal → `dx = f'(x) * dy`, no matmul |
| `Y = XW` | `dX = dY Wᵀ`, `dW = Xᵀ dY` |
| broadcast `Y = X + b` | `db = dY.sum(dim=0)` — sum over the broadcast axes |
| `softmax` | dense Jacobian `∂yᵢ/∂xⱼ = yᵢ(δᵢⱼ − yⱼ)`, computed as `y*(dy − (dy·y).sum())` |
| `relu` | `dx = dy * (x > 0)` |

This is why frameworks don't autodiff tensor ops from scratch: each backend
kernel ships a hand-derived VJP. Your scalar engine is the same design at size 1.

## 11. Traps that produce *silently wrong* gradients

| Trap | Symptom |
|---|---|
| `=` instead of `+=` | shared values get one path only; `a+a` gives 1 not 2 |
| forgetting `_children` | that edge vanishes; grad is 0, no error |
| zeroing only the output | stale grads double on a repeat call |
| mutating `data` in an op | aliasing corrupts other nodes' history |
| `relu` on exact 0 | derivative convention; tests pin it to 0 |
| `log(0)`, `exp(1e3)` | `-inf` / overflow; these are why log-softmax exists |
| recursion | `RecursionError` at ~1000 depth, at backward time |

## 12. Map: which test pins which concept

| Test | Concept |
|---|---|
| `test_add`, `test_mul`, `test_truediv`, `test_pow` | local derivatives |
| `test_relu` | subgradient convention at 0 |
| `test_log_then_exp_roundtrip` | inverse functions cancel → grad 1 |
| `test_shared_node_accumulates` | multi-path sum |
| `test_backward_is_repeatable` | zeroing |
| `test_unrelated_nodes_keep_zero_grad` | graph locality |
| `test_deep_graph_no_recursion_limit` | iterative topo sort |
| `test_compound_gradcheck` | full chain vs finite differences |
| `test_mlp_like_gradcheck` | the shape Day 2 needs |

## 13. Exercises (answers hidden — try first)

**E1.** By hand: `y = (a*b)/(a+b)`, `a=2, b=6`. Find `∂y/∂a` and `∂y/∂b`.
<details><summary>answer</summary>

`y = 12/8 = 1.5`. `∂y/∂a = b²/(a+b)² = 36/64 = 0.5625`.
`∂y/∂b = a²/(a+b)² = 4/64 = 0.0625`.
(Quotient rule; or note `y = 1/(1/a + 1/b)`.)
</details>

**E2.** In `y = (a + b)*(a − b)`, how many paths from `a` to `y`, and what's
`∂y/∂a`?
<details><summary>answer</summary>

Two paths (through the `+` and through the `-`). `∂y/∂a = (a−b) + (a+b) = 2a`.
Sanity check: `y = a² − b²`, so `∂y/∂a = 2a` ✓.
</details>

**E3.** You call `backward()` twice on `y = a*b` without zeroing. What is
`a.grad` after the second call (a=2, b=3)?
<details><summary>answer</summary>

`6` — the second pass adds `b` again onto the existing `3`. This is why the
repeatability test exists, and why real training scripts zero every step.
</details>

**E4.** A model has 10⁶ parameters. Roughly how many forward passes does numeric
differentiation need, and what does reverse mode need?
<details><summary>answer</summary>

`2×10⁶` forward evaluations versus ~1 forward + 1 backward (≈2–3 forward-costs
total). That ratio — 10⁶ to 3 — is why autodiff exists.
</details>

**E5.** Why can `relu'(0)` be 0, 1, or 0.5 and still be "correct"?
<details><summary>answer</summary>

0 is a non-differentiable point; any value in the subdifferential `[0,1]` is a
valid subgradient. Frameworks pick 0 for convenience. The tests pin 0 so the
behaviour is unambiguous.
</details>

**E6.** `y = exp(log(x))`. Compute `∂y/∂x` two ways — through the chain and
directly. Why do they agree?
<details><summary>answer</summary>

Chain: `∂y/∂log = exp(log x) = x`; `∂log/∂x = 1/x`; product `= 1`.
Directly: `y = x`, so `∂y/∂x = 1` ✓. The chain rule is exact here — no
approximation involved; it's the same function.
</details>

## 14. Where this shows up in the next 30 days

- **Day 2**: same engine, but `Value` wraps a matrix and SGD steps through it.
- **Attention backward**: the softmax Jacobian above is why attention backward is
  memory-hungry, and why FlashAttention re-derives the whole thing to avoid
  materialising it.
- **KV cache** is inference-only precisely because there's no backward pass — no
  gradients means no need to keep activations.
- **Quantization** deliberately has a non-differentiable forward; the straight-
  through estimator is a *choice* about which derivative to fake.
- **FSDP/ZeRO**: gradients are just tensors being all-reduced; sharding them is a
  bandwidth argument, not a calculus one.

## 15. If it still feels abstract

Implement the engine for three ops only (`+`, `*`, `relu`), write `backward`, and
hand-verify the §5 example in the REPL with `print(node.grad)` at each stage. Once
numbers match your table, the algorithm is yours — the remaining ten methods are
transcription of the derivative table.
