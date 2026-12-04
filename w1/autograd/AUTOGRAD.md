# Autograd, From the Ground Up

Read §1–6 first, then go implement. §7–10 are for when tests fail and you need to
know *why* rather than *what*.

**Appendix A** (vectorization / VJPs) is deliberately last: it's how tensors change
the picture, and it is **not** needed to pass the Day 1 tests. Read it when you get
to Day 2 — or now, if you're curious. Nothing in the exercise depends on it.

**TL;DR.** Every computed value becomes a node in a DAG. Each op records (a) the
values it consumed and (b) how sensitive its output is to each of them. To
differentiate, start at the output with gradient 1, walk the DAG in reverse
topological order, and at each node multiply the arriving gradient by each local
sensitivity and add it to that input's gradient. The additions are the chain rule
summing over paths. That's the whole algorithm.

---

## 1. The problem

You write `loss = cross_entropy(softmax(model(x)), y)` — hundreds of ops and, in
a real model, millions of parameters. You need $\partial \text{loss}/\partial \theta$ for every parameter $\theta$.

Three ways to get derivatives:

| Method | How | Cost | Problem |
|---|---|---|---|
| symbolic | manipulate the expression algebraically | explodes | expression blowup, no loops/branches |
| numeric | $\big(f(x+\varepsilon) - f(x-\varepsilon)\big)/2\varepsilon$ | $2n$ evaluations | too slow for $n = 10^6$; rounding noise |
| **automatic** | apply the chain rule to the program itself | ~2–3× one forward | what every framework does |

The insight: a program is already a composition of functions, so it already
contains everything needed to differentiate it — you just have to record the
structure while it runs, then walk it backwards.

## 2. Derivative = sensitivity

Treat $\partial y/\partial a$ as: *if I nudge $a$ up by a tiny amount, how much does $y$ move?*
Notation convenience only — this picture is what makes the chain rule obvious.

$$
y = ab, \qquad a = 2,\; b = 3
\qquad\Longrightarrow\qquad
\frac{\partial y}{\partial a} = b = 3,
\quad
\frac{\partial y}{\partial b} = a = 2
$$

Nudging $a$ up by $0.001$ moves $y$ by $0.003$: the derivative read as sensitivity.

## 3. The chain rule, and why graphs have many paths

**Single path.** $y = f(g(a))$:

$$
\frac{\partial y}{\partial a}
= \frac{\partial y}{\partial g} \cdot \frac{\partial g}{\partial a}
$$

Sensitivities multiply along a path. $y = (a + b) * c$: the path $a \to s \to y$ has
$\partial s/\partial a = 1$ and $\partial y/\partial s = c$, so $\partial y/\partial a = c$.

**Many paths.** If $a$ reaches $y$ along several routes, the sensitivities
*add* — a small nudge in $a$ travels along every route simultaneously and the
effects pile up:

For $y = ab + a$, the value $a$ reaches $y$ twice:

$$
\begin{aligned}
\text{path } 1:\quad a &\to (ab) \to y &\Longrightarrow\quad \frac{\partial y}{\partial a} &= b \\[2pt]
\text{path } 2:\quad a &\to y &\Longrightarrow\quad \frac{\partial y}{\partial a} &= 1 \\[2pt]
\text{total}:\quad & & \frac{\partial y}{\partial a} &= b + 1
\end{aligned}
$$

> **The theorem the entire algorithm rests on.** For any value $v$ in the graph,
> $\partial L/\partial v$ = sum over all paths $v \to L$ of the product of local derivatives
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
- **DAG, not a tree, not a cycle.** A value can feed several ops ($a$ appears
  twice above). Immutability is what guarantees acyclicity: since every op
  returns a *new* value and never mutates, no node can become its own ancestor.

Two things each op must record for backward to work:

1. **who it consumed** — `_children = (self, other)`
2. **how to push gradient back** — a function computing
   $\bar{c} \mathrel{+}= \left(\partial c/\partial n\right)\bar{n}$ for each child $c$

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

$y = (a + b) * c$ with $a=1, b=2, c=3$:

| step | node | op | incoming grad | computes | result |
|---|---|---|---|---|---|
| 0 | `y` | — | — | seed | `1.0` |
| 1 | `y` | `s*c` | 1.0 | $\partial y/\partial s = c = 3$ → `s += 3` | |
| | | | | $\partial y/\partial c = s = 3$ → `c += 3` | `c.grad=3` |
| 2 | `s` | `a+b` | 3.0 | $\partial s/\partial a = 1$ → `a += 3` | `a.grad=3` |
| | | | | $\partial s/\partial b = 1$ → `b += 3` | `b.grad=3` |

Check by hand: $y = (1+2)*3 = 9$, $\partial y/\partial a = c = 3$ ✓, $\partial y/\partial c = a+b = 3$ ✓.

### Worked example with a shared node

$y = a*b + a$ with $a=2, b=3$ (the case your tests hammer):

```
y.grad = 1
  add: t.grad += 1,  a.grad += 1          # a.grad now 1  (path 2)
  mul: a.grad += b*1 = 3                  # a.grad now 4  (path 1)
       b.grad += a*1 = 2
```

$\partial y/\partial a = b + 1 = 4$, $\partial y/\partial b = a = 2$ ✓. Note $a$ received contributions from two
different ops — had either used `=` instead of `+=`, one path would vanish and
the gradient would be quietly wrong.

## 6. Why reverse mode, specifically

Let $f: \mathbb{R}^n \to \mathbb{R}$ ($n$ parameters, one loss), and let a forward pass cost $C$.

| method | passes needed | cost |
|---|---|---|
| numeric | $2n$ forward | $2nC$ |
| forward-mode AD | $n$ (one per input) | $nC$ |
| **reverse-mode AD** | 2 (forward + backward) | $\approx 2\text{–}3C$ |

Reverse mode's cost is **independent of $n$**. That's the entire reason deep
learning is feasible: a million parameters cost the same as one backward sweep.

Symmetry: forward mode is cheap when *outputs* are few and inputs many; reverse
mode when inputs are many and outputs few. Training is $\mathbb{R}^m \to \mathbb{R}$, so it's reverse.

## 7. Topological order, and why recursion bites

For $\bar{c} \mathrel{+}= (\partial c/\partial n)\,\bar{n}$ to be correct, $\bar{n}$ must be **final** —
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

$$
\text{numeric} \;\approx\;
\frac{f(a + \varepsilon) - f(a - \varepsilon)}{2\varepsilon}
$$

Two competing errors: truncation ($\mathcal{O}(\varepsilon^2)$, wants small $\varepsilon$) and floating-point
cancellation ($\mathcal{O}(\varepsilon_0/\varepsilon)$, wants large $\varepsilon$). They cross near $\varepsilon \approx 10^{-6}$ for float64,
which is why the tests use that and a tolerance of `1e-4`.

This is a *property test*: it needs no reference implementation, so it works for
any op you invent, in any language. It's the single most reusable idea in this
document — it's also how you verify a Triton kernel later.

## 10. From scalars to tensors

Everything above holds; only the local derivative changes shape. (Appendix A has
the full treatment — Day 2+ material, safe to skip for now.)

For a tensor op, the local derivative is a Jacobian, and backward computes
$v^\top J$ — a **vector-Jacobian product** (VJP) — not the full Jacobian. The VJP is
exactly the `_backward` closure, generalized:

| op | VJP anyone can write by hand |
|---|---|
| elementwise $y = f(x)$ | Jacobian is diagonal: $dx = dy \odot f'(x)$, no matmul |
| $Y = XW$ | $dX = dY\,W^\top$, $\;dW = X^\top dY$ |
| broadcast $Y = X + b$ | $db = \sum_{\text{batch}} dY$ — sum over the broadcast axes |
| $y = \operatorname{softmax}(x)$ | dense Jacobian $\partial y_i/\partial x_j = y_i(\delta_{ij} - y_j)$, applied as $dx = y \odot (dy - (dy \cdot y)\mathbf{1})$ |
| $y = \operatorname{relu}(x)$ | $dx = dy \odot \mathbf{1}[x > 0]$ |

This is why frameworks don't autodiff tensor ops from scratch: each backend
kernel ships a hand-derived VJP. Your scalar engine is the same design at size 1.

## 11. Traps that produce *silently wrong* gradients

| Trap | Symptom |
|---|---|
| `=` instead of `+=` | shared values get one path only; $a + a$ gives $1$ not $2$ |
| forgetting `_children` | that edge vanishes; grad is 0, no error |
| zeroing only the output | stale grads double on a repeat call |
| mutating `data` in an op | aliasing corrupts other nodes' history |
| `relu` on exact 0 | derivative convention; tests pin it to 0 |
| $\log 0$, $\exp(10^{3})$ | $-\infty$ / overflow; these are why log-softmax exists |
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

**E1.** By hand: $y = (a*b)/(a+b)$, $a=2, b=6$. Find $\partial y/\partial a$ and $\partial y/\partial b$.
<details><summary>answer</summary>

$y = 12/8 = 1.5$. $\partial y/\partial a = b^2/(a+b)^2 = 36/64 = 0.5625$.
$\partial y/\partial b = a^2/(a+b)^2 = 4/64 = 0.0625$.
(Quotient rule; or note $y = 1/(1/a + 1/b)$.)
</details>

**E2.** In $y = (a + b)*(a - b)$, how many paths from $a$ to $y$, and what's
$\partial y/\partial a$?
<details><summary>answer</summary>

Two paths (through the `+` and through the `-`). $\partial y/\partial a = (a - b) + (a + b) = 2a$.
Sanity check: $y = a^2 - b^2$, so $\partial y/\partial a = 2a$ ✓.
</details>

**E3.** You call `backward()` twice on $y = a*b$ without zeroing. What is
`a.grad` after the second call ($a=2, b=3$)?
<details><summary>answer</summary>

`6` — the second pass adds $b$ again onto the existing `3`. This is why the
repeatability test exists, and why real training scripts zero every step.
</details>

**E4.** A model has $10^6$ parameters. Roughly how many forward passes does numeric
differentiation need, and what does reverse mode need?
<details><summary>answer</summary>

$2\times 10^6$ forward evaluations versus ~1 forward + 1 backward (≈2–3 forward-costs
total). That ratio — $10^6$ to 3 — is why autodiff exists.
</details>

**E5.** Why can `relu'(0)` be 0, 1, or 0.5 and still be "correct"?
<details><summary>answer</summary>

0 is a non-differentiable point; any value in the subdifferential $[0,1]$ is a
valid subgradient. Frameworks pick 0 for convenience. The tests pin 0 so the
behaviour is unambiguous.
</details>

**E6.** $y = \exp(\log(x))$. Compute $\partial y/\partial x$ two ways — through the chain and
directly. Why do they agree?
<details><summary>answer</summary>

Chain: $\partial y/\partial \log = \exp(\log x) = x$; $\partial \log/\partial x = 1/x$; product $= 1$.
Directly: $y = x$, so $\partial y/\partial x = 1$ ✓. The chain rule is exact here — no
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

---

# Appendix A — Vectorization and VJPs

*Day 2+ material. None of Day 1's tests require it. Skim now, return later.*

## A.1 The wrong mental model first

If a node held a vector and you made **one node per element**, a $(512, 4096)$
activation would add 2M nodes per op. A big model's forward pass would build
billions of nodes and perform billions of scalar `_backward` calls. Correct, and
catastrophically slow — the graph itself becomes the bottleneck, not the math.

## A.2 The actual design: a node is the whole tensor

| | scalar engine | tensor engine |
|---|---|---|
| node holds | a float | a whole array |
| node granularity | per *value* | per *op* |
| graph size | $\mathcal{O}(\#\text{values})$ | $\mathcal{O}(\#\text{ops})$ |
| local derivative | a number | a VJP rule (a function) |
| per-node grad | scalar | array of the node's shape |
| topo sort, `+=`, zeroing | — | **identical** |

Vectorization is therefore not something autograd "does internally". It is a
change in **what a node is**: one node per `matmul`, whether the tensor is 4 wide
or 4 million. Graph length tracks how many ops you wrote, not tensor size.

## A.3 Jacobian → VJP

For $y = f(x)$ the local derivative is a Jacobian $J[i,j] = \partial y_i/\partial x_j$. For
$(4096 \to 16384)$ that is 67M entries *per op* — never materialized.

You never need $J$. You need: given the incoming gradient $v = \partial L/\partial y$ (shape of
$y$), produce $\partial L/\partial x = J^\top v$ (shape of $x$). That is a **vector-Jacobian product**,
and it is always shape-preserving:

```
vjp: (grad_out, saved_inputs) -> grad_in
```

Each op's `_backward` becomes "call the VJP rule and accumulate". The scalar case
is the special case where every shape is $()$ and $J^\top v$ is just
$(\partial c/\partial n)\,v$.

**Reverse mode computes VJPs. Forward mode computes JVPs** — same idea transposed,
better when inputs are few and outputs many (the opposite of training).

## A.4 The VJP table

| forward | VJP | note |
|---|---|---|
| $y = f(x)$ elementwise | $dx = dy \odot f'(x)$ | Jacobian diagonal → no matmul |
| $y = x + b$, $b$ broadcast | $dx = dy$, $\;db = \sum_{\text{batch}} dy$ | **undo the broadcast by summing** |
| $Y = XW$ | $dX = dY\,W^\top$, $\;dW = X^\top dY$ | the transpose *is* the VJP of matmul |
| $y = \operatorname{softmax}(x)$ | $dx = y \odot (dy - (dy \cdot y)\mathbf{1})$ | dense Jacobian, computed in $\mathcal{O}(n)$ |
| $y = \operatorname{relu}(x)$ | $dx = dy \odot \mathbf{1}[x > 0]$ | save $x$, not $y$ |
| $y = x^\top$, reshape | $dy^\top$, inverse reshape | view ops are free in both directions |
| $y = \sum x$ | $dx = \operatorname{broadcast}(dy)$ | VJP of a reduction is a broadcast |
| $y = W[\text{idx}]$ (embedding) | $dW[\text{idx}] \mathrel{+}= dy$ | **scatter-add**, not a sum |

The last two rows are where shapes actually bite; they are inverses of each other
(`sum` ↔ `broadcast`, `gather` ↔ scatter-add). Getting them wrong yields
*silently wrong* gradients — shapes still line up, so nothing raises.

## A.5 What the code change looks like

Roughly 30 lines, and the graph machinery is untouched:

```python
class Tensor:                      # replaces Value
    def __init__(self, data, children=(), op=""):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)     # same shape as data — invariant
        ...

    def __matmul__(self, other):
        out = Tensor(self.data @ other.data, (self, other), "@")
        def _backward():
            self.grad  += out.grad @ other.data.T   # dX = dY Wᵀ
            other.grad += self.data.T @ out.grad   # dW = Xᵀ dY
        out._backward = _backward
        return out
```

**The invariant that keeps you sane:** every node's `grad` has the same shape as
its `data`. A shape mismatch means a missing sum (undone broadcast) or a missing
transpose. Assert it — it is the tensor analogue of $a + a = 2$.

## A.6 Why this matters for the infra half

- **Elementwise VJPs** (`relu`, `add`, `mul`) are memory-bandwidth bound: they
  stream whole tensors to do almost no arithmetic. That is exactly why fusion
  matters (Days 16–18) and why activation memory dominates training.
- **Matmul VJPs** are compute bound and hit BLAS — same FLOPs as the forward.
- **Embedding scatter-add** needs atomics in parallel, so it is a separate kernel
  and a known bottleneck.

So the two-part answer to "how does autograd handle vectorization": the graph
moves to per-op granularity, and each node's rule becomes a VJP that is itself a
batched tensor op. The chain rule is unchanged — it just composes shape-preserving
functions instead of scalar multiplications.

> **Continued in Day 2:** `w1/tensor/MATH.md` derives the same thing formally —
> Jacobians, the adjoint identity $\langle \bar{y}, J\dot{x}\rangle = \langle J^\top \bar{y}, \dot{x}\rangle$, and why each rule in the
> table above is the unique map satisfying it.
