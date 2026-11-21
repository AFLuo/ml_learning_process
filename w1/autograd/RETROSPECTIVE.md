# Retrospective — Day 1, scalar autograd engine

Written 2026-11-18, after the second draft. Status at the time of writing:
**12 of 19 tests passing**; every remaining failure comes from 5 mistakes below.

The point of this file is not the score. It is that six of these seven failures
came from two mechanical slips, and the one *real* design bug — the backward
traversal — was invisible to the whole test suite. Both facts have causes worth
knowing.

---

## What actually happened, in order

1. **Started with no model of autograd at all.** First move was asking for a
   derivation rather than copying an implementation. That was the right call,
   and it cost one turn instead of a week of confusion.
2. **First draft:** `__init__` with `grad`, `children`, `op` as *local*
   variables.
3. **Second draft:** all thirteen methods implemented, tests went 1 → 11 → 12.
4. **Found the real bug by probing**, not by testing: $y = (x+1) + x$ gave 3.0 or
   4.0 depending on set iteration order, truth 2.0.

---

## The five mistakes

### M1 · Node state stored as locals

```python
self.data = float(data)
grad = 0.0                  # local
children = set(_children)   # local
op = _op                    # local
```

**What it does:** the node loses its gradient field entirely; the first test
that reads `a.grad` raises `AttributeError`.

**Why it was tempting:** the constructor reads like a function that *computes*
values, and `_children`/`_op` arrive as parameters, so they look like locals. But
a node outlives its constructor — everything the graph must remember has to hang
off `self`.

**The rule:** *if `backward()` will need it, `self.` it.*

### M2 · `(self)` is not a tuple

Four sites: `__neg__`, `relu`, `exp`, `log`. `(self)` is just `self` in
parentheses; a one-element tuple is `(self,)`. So `set(_children)` tried to
iterate a `Value` and raised `TypeError: 'Value' object is not iterable`.

**Why it was tempting:** it looks identical to the correct code, and the comma is
invisible at a glance.

**Why it was expensive:** 6 of the 7 current failures trace to these 4 characters.
The error surfaces far from the typo, inside `__init__`'s `set()`.

**The rule:** run the op you just wrote immediately. One op → one test → one
assertion. The bug was 4 lines away from where it reported.

### M3 · A `_backward` closure that was never attached

In `__rsub__` the closure was defined, then never assigned to `out._backward`, so
it was garbage collected and the gradient stayed `0.0` — silently.

**Why it was tempting:** `out._backward = _backward` is the same line in every
method; the eye classifies it as boilerplate and skips it.

**The distinction that matters:** M2 raised. M3 did not. A missing assignment
produces a *wrong number with no traceback*, which is the most expensive class of
bug in numerical code. The existing `test_rsub_with_float` caught it, which is
exactly why every op needs a test.

**The rule:** an op is done when all four things are recorded — data, children,
op name, **and** the attached closure. That's a checklist, not a habit.

### M4 · Over-strict guard on `pow`

```python
if self.data <= 0:
    raise ValueError("Base must be greater than 0 for exponentiation.")
```

**The reasoning behind it:** correct insight, wrong scope. The derivative of
$a^x$ with respect to *the exponent* needs $\ln a$, so $a > 0$. But that
restriction belongs to one term, not to the whole operation.

**What it broke:** `(-2) ** 3` and `0 ** 2` both raise, though both are real and
differentiable. Note the practical scale of this: `(pred - target) ** 2` in MSE
has a negative base roughly half the time, and `0 ** 2` when prediction exactly
matches. This guard alone would make a real loss function unusable.

**The rule:** guard the case that is genuinely undefined (non-integer exponent
with negative base), not the case that merely looks suspicious.

### M5 · `backward()` as recursive pre-order DFS — the real bug

```python
def backward_pass(node):
    node._backward()
    for child in node.children:
        backward_pass(child)
```

Two independent defects:

1. **Not a reverse topological order.** On a DAG, a node with two consumers gets
   flushed before the second contribution arrives (premature) and flushes again
   on the second visit (duplicate).
2. **Recursion.** 1500 nodes exceeds Python's ~1000 frames; `zero_grad` recursing
   has the same problem.

**Why it went unnoticed for so long:** every multi-path test in the suite shares
*leaves*, and a leaf's `_backward` is `lambda: None` — firing it early or twice is
a no-op. The bug needed a shared **intermediate**. $y = (x+1) + x$ was the first
graph in the session with that shape.

**Evidence, $x = a+b$, truth $\partial L/\partial a = 2$:**

| traversal | `x._backward` fired | `a.grad` |
|---|---|---|
| tree ($2x + 1$) | 1 | 2.0 ✓ |
| DAG, enter `x` first | 2 (premature) | 3.0 ✗ |
| DAG, enter $x+1$ first | 2 (duplicate) | 4.0 ✗ |
| reverse topo | 1 | 2.0 ✓ |

**Why recursion is the default trap:** tutorials demo trees. In a tree, pre-order
*is* reverse-topological — each node has exactly one parent — so the code looks
right and stays right until the first DAG.

**The rule you arrived at yourself:** deposits may be many, the withdrawal must be
exactly one, and it must be after the last deposit. Reverse topological order
delivers both properties simultaneously.

### M6 · Implicit belief that "tests pass" means "algorithm correct"

The suite's 19 tests were written by someone (me) who also under-covered shared
intermediates. Passing them was necessary, never sufficient. The finding came from
asking "what shape isn't in here?" and building that shape by hand.

**The rule:** for numerical code, correctness is a property you *prove* by probing
unusual graphs, not a state you reach when the suite goes green.

---

## What you did well, and should keep

- **Asked for the derivation before implementing.** The doc request was the
  difference between typing a tutorial and owning the algorithm.
- **Wrote the reasoning into comments.** The "four things to record" comment and
  the $\partial L/\partial\text{self} = \partial L/\partial y \cdot \partial y/\partial\text{self}$ annotations are correct and are why the later
  conceptual questions could be answered precisely instead of vaguely.
- **Interrogated the failure mode: "efficiency or correctness?"** That question is
  what turned a vague "something's off" into a demonstrated order-dependence. It's
  the right instinct, and it generalises to every performance bug.
- **Rebuilt the mental model out loud:** "wait until all of `x.grad` accumulates,
  then propagate — that is a topological order." That *is* the algorithm. Reading
  it back is more valuable than any number of passing tests.

---

## The five-item checklist to carry into the next engine

1. State lives on `self` (M1).
2. One-element tuples need the comma (M2).
3. Attach the closure — an op is not done until it's wired (M3).
4. Guard only the undefined case, never the merely suspicious one (M4).
5. `backward()` = iterative post-order → zero → seed 1.0 → fire **once** per node
   in reverse order (M5).

## Day 1 closed — 2026-11-21

Final state: **19/19 tests**, plus independent checks outside the suite:

| probe | result |
|---|---|
| interleaved graphs ($y_1 = 2a$, $y_2 = a + 5$) | both correct |
| 5,000-node chain | `1.0`, no RecursionError |
| $2^{30}$ paths | 0.048 ms — $\mathcal{O}(V+E)$ |
| 300 random DAGs vs central differences | 0 wrong |
| repeated backward on reused leaves | stable |

The engine ended as **Kahn's algorithm on the reversed graph**: enumerate
reachable nodes once → derive `pending` from the current graph's edges → fire
from a ready queue. No recursion, no topological list, no path counting.

### The path to that design, and what each attempt revealed

| attempt | verdict | what it exposed |
|---|---|---|
| recursive pre-order DFS | wrong on DAGs | correctness needs *ordering*, not just visitation |
| list fix-up ("move to end on revisit") | correct, $2^n$ slow | being right by re-doing work doesn't scale |
| count encounters (`seen == n_consumers`) | wrong | search events are not execution events |
| ready queue + counters on the node | right order, wrong scope | counters accumulate across graphs (leaf reuse) |
| ready queue + counters from edges | **correct, $\mathcal{O}(V+E)$** | per-graph facts must be computed per graph |

Each fix was a real improvement that revealed the next constraint. That pattern —
"the bug you fix teaches you where the next one lives" — is the most reusable
thing in this file.

### Known defect left open

`__pow__`'s guard is inverted: `self.data < 0 and other.data == int(other.data)`
raises for **integer** exponents (the valid case) instead of non-integer ones.
Should be `!=`, plus `if self.data > 0:` around the exponent-gradient term.
Invisible to the suite because every test uses a positive base; it will surface
with MSE `(pred − target)**2`.

## Why this transfers

- **Day 2** swaps floats for arrays; the "exactly once" invariant doesn't change,
  only the local derivative becomes a VJP.
- **Week 2, attention**: residual connections `x + f(x)` have precisely the shape
  that broke pre-order DFS. A model built on a pre-order engine would train, just
  worse than it should, with no exception to point at.
- **PyTorch**: `.grad` accumulates for the same reason — which is why
  `zero_grad()` exists, and why forgetting it is the field's most common bug.
- **Week 3, inference**: no backward pass means no saved graph, which is precisely
  why a KV cache costs memory but no compute, and why quantization is allowed to
  be non-differentiable.
