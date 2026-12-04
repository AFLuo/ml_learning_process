# Reading Papers to Implement Them

The point is not to read more papers. It is to end each paper with code you
wrote and a claim you checked yourself.

## The one idea

Almost every transformer-era paper is the same block with one or two lines
changed. `LLaMA` = `GPT` + RoPE + SwiGLU + RMSNorm + GQA. `Mixtral` = `LLaMA` +
a router. `FlashAttention` doesn't change the math at all, only the loop order.

So: **find the delta, implement only the delta, verify the delta.** If you can't
state the delta in one sentence, you haven't found it yet.

---

## Protocol: Triage → Shape → Skeleton → Math → Property → Claim

| Stage | Time | Output |
|---|---|---|
| 0 · Triage | 10 min | implement or skim-only decision |
| 1 · Shape | 20 min | the delta in one sentence + shape table |
| 2 · Skeleton | 30 min | runs on random data, asserts pass |
| 3 · Math | 1–2 h | one op at a time, reference-checked |
| 4 · Property | 30 min | identities hold, not just "it trained" |
| 5 · Claim | rest | one paper number reproduced small-scale |
| 6 · Notes | 15 min | `NOTES.md` written |

### 0 · Triage — implement or skim?

| The contribution is… | Do this |
|---|---|
| a block, a layer, a routing rule, a positional scheme | **implement** |
| a kernel, a memory layout, a cluster schedule | **skim for ideas**, implement only the naive algorithm |
| a dataset, an eval, a training recipe | **read**, don't implement |
| "we trained bigger and it got better" | **skim the table**, skip the prose |

Rule: if the contribution doesn't fit into one module you can unit-test, don't
implement it. This rule alone saves you half the month.

### 1 · Shape — before any math

Write the tensor table first. Wrong shapes are 80% of implementation bugs, and
they're cheap to fix before the math exists.

### 2 · Skeleton — signatures, asserts, random data

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        ...
    def forward(self, x):            # x: (B, T, d_model)
        ...                          # -> (B, T, d_model)
        assert out.shape == x.shape
```

Run it. Shapes right, numbers garbage. That's the correct intermediate state,
and you now have a target to fill in.

### 3 · Math — one op at a time, smallest testable unit

Never write the whole forward pass and then debug. `q @ k.transpose(-2,-1)` →
test it → divide by $\sqrt{d}$ → test again → mask → test → softmax → test.
Each step gets a 3-line check.

### 4 · Property tests — your real safety net

You usually have no reference weights, so compare behaviour instead:

| Module | Property |
|---|---|
| softmax | rows sum to 1; monotone in its input difference |
| causal mask | changing a future token changes no earlier output |
| RoPE | preserves vector norm; dot product depends only on relative offset |
| RMSNorm | invariant to input scale (up to eps) |
| MoE router | top-k gate weights sum to 1; each token goes to exactly k experts |
| KV cache | incrementally decoded logits == full recompute logits |
| int8 quant | reconstruction error ≤ half a quant bin |

That KV-cache equality test is the single most useful assert in inference work.

### 5 · Claim — reproduce one number, small

Not the paper's headline. Pick the cheapest falsifiable claim: one ablation row,
one "X improves Y by Z%". Run it at 1/1000 scale and ask whether the *direction*
holds. Matching direction on tiny scale is a real reproduction; matching the
absolute number usually isn't feasible and isn't the goal.

### 6 · Notes — the output that compounds

Fill `papers/_TEMPLATE.md` → `papers/<year>-<name>/NOTES.md`. The highest-value
section is **"what the paper hid"**, filled from your own debugging pain.

---

## The hidden-details checklist

Reproductions die on things papers routinely omit. Check every one before you
blame your code:

- [ ] init: distribution, std, fan-in vs fan-out, scaled residual init ($1/\sqrt{2N}$)
- [ ] norm: pre- vs post-, which norm, `eps`
- [ ] LR schedule: warmup steps, decay shape, peak LR
- [ ] weight decay: which params excluded (norms, biases, embeddings?)
- [ ] dropout: where, what rate, on which tensor
- [ ] label smoothing, z-loss, gradient clipping
- [ ] tokenizer and data preprocessing (the most under-reported item in the field)
- [ ] batch size **in tokens**, not sequences; grad accumulation
- [ ] eval protocol: stride, context length, dataset split
- [ ] seeds and run-to-run variance
- [ ] precision: fp32 / tf32 / bf16 / mixed

## Reading ladder, slotted into your plan

| Day | Paper | Mode | Why it's worth it |
|---|---|---|---|
| 6 | ResNet (2016) | skim | you've already built it; read to confirm |
| 9 | Attention Is All You Need (2017) | **implement** | the block everything descends from |
| 10–11 | GPT-2 (2019) | skim | decoder-only, learned positions |
| 13 | RoPE · RMSNorm · GLU Variants · GQA (2019–23) | **implement all 4** | short papers, huge ROI |
| 15 | Fast Transformer Decoding (2019) | implement | KV cache, the paper is 4 pages |
| 16 | FlashAttention (2022) | ideas only | loop order + bandwidth; never the kernel |
| 17 | LLM.int8 / SmoothQuant (2022) | **implement** | simple affine quant, real wins |
| 20 | PagedAttention / vLLM (2023) | ideas + block manager | virtual memory for KV |
| 22–23 | Switch Transformer · Mixtral (2021/24) | **implement** | router, capacity factor, load-balance loss |
| 24 | ZeRO (2019) | read + sharding math | memory accounting you'll reuse |
| 25 | Megatron-LM (2019) | skim | tensor parallel layout |
| 26 | Chinchilla (2022) | read | the numbers, not the method |

Optional bridge to your own work: secure/private transformer inference
(SecFormer, Iron, BOLT, MPCFormer). Same shapes and the same delta-hunting
skill, different threat model — and it connects to MP-SPDZ/libOTe.

## Repo layout

```
papers/
  _TEMPLATE.md
  README.md               # index: paper → status
  2021-rope/
    NOTES.md
    impl.py
    test_impl.py
    RESULTS.md
```

## Anti-patterns

- Implementing the whole paper when only the delta matters.
- Starting from the abstract's equations instead of the shapes.
- Chasing the paper's headline number at paper scale.
- Reading three papers before implementing one.
- Skipping `NOTES.md` — in three weeks, the paper is gone.

## Bail rule

Small paper (RoPE, RMSNorm, GQA): 3–4 h end-to-end. Medium (attention, MoE,
KV cache): one day. Kernel/cluster (FlashAttention, ZeRO-3): algorithm in
PyTorch only, never the kernel — and reimplementing it is a *separate* exercise,
not part of the month.
