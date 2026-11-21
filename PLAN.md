# 30-Day Plan: CNN → Transformer → AI Infra

Implementation-first. You type every line; PyTorch is the reference to check
against, not the thing you call. Math is deliberately stubbed in `MATH.md`.

## How to use this

**Daily rhythm (~2h).** 15 min read the concept · 60 min build · 15 min
benchmark + 5 lines of notes. Weekends get 3–4h blocks for the harder builds.

**Five rules.**
1. **No copy-paste.** If you catch yourself pasting from a tutorial, close it and
   rebuild from the shape you remember.
2. **Always diff against PyTorch.** Same weights, `torch.allclose`, then compare
   wall-clock. "It trains" is not a check; "matches and is X× slower" is.
3. **Keep a `benchmarks.md`.** One row per experiment: what, config, time, memory,
   what surprised you.
4. **Blank-file rebuilds** on Days 7, 14, 21, 28. Open an empty file, rebuild the
   week's centerpiece from memory. This is the only real test of retention.
5. **Commit daily.** Small commits become your revision index.

**Papers.** `PAPERS.md` holds the read-to-implement protocol (Triage → Shape →
Skeleton → Math → Property → Claim) and the reading ladder already slotted into
the days below. The rule: read the delta, implement the delta, verify the delta.

**Hardware.** Weeks 1–2: Apple Silicon MPS locally, everything is small.
Week 3–4 kernels/serving/distributed: rent CUDA. RTX 4090 ≈ \$0.40–0.80/hr,
A100 40GB ≈ \$1.50–2.50/hr. Budget ~\$40–80 for the month; use spot + stop
instances religiously.

---

## Week 1 — Foundations you'll reuse forever

| Day | Build | You should be able to say |
|---|---|---|
| 1 | Autograd by hand: `micrograd`-style `Value`, then a vectorized autograd over numpy | "A backward pass is a topological sort of a DAG" |
| 2 | Port the engine to numpy `Tensor`: broadcast, matmul, reductions; VJP rules; gradcheck | "A local derivative is a VJP, and I can derive it" |
| 3 | MLP with your own `Tensor` on real data (manual SGD) + identical PyTorch run; training-loop anatomy | "I know exactly what `.backward()` does" |
| 4 | `Conv2d` from scratch via `im2col` + matmul; verify vs `nn.Conv2d`; benchmark both | "Convolution is a matmul with a funny index map" |
| 5 | LeNet → VGG on CIFAR-10; add BN, augmentation, dropout; ablate one at a time | "Regularization is an experiment, not a ritual" |
| 6 | ResNet block from scratch (basic + bottleneck); train a small ResNet | "Residual = identity shortcut, and why it fixed depth" |
| 7 | **Blank-file rebuild:** CNN classifier, no reference | Retention check |

Artifacts: `w1/autograd/`, `w1/cnn/`, `w1/benchmarks.md`

## Week 2 — Sequences to Transformers

| Day | Build | You should be able to say |
|---|---|---|
| 8 | RNN → LSTM → GRU from scratch; BPTT by hand; show gradient clipping's effect | "Why vanilla RNNs die at long range" |
| 9 | Scaled dot-product attention + causal mask + multi-head, from scratch | "Attention is a soft lookup; the mask is the causality" |
| 10 | Full transformer encoder–decoder (tiny char-level task) | "I built the paper" |
| 11 | Tiny GPT on `tinyshakespeare`; sampling (greedy/temperature/top-k/top-p) | "Decoder-only = the encoder's block with a mask" |
| 12 | BPE tokenizer from scratch; data pipeline; token-count sanity checks | "Tokenization is a compression problem wearing a hat" |
| 13 | Modern block: pre-norm, RMSNorm, SwiGLU, RoPE, GQA — all from scratch | "What changed between 2017 and 2024" |
| 14 | **Blank-file rebuild:** nanoGPT-class model, then diff vs your Day 13 | Retention check |

Artifacts: `w2/attention/`, `w2/gpt/`, `w2/tokenizer/`

## Week 3 — Efficient inference (this is where infra starts)

| Day | Build | You should be able to say |
|---|---|---|
| 15 | KV cache + incremental decoding; measure tokens/s vs naive rerun | "Decoding is $\mathcal{O}(n^2)$ without a cache" |
| 16 | Attention memory/compute accounting; tiled (Flash-style) attention in PyTorch; compare to `SDPA` | "Attention is memory-bound; tiling fixes bandwidth" |
| 17 | int8 quantization: affine per-tensor vs per-channel; measure error + speed | "Quantization is a rounding problem with a scale to tune" |
| 18 | Profile it: `torch.profiler`, kernel breakdown, peak memory; find the real bottleneck | "I can name the top-3 kernels by time" |
| 19 | Serve it: FastAPI + dynamic batching; measure TTFT, TPOT, throughput | "Latency and throughput trade off; batching is the lever" |
| 20 | Read `vLLM`'s scheduler + paged block manager; run vLLM, tabulate vs yours | "PagedAttention is virtual memory for KV" |
| 21 | **Blank-file rebuild:** cached decoder + batching loop | Retention check |

Artifacts: `w3/kvcache/`, `w3/serving/`, `w3/benchmarks.md`

## Week 4 — SOTA + training infra + capstone

| Day | Build | You should be able to say |
|---|---|---|
| 22 | Pick one SOTA piece and implement it: MoE router (Mixtral-style) **or** Mamba SSM block | "I can read a 2024 paper and code it" |
| 23 | MoE end-to-end: top-k routing, load-balancing loss, capacity factor | "Sparse models are a routing problem" |
| 24 | Training-scale toolkit: bf16 autocast, grad accumulation, activation checkpointing; measure the trade | "I know what each trick costs and buys" |
| 25 | Distributed: DDP on CPU/gloo first, then 2×GPU session; FSDP/ZeRO sharding math | "Data parallel = all-reduce grads; FSDP = shard the params too" |
| 26 | Data infra: streaming dataset, sequence packing, dedup; measure token/s fed | "The dataloader is usually the silent bottleneck" |
| 27 | Eval harness: perplexity + task eval, fixed seeds, regression tracking | "I can prove a change helped" |
| 28 | **Blank-file rebuild:** capstone-core, from memory | Retention check |
| 29–30 | Capstone finish + writeup in repo (what broke, what you'd do differently) | Shippable artifact |

Artifacts: `w4/moe/`, `w4/dist/`, `capstone/`

---

## Capstone — pick one (Days 28–30)

**A. Tiny LLM, end to end (recommended).** Train a 10–30M param model on
TinyStories → quantize to int8 → serve with batching → eval + a benchmark table.
Touches every layer of the stack, and the artifact is genuinely yours.

**B. Mini inference engine.** Your own KV-cache + paged attention + continuous
batching in PyTorch; benchmark against vLLM on the same model. Closest to the
infra work you're aiming at.

**C. Kernel track.** Triton fused softmax/layernorm/attention, wired into your
tiny model, profiled with speedups. Steeper, highest infra signal.

## AI infra: the actual entry points

- **CUDA/Triton:** Triton tutorials 01–06 are the fastest on-ramp; then fused
  attention. CUDA C: coalesced access, shared memory tiling, one matmul kernel.
- **Compiler:** `torch.compile` backends, graph breaks, and why they cost you.
- **Serving:** vLLM architecture — scheduler → block manager → attention backend.
  Read those three files, not the whole repo.
- **Distributed:** DDP → FSDP/ZeRO-3, plus the collective ops (`all-reduce`,
  `reduce-scatter`, `all-gather`) and when each is the bottleneck.
- **Stretch, if it's going well:** a small PR to vLLM or Triton docs. Reading
  code teaches; fixing it proves.

## Deliberately out of scope this month

Reinforcement learning/RLHF, diffusion models, multi-modal encoders, MLOps
plumbing, GPU cluster ops. Each is a month on its own. Say the word and we
extend after Day 30.

## Math

`MATH.md` holds the stubs, intentionally empty. Ask a question about any stub and
I'll fill in the derivation plus a numeric sanity check you can run.
