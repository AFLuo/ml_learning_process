# ml_learning_process

Working repository for this machine's DSH workspace.

## Contents

- [PLAN.md](PLAN.md) — 30-day implementation-first plan: CNN → Transformer → AI infra
- [PAPERS.md](PAPERS.md) — read-to-implement protocol + reading ladder
- [MATH.md](MATH.md) — math question stubs, filled in on request

## Layout (grows as work happens)

```
w1/   foundations: autograd, MLP, CNN, ResNet
w2/   sequences: RNN, attention, GPT, tokenizer
w3/   inference: KV cache, quantization, serving, profiling
w4/   scale: MoE, distributed, data/eval infra
papers/  one folder per paper: NOTES.md, impl.py, test_impl.py, RESULTS.md
capstone/
```

## Notes

- `github_key.pub` is intentionally untracked: it is a local setup artifact,
  not source code. See `.gitignore`.
