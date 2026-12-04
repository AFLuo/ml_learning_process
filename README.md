# ml_learning_process

Working repository for this machine's DSH workspace.

## Contents

- [STATUS.md](STATUS.md) — handoff: where we are, decisions, how to work
- [PLAN.md](PLAN.md) — 30-day implementation-first plan: CNN → Transformer → AI infra
- [PAPERS.md](PAPERS.md) — read-to-implement protocol + reading ladder
- [principle.md](principle.md) — architecture + loss design rules (why relu where, how wide, why this loss)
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

## Run

Environment lives in `.venv/` (gitignored). Python 3.9 · torch 2.8.0 (MPS) ·
numpy 2.0.2 · pytest 8.4.2.

```bash
.venv/bin/python -m pytest -q                     # everything
.venv/bin/python -m pytest w1/autograd -q         # one day
```

Or activate it: `source .venv/bin/activate`, then `python` / `pytest` / `git`.

Rebuild from scratch if needed:

```bash
python3 -m venv .venv
PIP_CACHE_DIR=$PWD/.tools/pipcache .venv/bin/python -m pip install torch numpy pytest
```

## Notes

- `github_key.pub` is intentionally untracked: it is a local setup artifact,
  not source code. See `.gitignore`.
