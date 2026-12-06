# STATUS — handoff

Updated 2026-12-06. This file is the memory the session itself does not keep.
Read it before touching anything.

## Where we are

| day | state | evidence |
|---|---|---|
| 1 — scalar autograd | **done** | `w1/autograd/`, 19/19 tests; also checked against 300 random DAGs and a 5000-node chain |
| 2 — tensor engine | **done** | `w1/tensor/`, 14/14 tests |
| 3 — MLP + PyTorch comparison | **done** | `w1/mlp/compare.py` prints PASS, loss diff `0.0`, accuracy `0.920` |
| 4 — convolution via im2col | **done** | `w1/conv/`, 9/9 tests; gradients also match torch on 5 extra configs; [benchmarks.md](w1/conv/benchmarks.md) |
| 5 — LeNet/VGG on CIFAR-10 | **next, not started** | see `PLAN.md` |
| 6+ | not started | see `PLAN.md` |

`PLAN.md` holds the 30-day arc; each `w1/*/README.md` holds that day's goal, hints
and definition of done. `principle.md` holds architecture and loss design rules;
`w1/tensor/MATH.md` the minimum autograd theory; `w1/mlp/MLP_MATH.md` the MLP
formulation; `w1/conv/MATH.md` the convolution/index rules, and
`w1/conv/benchmarks.md` the measured naive-vs-im2col-vs-torch comparison.

## Environment

- `.venv` = Python 3.9.6, torch 2.8.0 (MPS works), numpy 2.0.2, matplotlib 3.9.4,
  pymupdf. **numpy 2**: `np.float` no longer exists.
- TeX Live 2025: `pdflatex`/`latex` work; **`lualatex` fails** (its font cache is
  outside the sandbox).
- No `libgs`, no `pdftoppm`, no Inkscape, no graphviz. `qlmanage` is blocked.
- This machine's BLAS emits **spurious** FP warnings from matmul; `pytest.ini`
  filters only that message and nothing else.
- GitHub is sometimes throttled (0–60 KB/s); PyPI is fast.
- **torchvision is not installed.** Day 5's CIFAR-10 needs it plus a ~170 MB
  download; install into `.venv` when you start.

## Decisions made, and why

- **Math notes were cut down** from formal (dual spaces, cotangents, VJP naming) to
  a 102-line minimum: that theory was causing more confusion than value. Do not
  reintroduce it unless asked.
- **Finish your own engine before using torch** was chosen over skipping ahead.
- **Figures: TikZ only, PDF only, one `fig/` per day** with its own `build.sh`.
  The matplotlib version was built, compared, then deleted (`4b1e8d4` → `2a999c9`).
  PDF keeps real selectable text; the SVG route flattened labels into outlines.
- **`pytest.ini`** filters `.*encountered in matmul` because of the BLAS bug above.
- **`dsh-latex` plugin is installed** (profile `desktop`) so chat renders `$...$`.
- **`~/.dsh/AGENTS.md` rules 4 and 5** encode "all equations in LaTeX" and the
  `/gup <topic>` ground-up explanation command.

## How to work with this user

- They write the implementations. Locate bugs by line and explain the fix; do not
  hand over a finished solution unless they ask for one.
- No jargon dumps. Concrete, hand-checkable examples; define each symbol; keep
  explanations short. They are re-learning linear algebra and calculus, so start
  from shapes and numbers rather than formal theory.
- They decide tool and design choices themselves when shown options side by side.
- Commit and push after each finished step, with a message that records the outcome.

## Next action

Day 5: LeNet → VGG on CIFAR-10 with `torch`, adding batch norm, augmentation and
dropout, ablating one change at a time. First install `torchvision` into `.venv`
and fetch the dataset (both need network; PyPI is fast, the dataset host may not
be). Per the plan's Day 5 row: `w1/cnn/`.

Day 4 is closed: 9/9 tests, five extra configurations verified against
`torch.nn.functional.conv2d`, benchmark table in `w1/conv/benchmarks.md`. If a new
session needs the convolution internals, read `w1/conv/MATH.md` first.

## Guardrails

- `w1/*/test_*.py` are contracts: never edit them.
- Repo: `github.com/AFLuo/ml_learning_process`, branch `main`, SSH remote.
- Update this file at the end of any session that changes the state above.
