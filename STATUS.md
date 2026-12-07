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
| 5 — LeNet/VGG on CIFAR-10 | **done** | `w1/cnn/`, six-row ablation table in [benchmarks.md](w1/cnn/benchmarks.md); best 0.728 (SmallVGG+BN+aug) |
| 6 — ResNet block + small ResNet | **next, not started** | see `PLAN.md` |
| 7+ | not started | see `PLAN.md` |

`PLAN.md` holds the 30-day arc; each `w1/*/README.md` holds that day's goal, hints
and definition of done. `principle.md` holds architecture and loss design rules;
`w1/tensor/MATH.md` the minimum autograd theory; `w1/mlp/MLP_MATH.md` the MLP
formulation; `w1/conv/MATH.md` the convolution/index rules, and
`w1/conv/benchmarks.md` the measured naive-vs-im2col-vs-torch comparison.

## Environment

- **Windows 11 + RTX 5080** (16 GB, sm_120, driver 621.24, PCIe 5.0 x16). Moved from
  macOS on 2026-12-07; the checklist was [SETUP-WINDOWS.md](SETUP-WINDOWS.md).
- `.venv` = Python 3.12.10, torch 2.11.0+cu128, torchvision 0.26.0, numpy 2.5.4,
  matplotlib 3.11.2, pytest 9.2.0, pymupdf 2.2. **numpy 2**: `np.float` no longer exists.
- `torch.cuda.is_available()` is True, capability `(12, 0)`; a 4096³ fp32 matmul
  measures ~36 TFLOP/s, so the GPU side is healthy.
- CIFAR-10 is back in `w1/cnn/data/` (gitignored) and `pytest w1` = 42 passed.
  LeNet 1 epoch ≈ 20 s on cuda (acc 0.43). The 32×32 net is launch-bound, not
  compute-bound: the GPU idles at ~1.3 GHz of 3.1 GHz and 3% utilisation, so the
  Mac's ~7 s/epoch MPS number was not beaten — bigger models should differ.
- pip hangs in its startup self-version check on this machine; `.venv/pip.ini`
  disables it and points at the Tsinghua mirror (official PyPI is slow here).
- Network: system proxy `127.0.0.1:7897`. `curl` needs `--ssl-no-revoke` for
  `cave.cs.toronto.edu`, whose revocation check stalls. GitHub SSH is fine;
  the CIFAR-10 tarball came down at ~160 KB/s.
- No TeX on Windows yet (`latex`/`pdflatex` missing), so figures fall back to
  mathtext; installing TeX Live switches them back to LaTeX automatically. Also
  no `libgs`, no `pdftoppm`.
- Global DSH config now lives in **`github.com/AFLuo/dsh-agents`** (pushed
  2026-12-07): `AGENTS.md`, `install.sh`, `install.ps1`, `plugins.md`. Installed on
  Windows 2026-12-07: clone to `%USERPROFILE%\dsh-agents`, then `.\install.ps1`
  writes `%USERPROFILE%\.dsh\AGENTS.md` (verified, hash matches; it backs up an
  existing file). If PowerShell blocks the script:
  `powershell -ExecutionPolicy Bypass -File .\install.ps1`. A clone alone is not
  enough — DSH reads its own home, not the repo. The `dsh-latex` plugin is still
  missing on this profile.

## Decisions made, and why

- **Math notes were cut down** from formal (dual spaces, cotangents, VJP naming) to
  a 102-line minimum: that theory was causing more confusion than value. Do not
  reintroduce it unless asked.
- **Finish your own engine before using torch** was chosen over skipping ahead.
- **Figures: matplotlib only, PDF only, one `fig/` per day** with its own `build.sh`;
  text goes through LaTeX when `latex` is on PATH and falls back to mathtext
  otherwise, so a machine without TeX still builds. TikZ was retired 2026-12-07;
  `w1/mlp/fig/mlp_tikz.tex` is kept as the previous version.
  PDF keeps real selectable text; the SVG route flattened labels into outlines.
- **`pytest.ini`** filters `.*encountered in matmul` because of the BLAS bug above.
- **`dsh-latex` plugin is installed on the Mac** (profile `desktop`) so chat renders
  `$...$`; not yet reinstalled on Windows.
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

Day 6: ResNet block from scratch (basic + bottleneck) and train a small ResNet on
CIFAR-10. Plan row: `w1/resnet/`. Reuse `w1/cnn/data.py`; the interesting part is
whether the identity shortcut lets a deeper plain net actually train.

Day 5 is closed: six-row ablation table, BN the only regulariser that helped at
this budget, augmentation+BN worth +20 points on the deeper model. Read
`w1/cnn/benchmarks.md` before repeating the experiment; the caveats there (one
seed, 5 epochs, the last row confounds two changes) are part of the result.

## Guardrails

- `w1/*/test_*.py` are contracts: never edit them.
- Repo: `github.com/AFLuo/ml_learning_process`, branch `main`, SSH remote.
- Update this file at the end of any session that changes the state above.
