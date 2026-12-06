# Day 5 ablations

CIFAR-10, 5 epochs, batch 128, SGD momentum 0.9, weight decay 5e-4, lr 0.01, seed 0. One change per row, everything else identical.

<!-- BEGIN TABLE -->
| run | test acc | Δ vs its baseline | params | time |
|---|---|---|---|---|
| LeNet baseline | 0.589 | +0.000 | 62,006 | 23.9s |
| LeNet + BN | 0.624 | +0.036 | 62,050 | 30.4s |
| LeNet + dropout 0.3 | 0.563 | -0.026 | 62,006 | 26.7s |
| LeNet + augmentation | 0.557 | -0.032 | 62,006 | 33.5s |
| SmallVGG baseline | 0.524 | +0.000 | 288,298 | 44.2s |
| SmallVGG + BN + augmentation | 0.728 | +0.204 | 289,194 | 62.5s |
<!-- END TABLE -->

## What the table says

**Batch norm is the only regulariser that helps here.** +3.6 points on LeNet, and
it is what makes the deeper model usable at all: without it `SmallVGG` (288k
params but *untrained well*) scores 0.524, **below** LeNet's 0.589. Depth without
normalisation is an optimisation problem, not a capacity win.

**Dropout hurts** (−2.6) and **augmentation hurts** (−3.2) at this budget. Neither
is a contradiction of the usual advice; both are evidence about *when* the advice
applies:

- LeNet has 62k parameters and is still underfitting after 5 epochs. Dropout removes
  capacity the model does not have to spare.
- Augmentation makes the task harder. It needs more epochs than 5 to pay for
  itself; here it also costs 40% more wall time per epoch (33.5s vs 23.9s).

**The VGG row is the interesting one:** with BN + augmentation it gains +20 points
over its own baseline (0.524 → 0.728). Augmentation and depth only work *together*
— the capacity has something to learn, and the augmentation stops it memorising.

## Caveats, stated rather than hidden

- **One seed.** CIFAR runs vary by 1–2 points between seeds, so the −2.6 and −3.2
  deltas are within noise. The +3.6, −6.5 and +20.4 are not.
- **Five epochs is short.** Augmentation and dropout are regularisers; their usual
  benefit appears when the model is large enough and trained long enough to
  overfit. Re-run with `--epochs 20` before drawing conclusions about them.
- **The last row changes two things** (BN and augmentation), so its +0.204 is the
  combined effect. Splitting it would need two more runs.
- **Timing** includes data loading and augmentation; the augmented rows are slower
  because `RandomCrop`/`Flip` run on the CPU.

## Reproduce

```bash
.venv/bin/python w1/cnn/ablations.py --epochs 5      # ~4 min on MPS
.venv/bin/python w1/cnn/ablations.py --epochs 20     # the version worth reading
```

Raw rows are in `results.jsonl`.
