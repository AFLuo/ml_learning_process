# Day 5 — LeNet → VGG on CIFAR-10

The first day where you don't build machinery: the models and the loop are given,
and the work is **measurement**. You run the same network with one change at a
time and record what each change buys.

**Done when** [benchmarks.md](benchmarks.md) has a table with at least five rows —
baseline, +BN, +dropout, +augmentation, and the VGG variant — each trained with the
same seed and the same number of epochs.

## Files

| file | what it is |
|---|---|
| `data.py` | CIFAR-10 loaders; `augment=True` adds random crop + flip |
| `models.py` | `LeNet` and `SmallVGG`, both with `bn` and `dropout` switches |
| `train.py` | the loop; prints a JSON summary line per run |
| `data/` | the dataset (~170 MB, gitignored) |

The dataset is already downloaded. If it ever needs refetching:

```bash
.venv/bin/python -c "import torchvision; torchvision.datasets.CIFAR10('w1/cnn/data', train=True, download=True)"
```

## Run it

```bash
# baseline
.venv/bin/python w1/cnn/train.py --model lenet --epochs 5

# one change at a time
.venv/bin/python w1/cnn/train.py --model lenet --epochs 5 --bn
.venv/bin/python w1/cnn/train.py --model lenet --epochs 5 --dropout 0.3
.venv/bin/python w1/cnn/train.py --model lenet --epochs 5 --augment

# the bigger model
.venv/bin/python w1/cnn/train.py --model vgg --epochs 5 --bn --augment
```

Each run prints per-epoch loss/accuracy, then one JSON line. Keep the JSON lines —
they are the table.

## What to expect

Rough numbers for 5 epochs at batch 128, SGD with momentum, lr 0.01:

| run | test accuracy |
|---|---|
| LeNet, plain | ~55–60% |
| LeNet + BN | ~63–66% |
| LeNet + dropout 0.3 | about the same as baseline — small nets underfit first |
| LeNet + augmentation | ~62–66% |
| SmallVGG + BN + augmentation | ~72–76% |

If a run lands far outside its row, suspect the learning rate before the model.

## The protocol that makes this an experiment

1. **One change per run.** Two changes at once and you learn nothing.
2. **Same seed, same epochs** — otherwise the difference is noise. CIFAR runs vary
   by 1–2 points between seeds, so differences smaller than that are not results.
3. **Record the row even when the change did nothing.** "Dropout made no difference
   at this scale" is a finding.
4. **Read the train loss as well as test accuracy.** Train loss falling while test
   accuracy stalls is overfitting; both stalling is underfitting, and then the fix
   is capacity or learning rate, not regularisation.

## Hints

- Device is chosen automatically: MPS if available, else CPU. A 5-epoch LeNet run
  takes about a minute on MPS.
- `--dropout 0.3` after the first fully-connected layer; `--bn` after every conv.
- Augmentation conflicts with quick convergence: it makes training harder, so it
  usually needs *more* epochs to pay off. Five epochs is borderline — say so in the
  table if the numbers look flat.
- Keep `data/` out of git; it is already in `.gitignore`.
