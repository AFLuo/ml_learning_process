"""Day 5 — train a small CNN on CIFAR-10.

    .venv/bin/python w1/cnn/train.py --model lenet --epochs 5
    .venv/bin/python w1/cnn/train.py --model vgg --bn --dropout 0.3 --augment

Prints per-epoch lines, then one JSON summary line that the ablation table parses.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F

from data import get_loaders
from models import build


def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.numel()
    return loss_sum / total, correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="lenet", choices=["lenet", "vgg"])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--bn", action="store_true", help="add batch norm after every conv")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--augment", action="store_true", help="random crop + flip on the training set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():            # Windows/Linux + NVIDIA
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")


    train_loader, test_loader = get_loaders(args.batch_size, args.augment)
    model = build(args.model, bn=args.bn, dropout=args.dropout).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum, weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    t0 = time.time()
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
        train_loss = running / len(train_loader.dataset)
        test_loss, test_acc = evaluate(model, test_loader, device)
        best = max(best, test_acc)
        if not args.quiet:
            print(f"epoch {epoch:2d}  train {train_loss:.3f}  test {test_loss:.3f}  acc {test_acc:.3f}",
                  flush=True)

    print(json.dumps({
        "model": args.model, "bn": args.bn, "dropout": args.dropout,
        "augment": args.augment, "epochs": args.epochs, "params": n_params,
        "final_acc": round(test_acc, 4), "best_acc": round(best, 4),
        "seconds": round(time.time() - t0, 1), "device": str(device),
    }))


if __name__ == "__main__":
    main()
