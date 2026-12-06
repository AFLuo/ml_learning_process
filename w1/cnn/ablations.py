"""Run the Day 5 ablation table and write w1/cnn/benchmarks.md.

    .venv/bin/python w1/cnn/ablations.py            # all five runs, 5 epochs
    .venv/bin/python w1/cnn/ablations.py --epochs 8  # longer, if time allows

Each run is a separate process so a crash cannot poison the others, and every row
uses the same seed. Writes JSON lines to results.jsonl and rewrites the table in
benchmarks.md between markers.
"""

import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results.jsonl"
TABLE = HERE / "benchmarks.md"

RUNS = [
    ("LeNet baseline", ["--model", "lenet"]),
    ("LeNet + BN", ["--model", "lenet", "--bn"]),
    ("LeNet + dropout 0.3", ["--model", "lenet", "--dropout", "0.3"]),
    ("LeNet + augmentation", ["--model", "lenet", "--augment"]),
    ("SmallVGG baseline", ["--model", "vgg"]),
    ("SmallVGG + BN + augmentation", ["--model", "vgg", "--bn", "--augment"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    with RESULTS.open("w") as fh:
        for label, extra in RUNS:
            cmd = [sys.executable, str(HERE / "train.py"),
                   "--epochs", str(args.epochs), "--seed", str(args.seed), "--quiet", *extra]
            print(f"running {label} ...", flush=True)
            out = subprocess.run(cmd, capture_output=True, text=True)
            if out.returncode != 0:
                print(out.stderr[-800:], flush=True)
                continue
            summary = json.loads(out.stdout.strip().splitlines()[-1])
            summary["label"] = label
            fh.write(json.dumps(summary) + "\n")
            fh.flush()
            rows.append(summary)
            print(f"  acc {summary['final_acc']:.3f}  ({summary['seconds']}s)", flush=True)

    if not rows:
        print("no runs completed")
        return

    by_label = {r["label"]: r["final_acc"] for r in rows}
    base_lenet = by_label.get("LeNet baseline", rows[0]["final_acc"])
    base_vgg = by_label.get("SmallVGG baseline", base_lenet)

    lines = [
        "| run | test acc | Δ vs its baseline | params | time |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        base = base_vgg if r["label"].startswith("SmallVGG") else base_lenet
        delta = r["final_acc"] - base
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| {r['label']} | {r['final_acc']:.3f} | {sign}{delta:.3f} | "
            f"{r['params']:,} | {r['seconds']}s |"
        )

    body = "\n".join(lines)
    header = (
        "# Day 5 ablations\n\n"
        f"CIFAR-10, {args.epochs} epochs, batch 128, SGD momentum 0.9, weight decay 5e-4, "
        f"lr 0.01, seed {args.seed}. One change per row, everything else identical.\n\n"
        "<!-- BEGIN TABLE -->\n"
    )
    footer = "\n<!-- END TABLE -->\n"
    TABLE.write_text(header + body + footer)
    print(f"\nwrote {TABLE.name} with {len(rows)} rows")


if __name__ == "__main__":
    main()
