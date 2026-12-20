"""Рисует кривые обучения из train_log.csv (train loss по шагам, val loss по эпохам)."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_log(path):
    steps, epochs, losses = [], [], []
    val_points = []
    section = "train"
    with Path(path).open(encoding="utf-8") as file:
        for row in csv.reader(file):
            if not row:
                continue
            if row[0] == "step":
                section = "train"
                continue
            if row[0] == "epoch":
                section = "val"
                continue
            if section == "train":
                steps.append(int(row[0]))
                epochs.append(int(row[1]))
                losses.append(float(row[2]))
            else:
                val_points.append((int(row[0]), float(row[1])))
    return steps, epochs, losses, val_points


def smooth(values, window=50):
    return [
        sum(values[max(0, i - window) : i + 1]) / len(values[max(0, i - window) : i + 1])
        for i in range(len(values))
    ]


def main():
    parser = argparse.ArgumentParser(description="Plot QA training curves from train_log.csv.")
    parser.add_argument("logs", nargs="+", help="train_log.csv files")
    parser.add_argument("--output", type=Path, default=Path("runs/qa_curves.png"))
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for path in args.logs:
        steps, epochs, losses, val_points = read_log(path)
        label = Path(path).parent.name
        axes[0].plot(steps, smooth(losses), label=f"{label} (train, smoothed)")
        if val_points:
            axes[1].plot(
                [e for e, _ in val_points],
                [v for _, v in val_points],
                marker="o",
                label=f"{label} (val positives)",
            )
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("train loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val loss (positive dialogs)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output, dpi=130)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
