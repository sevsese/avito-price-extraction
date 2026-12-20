"""Объединение маржей B2, B3, N1 по всем фрагментам, отдельно для каждого seed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from price_qa.common import NONE, calibrate, read_chats, split_train

MODELS = ("B2", "B3", "bert-numeric")
SEEDS = (42, 137, 3407)


def load(root, seed, name, chats, reference=None):
    folder = root / str(seed)
    with np.load(folder / f"{name}.npz") as data:
        if data["ids"].tolist() != [c.chat_id for c in chats]:
            raise ValueError(f"Chat IDs mismatch for {name}, seed {seed}")
        starts = data["starts"]
        packed = data["strings"].tobytes()
    if reference is not None:
        if not np.array_equal(starts, reference[0]) or packed != reference[1]:
            raise ValueError("Different candidate layouts across seeds")
    scores = np.stack([np.load(folder / f"{name}-{m}-s{seed}.npy") for m in MODELS])
    if scores.shape[1] != starts[-1] or not np.isfinite(scores).all():
        raise ValueError("Invalid margin cache")
    return starts, packed, scores


def winners(starts, strings, scores):
    result = []
    for a, b in zip(starts[:-1], starts[1:]):
        if a == b:
            result.append((NONE, -float("inf")))
        else:
            idx = a + scores[a:b].argmax()
            result.append((strings[idx], float(scores[idx])))
    return result


def decide(guesses):
    return [s if margin >= 0 else NONE for s, margin in guesses]


def metrics(chats, answers):
    counts = {}
    for c, answer in zip(chats, answers, strict=True):
        row = counts.setdefault(c.vertical, [0, 0, 0])
        row[0] += int(answer == c.target != NONE)
        row[1] += int(answer != NONE)
        row[2] += int(c.target != NONE)
    f1 = {v: 2 * k / max(1, p + t) for v, (k, p, t) in counts.items()}
    return dict(
        macro_f1=sum(f1.values()) / len(f1),
        by_vertical=f1,
        correct=sum(r[0] for r in counts.values()),
        predicted=sum(r[1] for r in counts.values()),
    )


def centered(chats, starts, scores, cfg):
    result = np.empty(scores.shape[1], dtype=np.float64)
    for chat, a, b in zip(chats, starts[:-1], starts[1:], strict=True):
        row = cfg[chat.vertical]
        result[a:b] = np.asarray(row["weights"]) @ scores[:, a:b] - row["threshold"]
    return result


def fit_seed(root, train, seed):
    _, dev, cal = split_train(train, seed)
    starts, packed, raw = load(root, seed, "cal", cal)
    strings = json.loads(packed)
    # Разность с NONE уже убирает сдвиг. Деление на стандартное отклонение
    # лучшей маржи согласует масштаб трёх моделей.
    scales = [
        max(float(np.std([x for _, x in winners(starts, strings, s) if np.isfinite(x)])), 1e-6) for s in raw
    ]
    scores = raw / np.asarray(scales)[:, None]
    grid = np.array([(a, b, 10 - a - b) for a in range(1, 9) for b in range(1, 10 - a)]) / 10
    verticals = sorted({c.vertical for c in cal})
    f1 = []
    for w in grid:
        g = winners(starts, strings, w @ scores)
        th = calibrate(cal, g)
        labels = [s if x >= th[c.vertical] else NONE for c, (s, x) in zip(cal, g)]
        f1.append(metrics(cal, labels)["by_vertical"])
    dev_starts, dev_packed, dev_raw = load(root, seed, "dev", dev)
    dev_strings = json.loads(dev_packed)
    variants = []
    # Усредняем хорошие тройки весов, чтобы избежать произвольного выбора при ничьей.
    for strength in (0, 40, 120, 400):
        cfg = {}
        for v in verticals:
            quality = np.array([row[v] for row in f1])
            weights = np.average(grid, axis=0, weights=np.exp(strength * (quality - quality.max())))
            cfg[v] = dict(weights=weights.tolist(), threshold=0.0)
        g = winners(starts, strings, centered(cal, starts, scores, cfg))
        for v, threshold in calibrate(cal, g).items():
            cfg[v]["threshold"] = threshold
        margins = centered(dev, dev_starts, dev_raw / np.asarray(scales)[:, None], cfg)
        result = metrics(dev, decide(winners(dev_starts, dev_strings, margins)))
        variants.append(dict(strength=strength, dev_f1=result["macro_f1"], categories=cfg))
    return dict(
        scales=scales,
        equal=variants[0],
        category=max(variants[1:], key=lambda v: v["dev_f1"]),
        dev_grid={v["strength"]: v["dev_f1"] for v in variants},
    )


def combine(root, configs, split, chats):
    reference = None
    totals = {}
    for seed, cfg in configs.items():
        starts, packed, scores = load(root, seed, split, chats, reference)
        if reference is None:
            reference = starts, packed
        normalized = scores / np.array(cfg["scales"])[:, None]
        for variant in ("equal", "category"):
            part = centered(chats, starts, normalized, cfg[variant]["categories"])
            if variant not in totals:
                totals[variant] = part
            else:
                totals[variant] += part
    strings = json.loads(reference[1])
    return {v: winners(reference[0], strings, scores / len(configs)) for v, scores in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/joint-cache"))
    parser.add_argument("--output", type=Path, default=Path("runs/ensemble-joint"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    train = read_chats(Path("train.csv"))
    configs = {seed: fit_seed(args.root, train, seed) for seed in args.seeds}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "weights.json").write_text(json.dumps(dict(models=MODELS, seeds=configs), indent=2))
    for split in ("val", "test"):
        chats = read_chats(Path(split + ".csv"))
        for variant, guesses in combine(args.root, configs, split, chats).items():
            out = args.output if variant == "category" else args.output / "equal"
            out.mkdir(exist_ok=True)
            labels = decide(guesses)
            if split == "val":
                report = metrics(chats, labels)
                print(variant, report)
                (out / "metrics.json").write_text(json.dumps(report, indent=2))
            name = "val_predictions.csv" if split == "val" else "answer.csv"
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["chat_id", "target" if split == "val" else "target_price"])
                writer.writerows((c.chat_id, s) for c, s in zip(chats, labels, strict=True))


if __name__ == "__main__":
    main()
