"""Ансамбль: слияние дампов кандидатных скоров нескольких прогонов
в logit-пространстве; веса и пороги NONE подбираются на cal-сплите."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

from price_qa.common import NONE, calibrate, finish, read_chats, split_train


def logit(score):
    p = min(max(score, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


TRANSFORMS = {"logit": logit, "raw": lambda score: score}


def load_scores(run_dirs, split):
    tables = []
    for run in run_dirs:
        path = Path(run) / f"cand_scores_{split}.csv"
        table = defaultdict(dict)
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                table[row["chat_id"]][row["answer"]] = float(row["score"])
        tables.append(table)
    return tables


def fuse(tables, chats, weights, transforms, stats):
    guesses = []
    for chat in chats:
        fused = {}
        none_score = 0.0
        for weight, table, transform, (mean, std) in zip(weights, tables, transforms, stats):
            scores = table.get(chat.chat_id)
            if not scores or weight == 0:
                continue
            none_logit = transform(scores.get(NONE, 0.0))
            relatives = {}
            for answer, score in scores.items():
                relative = (transform(score) - none_logit - mean) / std
                if answer == NONE:
                    none_score += weight * relative
                else:
                    relatives[answer] = relative
            if not relatives:
                continue
            # A model that did not score some answer ranks it just below its own worst.
            fallback = min(relatives.values()) - 1.0
            for answer in set(fused) | set(relatives):
                fused[answer] = fused.get(answer, 0.0) + weight * relatives.get(answer, fallback)
        if not fused:
            guesses.append((NONE, -1.0))
            continue
        best = max(fused, key=fused.get)
        guesses.append((best, fused[best] - none_score))
    return guesses


def fit_stats(table, transform):
    values = []
    for scores in table.values():
        if NONE in scores:
            none_logit = transform(scores[NONE])
            values.extend(transform(score) - none_logit for answer, score in scores.items() if answer != NONE)
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5 or 1.0
    return mean, std


def macro_f1(chats, guesses):
    thresholds = calibrate(chats, guesses)
    by_vertical = defaultdict(lambda: [0, 0, 0])
    for chat, (answer, score) in zip(chats, guesses, strict=True):
        threshold = thresholds[chat.vertical]
        prediction = answer if threshold is not None and score >= threshold else NONE
        counts = by_vertical[chat.vertical]
        counts[0] += prediction == chat.target and prediction != NONE
        counts[1] += prediction != NONE
        counts[2] += chat.target != NONE
    f1s = [2 * c / max(1, p + t) for c, p, t in by_vertical.values()]
    return sum(f1s) / len(f1s)


def weight_grid(n):
    steps = (0.0, 0.25, 0.5, 0.75, 1.0)
    combos = set()
    for combo in product(steps, repeat=n):
        total = sum(combo)
        if total:
            combos.add(tuple(round(w / total, 4) for w in combo))
    return sorted(combos)


def main():
    parser = argparse.ArgumentParser(description="Ensemble candidate-level score dumps from several runs.")
    parser.add_argument("runs", nargs="+", help="Run directories with cand_scores_{cal,val,test}.csv")
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("runs/ensemble"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--transforms", help="Comma transforms per run: logit (probabilities) or raw (logits)."
    )
    parser.add_argument("--weights", help="Comma-separated fixed weights, e.g. 1,1,0.5")
    args = parser.parse_args()

    train, dev, calibration = split_train(read_chats(args.data / "train.csv"), args.seed)
    val = read_chats(args.data / "val.csv")
    test = read_chats(args.data / "test.csv")
    splits = {"cal": calibration, "val": val, "test": test}
    scores = {name: load_scores(args.runs, name) for name in splits}

    if args.transforms:
        transforms = [TRANSFORMS[name] for name in args.transforms.split(",")]
    else:
        transforms = [TRANSFORMS["raw"]] * len(args.runs)
    assert len(transforms) == len(args.runs)
    stats = [fit_stats(scores["cal"][i], transforms[i]) for i in range(len(args.runs))]

    def fuse_with(weights):
        return {name: fuse(scores[name], splits[name], weights, transforms, stats) for name in splits}

    if args.weights:
        weights = tuple(float(w) for w in args.weights.split(","))
        assert len(weights) == len(args.runs)
    else:
        ranked = sorted(
            weight_grid(len(args.runs)),
            key=lambda w: macro_f1(calibration, fuse_with(w)["cal"]),
            reverse=True,
        )
        weights = ranked[0]
        print("Top-5 on calibration:", flush=True)
        for w in ranked[:5]:
            print(f"  {w} cal-F1={macro_f1(calibration, fuse_with(w)['cal']):.4f}", flush=True)
    print(f"Chosen weights: {list(zip(args.runs, weights))}", flush=True)

    guesses = [fuse_with(weights)[name] for name in ("cal", "val", "test")]
    args.output.mkdir(parents=True, exist_ok=True)
    finish(
        args.output, calibration, val, test, *guesses, weights={str(r): w for r, w in zip(args.runs, weights)}
    )


if __name__ == "__main__":
    main()
