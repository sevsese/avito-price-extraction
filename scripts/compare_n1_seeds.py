"""Парное сравнение B3 и N1 по сохранённым оценкам без повторного инференса."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from price_qa.common import NONE, calibrate, read_chats, split_train
from scripts.analyze_paired import SEEDS
from scripts.compare_numqa import digit_turns


def read_rows(path, chats):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # В дампах первая половина — лучший фрагмент, вторая — оценки NONE.
    if path.name.startswith("cand_scores_"):
        if len(rows) != 2 * len(chats):
            raise ValueError(f"Unexpected score layout in {path}")
        rows = rows[: len(chats)]
    if [r["chat_id"] for r in rows] != [c.chat_id for c in chats]:
        raise ValueError(f"Chat IDs do not match in {path}")
    return rows


def evaluate_run(path, cal, val, test):
    saved = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    rows = read_rows(path / "cand_scores_cal.csv", cal)
    thresholds = calibrate(cal, [(r["answer"], float(r["score"])) for r in rows])
    if thresholds != saved["thresholds"]:
        raise ValueError(f"Calibration mismatch in {path}")
    scores = read_rows(path / "cand_scores_val.csv", val)
    predictions = read_rows(path / "val_predictions.csv", val)
    for c, r, p in zip(val, scores, predictions, strict=True):
        threshold = thresholds[c.vertical]
        answer = r["answer"] if threshold is not None and float(r["score"]) >= threshold else NONE
        if answer != p["target"]:
            raise ValueError(f"Prediction mismatch in {path} on {c.chat_id}")
    for c, r in zip(test, read_rows(path / "answer.csv", test), strict=True):
        price = r.get("target_price", r.get("target"))
        if price != NONE and not (price and any(not m["side"] and price in m["text"] for m in c.messages)):
            raise ValueError(f"Invalid test answer in {path} on {c.chat_id}")
    y = np.array([c.target for c in val])
    pred = np.array([r["target"] for r in predictions])
    vertical = np.array([c.vertical for c in val])
    correct = (y == pred) & (y != NONE)
    metrics = {}
    for v in np.unique(vertical):
        mask = vertical == v
        total = (mask & (y != NONE)).sum() + (mask & (pred != NONE)).sum()
        metrics[str(v)] = float(2 * (mask & correct).sum() / max(total, 1))
    metrics["macro_f1"] = mean(metrics.values())
    if not math.isclose(metrics["macro_f1"], saved["macro_f1"], abs_tol=1e-12):
        raise ValueError(f"F1 mismatch in {path}")
    multiple = np.array([digit_turns(c) >= 2 for c in val])
    metrics.update(
        correct=int(correct.sum()),
        multiple_correct=int((correct & multiple).sum()),
        wrong_price=int(((pred != y) & (pred != NONE) & (y != NONE)).sum()),
        missed=int(((pred == NONE) & (y != NONE)).sum()),
        false_price=int(((pred != NONE) & (y == NONE)).sum()),
    )
    return pred, metrics, saved


def paired_bootstrap(y, vertical, pairs, repeats=20000):
    """Одна и та же выборка чатов во всех запусках, с сохранением размеров категорий."""
    rng = np.random.default_rng(42)
    columns = [y != NONE]
    for pair in pairs:
        for pred in pair:
            columns.extend([pred != NONE, (pred == y) & (y != NONE)])
    outcomes = np.column_stack(columns)
    groups = np.unique(vertical)
    delta = np.zeros(repeats)
    for v in groups:
        patterns, counts = np.unique(outcomes[vertical == v], axis=0, return_counts=True)
        totals = rng.multinomial(counts.sum(), counts / counts.sum(), size=repeats) @ patterns
        f1 = 2 * totals[:, 2::2] / np.maximum(1, totals[:, :1] + totals[:, 1::2])
        delta += (f1[:, 1::2] - f1[:, ::2]).mean(axis=1)
    return np.quantile(delta / len(groups), [0.025, 0.975]).tolist()


def main():
    root = Path("runs")
    train, val, test = [read_chats(Path(name + ".csv")) for name in ("train", "val", "test")]
    pairs, results = [], []
    for seed in map(int, SEEDS):
        _, _, cal = split_train(train, seed)
        a, b3, base = evaluate_run(root / f"B3-s{seed}", cal, val, test)
        b, n1, saved = evaluate_run(root / f"bert-numeric-s{seed}", cal, val, test)
        if not (
            saved["seed"] == saved["split_seed"] == seed
            and saved["numeric_only"]
            and saved["biaffine_dim"] == 128
            and saved["train_windows"] == base["train_windows"]
        ):
            raise ValueError(f"Unmatched experiment for seed {seed}")
        pairs.append((a, b))
        results.append(
            dict(
                seed=seed,
                B3=b3,
                N1=n1,
                delta=n1["macro_f1"] - b3["macro_f1"],
                selected_epochs=[base["selected_epoch"], saved["selected_epoch"]],
            )
        )
    summary = {}
    for key in results[0]["B3"]:
        x = [r["B3"][key] for r in results]
        y = [r["N1"][key] for r in results]
        d = [b - a for a, b in zip(x, y, strict=True)]
        summary[key] = dict(
            B3=mean(x), N1=mean(y), delta=mean(d), sd_B3=stdev(x), sd_N1=stdev(y), sd_delta=stdev(d)
        )
    interval = paired_bootstrap(np.array([c.target for c in val]), np.array([c.vertical for c in val]), pairs)
    report = dict(
        pairs=results,
        summary=summary,
        mean_delta_bootstrap_95=interval,
        n1_wins=sum(row["delta"] > 0 for row in results),
    )
    output = root / "n1_vs_b3.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output, summary["macro_f1"], interval)


if __name__ == "__main__":
    main()
