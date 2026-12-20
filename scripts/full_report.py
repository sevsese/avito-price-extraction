"""Сверка финальных CSV и контроль переноса порогов внутри val."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from price_qa.common import NONE, calibrate, read_chats

ROOT = Path("runs/full_train")


def load_rows(path, chats):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if [r["chat_id"] for r in data] != [c.chat_id for c in chats]:
        raise ValueError(f"Нарушен порядок или состав chat_id в {path}")
    return data


def load_scores(run, name, chats):
    with (run / f"cand_scores_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    # Старые дампы могут содержать второй блок с оценками NONE.
    n = len(chats)
    if len(data) not in (n, 2 * n) or [r["chat_id"] for r in data[:n]] != [c.chat_id for c in chats]:
        raise ValueError(f"Оценки {name} не согласованы с данными")
    return [(r["answer"] or NONE, float(r["score"])) for r in data[:n]]


def predict(chats, scores, thresholds):
    result = []
    for c, (answer, margin) in zip(chats, scores, strict=True):
        t = thresholds[c.vertical]
        result.append(answer if t is not None and margin >= t else NONE)
    return result


def folds(chats, seed=137, k=5):
    """Разбиение только для диагностики порогов. Веса моделей фиксированы."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, c in enumerate(chats):
        groups[c.vertical, c.target != NONE].append(i)
    blocks = [[] for _ in range(k)]
    for indices in groups.values():
        rng.shuffle(indices)
        for j, i in enumerate(indices):
            blocks[j % k].append(i)
    return blocks


def crossfit(chats, scores, seed=137):
    result = [None] * len(chats)
    for hold in folds(chats, seed):
        train = sorted(set(range(len(chats))) - set(hold))
        thresholds = calibrate([chats[i] for i in train], [scores[i] for i in train])
        guesses = predict([chats[i] for i in hold], [scores[i] for i in hold], thresholds)
        for i, value in zip(hold, guesses, strict=True):
            result[i] = value
    return result


def macro(chats, pred):
    counts = defaultdict(lambda: [0, 0])
    for c, p in zip(chats, pred, strict=True):
        counts[c.vertical][0] += p == c.target and p != NONE
        counts[c.vertical][1] += int(p != NONE) + int(c.target != NONE)
    return sum(2 * a / max(1, b) for a, b in counts.values()) / len(counts)


def verify(run, name, chats, scores, thresholds):
    pred = predict(chats, scores, thresholds)
    data = load_rows(run / name, chats)
    column = "target_price" if name == "answer.csv" else "target"
    for c, a, row in zip(chats, pred, data, strict=True):
        if row.get(column) != a or (
            a != NONE and not any(a in m["text"] for m in c.messages if not m["side"])
        ):
            raise ValueError(f"Ошибка проверки {name}, chat_id={c.chat_id}")
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    val, test = [read_chats(Path(n + ".csv")) for n in ("val", "test")]
    rows = []
    for exp in ("B3", "D1", "D5", "both"):
        root = Path("runs/augmentation") if exp == "both" else ROOT
        run = root / f"{exp}-s{args.seed}"
        if not (run / "metrics.json").exists():
            continue
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        scores = load_scores(run, "val", val)
        th = calibrate(val, scores)
        if th != metrics["thresholds"] or metrics["calibration_source"] != "val.csv":
            raise ValueError("Пороги не совпадают с калибровкой на val")
        pred = verify(run, "val_predictions.csv", val, scores, th)
        verify(run, "answer.csv", test, load_scores(run, "test", test), th)
        if abs(macro(val, pred) - metrics["macro_f1"]) > 1e-10:
            raise ValueError("Расхождение Macro F1")
        # Only the calibration folds vary. Neither training nor test predictions are repeated.
        checks = [macro(val, crossfit(val, scores, seed)) for seed in range(137, 157)]
        row = dict(
            model=exp,
            macro=macro(val, pred),
            crossfit=checks[0],
            crossfit_mean=mean(checks),
            crossfit_std=stdev(checks),
            zero=macro(val, predict(val, scores, dict.fromkeys(th, 0.0))),
            errors=sum(c.target != p for c, p in zip(val, pred)),
            **{v: x["f1"] for v, x in metrics["by_vertical"].items()},
            **{f"threshold_{v}": th[v] for v in sorted(th)},
        )
        print(row)
        rows.append(row)
    if not rows:
        parser.error("Сначала запустите run_dialogue.py с --full-train")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / f"comparison-s{args.seed}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
