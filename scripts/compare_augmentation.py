"""Сравнение вариантов обучения одной архитектуры. Файлы test используются только для проверки формата."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from price_qa.common import NONE, calibrate, read_chats
from run_dialogue import AUGMENTATIONS
from scripts.compare_dialogue import bootstrap, numeric_turns
from scripts.full_report import crossfit, load_scores, macro, predict, verify

ROOT = Path("runs/augmentation")


def stress_test(path, val, thresholds, pred):
    """Продолжения о времени и встрече, которых не было в paired_collator."""
    import torch

    from predict import load_model, score

    tails = (
        "Буду на месте к 17 часам.",
        "Встречаемся у подъезда номер 3?",
        "Напишу за 15 минут до приезда.",
        "Вам удобно в 11 утра?",
    )
    extended = [
        replace(c, messages=c.messages + [dict(side=False, text=tails[i % len(tails)])])
        for i, c in enumerate(val)
    ]
    device = torch.device("cuda")
    model = load_model(path, device)
    scores = [(a, m) for a, m, _ in score(model, extended, device)]
    after = predict(extended, scores, thresholds)
    changed = [(c.target, a, b) for c, a, b in zip(val, pred, after, strict=True) if a != b]
    return dict(
        extended_f1=macro(val, after),
        changed=len(changed),
        broken=sum(a == g for g, a, b in changed),
        fixed=sum(b == g for g, a, b in changed),
    )


def compare(seed, stress):
    val, test = [read_chats(Path(k + ".csv")) for k in ("val", "test")]
    multi = [i for i, c in enumerate(val) if c.target != NONE and len(numeric_turns(c)) >= 2]
    rows = []
    preds = []
    for mode in ("both-state", "none", "neutral", "pairs", "both", "pairs-state"):
        path = ROOT / f"{mode}-s{seed}"
        if mode == "both-state" and not (path / "metrics.json").exists():
            path = Path("runs/full_train") / f"D5-s{seed}"
        if not (path / "metrics.json").exists():
            continue
        data = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        pairs, neutral, state = AUGMENTATIONS[mode]
        assert data["experiment"] == "D5" and data["seed"] == seed and data["selected_epoch"] == 2
        assert data["calibration_source"] == "val.csv" and data["synthetic_chats"] == 480 * int(pairs)
        assert data.get("neutral_turns", True) == neutral and data.get("state_loss", True) == state
        scores = load_scores(path, "val", val)
        th = calibrate(val, scores)
        assert data["thresholds"] == th
        pred = verify(path, "val_predictions.csv", val, scores, th)
        verify(path, "answer.csv", test, load_scores(path, "test", test), th)
        preds.append(pred)
        checks = [macro(val, crossfit(val, scores, k)) for k in range(137, 157)]
        wrong = [(c.target, p) for c, p in zip(val, pred, strict=True) if p != c.target]
        row = dict(
            mode=mode,
            macro=macro(val, pred),
            cv=mean(checks),
            cv_sd=stdev(checks),
            zero=macro(val, predict(val, scores, dict.fromkeys(th, 0.0))),
            errors=len(wrong),
            fp=sum(g == NONE for g, p in wrong),
            fn=sum(p == NONE for g, p in wrong),
            wrong_span=sum(NONE not in pair for pair in wrong),
            multi_correct=sum(val[i].target == pred[i] for i in multi),
            **{k: v["f1"] for k, v in data["by_vertical"].items()},
        )
        if stress:
            row.update(stress_test(path, val, th, pred))
        print(
            mode,
            round(row["macro"], 5),
            round(row["cv"], 5),
            round(row["zero"], 5),
            row["errors"],
            row["multi_correct"],
            flush=True,
        )
        rows.append(row)
    if not rows or rows[0]["mode"] != "both-state":
        raise ValueError("Нужен исходный запуск с обеими аугментациями и обучением состояния")
    for row, (lo, hi) in zip(rows, bootstrap(val, preds, seed), strict=True):
        row.update(delta_lo=lo, delta_hi=hi)
    ROOT.mkdir(parents=True, exist_ok=True)
    name = "stress" if stress else "comparison"
    with (ROOT / f"{name}-s{seed}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    compare(args.seed, args.stress)
