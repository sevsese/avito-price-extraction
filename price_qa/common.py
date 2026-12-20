"""Общие примитивы: чтение датасета, сплит train/calibration, калибровка
порогов NONE по вертикалям, подсчёт F1, запись артефактов прогона."""

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass

NONE = "NONE"


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str | None


def read_chats(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            Chat(row["chat_id"], row["vertical"], json.loads(row["payload"]), row.get("target"))
            for row in csv.DictReader(file)
        ]


def split_train(chats, seed):
    """Train 85% / Dev 7,5% (выбор checkpoint) / Calibration 7,5% (пороги).

    Стратификация по (вертикаль, наличие ответа); строки с одинаковым chat_id
    целиком в одной выборке."""
    by_id = defaultdict(list)
    for chat in chats:
        by_id[chat.chat_id].append(chat)
    groups = defaultdict(list)
    for copies in by_id.values():
        groups[copies[0].vertical, all(chat.target == NONE for chat in copies)].append(copies)
    rng = random.Random(seed)
    train, dev, calibration = [], [], []
    for group in groups.values():
        rng.shuffle(group)
        cut_cal = round(len(group) * 0.075)
        cut_dev = cut_cal + round(len(group) * 0.075)
        calibration.extend(chat for copies in group[:cut_cal] for chat in copies)
        dev.extend(chat for copies in group[cut_cal:cut_dev] for chat in copies)
        train.extend(chat for copies in group[cut_dev:] for chat in copies)
    rng.shuffle(train)
    return train, dev, calibration


def qa_diagnostics(chats, guesses, thresholds):
    """Метрики фазы A3 по детальным предсказаниям QA (guesses — тройки
    (answer, score, detail)) на одном сплите с заданными порогами."""
    by_vertical = defaultdict(lambda: [0, 0, 0])
    for chat, guess in zip(chats, guesses, strict=True):
        answer, score = guess[0], guess[1]
        threshold = thresholds[chat.vertical]
        prediction = answer if threshold is not None and score >= threshold else NONE
        counts = by_vertical[chat.vertical]
        counts[0] += prediction != NONE and chat.target != NONE  # TP (есть ответ, предсказан)
        counts[1] += prediction != NONE and chat.target == NONE  # FP
        counts[2] += prediction == NONE and chat.target != NONE  # FN
    answerability = {
        vertical: {"f1": 2 * tp / max(1, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}
        for vertical, (tp, fp, fn) in by_vertical.items()
    }
    positives = [(c, g) for c, g in zip(chats, guesses, strict=True) if c.target != NONE]
    predicted = [
        (c, g)
        for c, g in positives
        if g[0] != NONE and (thresholds[c.vertical] is not None and g[1] >= thresholds[c.vertical])
    ]

    def f1_of(chat_guesses):
        by = defaultdict(lambda: [0, 0, 0])
        for chat, (answer, score, _) in chat_guesses:
            threshold = thresholds[chat.vertical]
            prediction = answer if threshold is not None and score >= threshold else NONE
            counts = by[chat.vertical]
            counts[0] += prediction == chat.target and prediction != NONE
            counts[1] += prediction != NONE
            counts[2] += chat.target != NONE
        return sum(2 * c / max(1, p + t) for c, p, t in by.values()) / max(1, len(by))

    start_hits = end_hits = 0
    for chat, (answer, score, detail) in predicted:
        gold_spans = detail.get("gold_spans", [])
        if any(detail["start"] == gs for gs, _ in gold_spans):
            start_hits += 1
        if any(detail["end"] == ge for _, ge in gold_spans):
            end_hits += 1
    total = max(1, len(positives))
    return {
        "answerability_f1": {v: round(r["f1"], 4) for v, r in answerability.items()},
        "answerability_macro_f1": round(sum(r["f1"] for r in answerability.values()) / len(answerability), 4),
        "positive_em": round(sum(g[0] == c.target for c, g in predicted) / total, 4),
        "start_accuracy": round(start_hits / max(1, len(predicted)), 4),
        "end_accuracy": round(end_hits / max(1, len(predicted)), 4),
        "top3_span_recall": round(
            sum(c.target in (g[2].get("topk", [])[:3]) for c, g in positives) / total, 4
        ),
        "top5_span_recall": round(sum(c.target in g[2].get("topk", []) for c, g in positives) / total, 4),
        "single_window_f1": round(
            f1_of([(c, g) for c, g in zip(chats, guesses, strict=True) if not g[2].get("multi_window")]), 4
        ),
        "multi_window_f1": round(
            f1_of([(c, g) for c, g in zip(chats, guesses, strict=True) if g[2].get("multi_window")]), 4
        ),
        "token_boundary_coverage": round(
            sum(bool(g[2].get("gold_alignable")) for c, g in positives) / total, 4
        ),
    }


def calibrate(chats, guesses):
    groups = defaultdict(list)
    totals = defaultdict(int)
    for chat, guess in zip(chats, guesses, strict=True):
        answer, score = guess[0], guess[1]
        totals[chat.vertical] += chat.target != NONE
        if answer != NONE:
            groups[chat.vertical].append((score, answer == chat.target))

    thresholds = {}
    for vertical, total in totals.items():
        pairs = sorted(groups[vertical], reverse=True)
        best_f1, threshold = 0.0, None
        correct = 0
        for i, (score, match) in enumerate(pairs, 1):
            correct += match
            if i < len(pairs) and score == pairs[i][0]:
                continue
            f1 = 2 * correct / (i + total)
            if f1 > best_f1:
                best_f1, threshold = f1, float(score)
        thresholds[vertical] = threshold
    return thresholds


def write_score_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "answer", "score"])
        writer.writerows(rows)


def finish(output, calibration, val, test, cal_scores, val_scores, test_scores, **extra):
    thresholds = calibrate(calibration, cal_scores)
    by_vertical = defaultdict(lambda: [0, 0, 0])
    val_details = []
    for split_name, chats, guesses in [("val", val, val_scores), ("test", test, test_scores)]:
        filename = "answer.csv" if split_name == "test" else "val_predictions.csv"
        with (output / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["chat_id", "target_price" if split_name == "test" else "target"])
            for chat, guess in zip(chats, guesses, strict=True):
                answer, score = guess[0], guess[1]
                threshold = thresholds[chat.vertical]
                prediction = answer if threshold is not None and score >= threshold else NONE
                writer.writerow([chat.chat_id, prediction])
                if split_name == "val":
                    if len(guess) > 2:
                        val_details.append((chat, guess))
                    counts = by_vertical[chat.vertical]
                    counts[0] += prediction == chat.target and prediction != NONE
                    counts[1] += prediction != NONE
                    counts[2] += chat.target != NONE

    metrics = {}
    for vertical, (correct, predicted, total) in sorted(by_vertical.items()):
        metrics[vertical] = {
            "f1": 2 * correct / max(1, predicted + total),
            "precision": correct / max(1, predicted),
            "recall": correct / max(1, total),
            "correct": correct,
            "predicted": predicted,
            "positives": total,
        }
    if val_details:
        extra["qa_diagnostics"] = qa_diagnostics(
            [chat for chat, _ in val_details], [guess for _, guess in val_details], thresholds
        )
    report = {
        "macro_f1": sum(row["f1"] for row in metrics.values()) / len(metrics),
        "by_vertical": metrics,
        "thresholds": thresholds,
        **extra,
    }
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (output / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)
