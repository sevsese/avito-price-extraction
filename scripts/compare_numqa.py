"""Сравнение NumQA и B3 на тех же чатах. Запуск из корня через python -m scripts.compare_numqa."""

import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from price_qa.bert import macro_f1_with_thresholds, score_qa_split
from price_qa.candidates import MASKED
from price_qa.common import NONE, calibrate, qa_diagnostics, read_chats, split_train
from price_qa.numqa import NumericalQA, prepare_numeric
from price_qa.v3core import load_b2


def digit_turns(chat):
    return sum(
        not msg["side"] and bool(re.search(r"\d", MASKED.sub("", msg["text"]))) for msg in chat.messages
    )


def evaluate(path, args, device, calibration, dev, val, numeric=False):
    tokenizer = AutoTokenizer.from_pretrained(path / "model", use_fast=True)
    if numeric:
        model = NumericalQA(args.checkpoint, args.biaffine_dim, getattr(args, "numeric_only", False))
        weights = torch.load(path / "model/numqa.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        model.to(device)
        del weights
    else:
        model = load_b2(path, device)
    if model.U.shape != (128, 128):
        raise ValueError("Expected d=128 for both runs")

    def score(chats, prepare=prepare_numeric):
        return score_qa_split(
            model,
            tokenizer,
            chats,
            args,
            device,
            is_biaffine=True,
            prepare_examples=prepare if numeric else None,
        )[0]

    thresholds = calibrate(calibration, score(calibration))
    dev_f1 = macro_f1_with_thresholds(dev, score(dev), thresholds)
    guesses = score(val)
    answers = np.array(
        [
            g[0] if thresholds[c.vertical] is not None and g[1] >= thresholds[c.vertical] else NONE
            for g, c in zip(guesses, val, strict=True)
        ]
    )
    with (path / "val_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = [(r["chat_id"], r["target"]) for r in csv.DictReader(stream)]
    if saved != [(c.chat_id, a) for c, a in zip(val, answers, strict=True)]:
        raise ValueError(f"Saved answers differ from reloaded checkpoint in {path}")
    stats = dict(
        dev_macro_f1=dev_f1,
        macro_f1=macro_f1_with_thresholds(val, guesses, thresholds),
        thresholds=thresholds,
        diagnostics=qa_diagnostics(val, guesses, thresholds),
        correct_before_threshold=sum(g[0] == c.target != NONE for g, c in zip(guesses, val)),
    )
    # На чатах с несколькими числовыми репликами отделяем выбор фрагмента от отказа.
    multiple = [
        (c.target, g[0], pred)
        for c, g, pred in zip(val, guesses, answers, strict=True)
        if c.target != NONE and digit_turns(c) >= 2
    ]
    stats["multiple_digit_turns"] = dict(
        positives=len(multiple),
        correct_before=sum(gold == raw for gold, raw, _ in multiple),
        correct_after=sum(gold == str(pred) for gold, _, pred in multiple),
        missed=sum(str(pred) == NONE for _, _, pred in multiple),
    )
    if numeric:
        # Диагностика зависимости от числовой поправки при фиксированных весах.
        # Пороги подбираем заново только на calibration. Выбор модели уже завершён.
        def without_numbers(tokenizer, chats, examples):
            windows = prepare_numeric(tokenizer, chats, examples)
            for item, _ in windows:
                item["numeric"] = item["numeric"][:0]
            return windows

        no_num_thresholds = calibrate(calibration, score(calibration, without_numbers))
        stats["dev_without_numeric_correction"] = macro_f1_with_thresholds(
            dev, score(dev, without_numbers), no_num_thresholds
        )
    print(path, stats, flush=True)
    return answers, stats


def paired_interval(verticals, gold, first, second, repeats=20000):
    """Ресэмплируем совместные исходы обоих предсказаний внутри каждой вертикали."""
    rng = np.random.default_rng(42)
    delta = np.zeros(repeats)
    groups = np.unique(verticals)
    for v in groups:
        # Строка — признаки, достаточные для вычисления обоих F1 одного чата.
        rows = np.stack(
            [
                gold != NONE,
                first != NONE,
                (first == gold) & (gold != NONE),
                second != NONE,
                (second == gold) & (gold != NONE),
            ],
            axis=1,
        )
        patterns, counts = np.unique(rows[verticals == v], axis=0, return_counts=True)
        sample = rng.multinomial(counts.sum(), counts / counts.sum(), size=repeats)
        truth, p1, c1, p2, c2 = (sample @ patterns).T
        delta += 2 * c2 / np.maximum(1, truth + p2) - 2 * c1 / np.maximum(1, truth + p1)
    return np.quantile(delta / len(groups), [0.025, 0.975]).tolist()


def summarize(chats, first, second, names=("B3", "NumQA")):
    gold = np.array([c.target for c in chats])
    verticals = np.array([c.vertical for c in chats])
    n = np.array([digit_turns(c) for c in chats])
    result = dict(
        bootstrap_95=paired_interval(verticals, gold, first, second),
        fixed=int(((first != gold) & (second == gold)).sum()),
        broken=int(((first == gold) & (second != gold)).sum()),
        both_wrong=int(((first != gold) & (second != gold)).sum()),
    )
    for name, answers in zip(names, (first, second), strict=True):
        ok = (answers == gold) & (gold != NONE)
        other = (answers != gold) & (answers != NONE) & (gold != NONE)
        data = dict(
            correct=int(ok.sum()),
            wrong_price=int(other.sum()),
            missed=int(((gold != NONE) & (answers == NONE)).sum()),
            false_price=int(((gold == NONE) & (answers != NONE)).sum()),
        )
        for group in (0, 1, 2, 3):
            mask = (np.minimum(n, 3) == group) & (gold != NONE)
            data[f"digit_turns_{group}"] = [int(ok[mask].sum()), int(mask.sum())]
        result[name] = data
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/bert-numqa-s42"))
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opts = parser.parse_args()
    args = SimpleNamespace(**json.loads((opts.run / "model/config_numqa.json").read_text(encoding="utf-8")))
    base = opts.run.parent / f"B3-s{args.split_seed}"
    _, dev, cal = split_train(read_chats(opts.data / "train.csv"), args.split_seed)
    val = read_chats(opts.data / "val.csv")
    torch.set_num_threads(6)
    splits = (args, torch.device(opts.device), cal, dev, val)
    first, a = evaluate(base, *splits)
    second, b = evaluate(opts.run, *splits, numeric=True)
    if getattr(args, "numeric_only", False):
        full = opts.run.parent / f"bert-numqa-s{args.split_seed}"
        conf = json.loads((full / "model/config_numqa.json").read_text(encoding="utf-8"))
        if conf.get("numeric_only") or any(
            conf[k] != getattr(args, k)
            for k in ("checkpoint", "split_seed", "max_length", "max_answer_tokens", "biaffine_dim")
        ):
            raise ValueError("Full NumQA must use the same split, backbone and span configuration")
        third, c = evaluate(full, SimpleNamespace(**conf), *splits[1:], numeric=True)
        result = dict(
            baseline=base.name,
            baseline_scores=a,
            numeric_scores=b,
            full_numqa=full.name,
            numqa_scores=c,
            numeric_vs_b3=summarize(val, first, second, ("B3", "N1")),
            numeric_vs_numqa=summarize(val, third, second, ("NumQA", "N1")),
        )
    else:
        result = summarize(val, first, second)
        result.update(baseline=base.name, baseline_scores=a, numqa_scores=b)
    print(result)
    (opts.run / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
