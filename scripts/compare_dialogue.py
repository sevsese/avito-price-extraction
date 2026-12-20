"""Rebuild the comparison. Use --probe to replay checkpoints on GPU."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from price_qa.candidates import MASKED
from price_qa.common import NONE, Chat, read_chats
from price_qa.dialogue_data import dialogue_run_name

ROOT = Path("runs/dst")


def numeric_turns(chat):
    return [
        j
        for j, m in enumerate(chat.messages)
        if not m["side"] and re.search(r"\d", MASKED.sub("", m["text"]))
    ]


def cases(val):
    rng = random.Random(137)
    tests = []

    def add(label, lines, gold, category="Transport"):
        tests.append(
            (
                label,
                Chat(
                    str(len(tests)),
                    category,
                    [dict(side=j % 2 == 1, text=t) for j, t in enumerate(lines)],
                    str(gold),
                ),
            )
        )

    for lo in range(250, 750, 5):
        hi = lo + rng.choice([10, 20, 30, 40, 50])
        for name, a, b in [("up", lo, hi), ("down", hi, lo)]:
            start = [f"За {a} заберу.", "Здравствуйте."]
            add(name, start + [f"За {b} заберу."], hi)
            add("correct_" + name, start + [f"Я ошибся, имел в виду {b}."], b)
            add("reject_" + name, start + [f"За {b} не готов брать."], a)
            add("other_" + name, start + [f"У другого продавца такой за {b}."], a)
            add("short_" + name, start + [f"{b}?"], hi)
        add("price", [f"Здравствуйте! За {lo} рублей отдадите?"], f"{lo} рублей", "Goods")
        add("discount", [f"Здравствуйте! Скинете {lo} рублей?"], NONE, "Goods")
        add("delivery", [f"Здравствуйте! Уступите {lo} рублей на доставку?"], NONE, "Goods")
        add("negated", [f"За {lo} не готов брать."], NONE)
        add("offer", [f"За {lo} готов брать."], lo)
        # New lexical forms, separate from the 15 initial templates.
        add("new_discount", [f"Можете цену на {lo} руб снизить?"], NONE, "Goods")
        add("new_price", [f"Продадите мне за {lo} руб?"], f"{lo} руб", "Goods")
        add("new_other", [f"Предлагаю {lo}", "Добрый день", f"В магазине он {hi} стоит"], lo)
        add("new_negation", [f"{lo} за него точно не заплачу"], NONE)
        add("new_correction", [f"Даю {hi}", "Ок", f"Точнее {lo}, цифры перепутал"], lo)
    for i, c in enumerate(val):
        turns = numeric_turns(c)
        if len(turns) >= 2 and c.target != NONE:
            for j in turns:
                tests.append((i, Chat(str(i), c.vertical, c.messages[: j + 1], c.target)))
    return tests


def probe(exp, path, val, thresholds, pred):
    import torch
    from transformers import AutoTokenizer

    from price_qa.bert import score_qa_split
    from price_qa.dialogue_model import build, prepare

    saved = torch.load(path / "model/mtqa.pt", map_location="cpu", weights_only=True)
    args = SimpleNamespace(
        checkpoint=saved["checkpoint"],
        experiment=exp,
        batch_size=8,
        max_length=256,
        max_answer_tokens=20,
    )
    model = build(args)
    model.load_state_dict(saved["state_dict"])
    del saved
    device = torch.device("cuda")
    model.to(device)
    tok = AutoTokenizer.from_pretrained(path / "model")

    def predict(chats):
        return score_qa_split(
            model, tok, chats, args, device, True, prepare_examples=prepare if exp in ("D4", "D5") else None
        )[0]

    tests = cases(val)
    scores = predict([c for _, c in tests])
    stats = defaultdict(list)
    for (key, c), (a, m, _) in zip(tests, scores, strict=True):
        stats[key].append((a if m >= thresholds[c.vertical] else NONE) == c.target)
    report = {k: sum(v) for k, v in stats.items() if isinstance(k, str)}
    report["lost"] = sum(any(v) and val[k].target != pred[k] for k, v in stats.items() if isinstance(k, int))
    full = predict(val)
    report["top5_hits"] = sum(c.target != NONE and c.target in s[2]["topk"] for c, s in zip(val, full))
    report["replay_diff"] = sum(
        (a if m >= thresholds[c.vertical] else NONE) != p
        for c, (a, m, _), p in zip(val, full, pred, strict=True)
    )
    return report


def write(rows, name):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootstrap(val, predictions, seed):
    """Paired stratified bootstrap of validation chats with fixed thresholds."""
    import numpy as np

    rng = np.random.default_rng(seed)
    assert len({c.chat_id for c in val}) == len(val)
    gold = np.array([c.target for c in val])
    pred = np.array(predictions)
    draws = np.zeros((5000, len(pred)))
    verticals = sorted({c.vertical for c in val})
    for v in verticals:
        ids = np.array([i for i, c in enumerate(val) if c.vertical == v])
        hit = ((pred == gold) & (gold != NONE)).astype("int32")
        denom = (pred != NONE).astype("int32") + (gold != NONE)
        for start in range(0, len(draws), 100):
            sample = rng.choice(ids, (100, len(ids)))
            f1 = 2 * hit[:, sample].sum(-1) / denom[:, sample].sum(-1).clip(min=1)
            draws[start : start + 100] += f1.T / len(verticals)
    return np.quantile(draws - draws[:, 0:1], [0.025, 0.975], axis=0).T


def compare(run_probe, seed):
    val = read_chats(Path("val.csv"))
    counts = [len(numeric_turns(c)) for c in val]
    rows, probes = [], []
    predictions = []
    for exp in ["B3", "D1", "D3", "D4", "D5"]:
        run_name = dialogue_run_name(exp, seed)
        path = (Path("runs") if exp == "B3" else ROOT) / run_name
        if not (path / "metrics.json").exists():
            continue
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf8"))
        with (path / "val_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        assert [r["chat_id"] for r in data] == [c.chat_id for c in val]
        pred = [r["target"] for r in data]
        predictions.append(pred)
        wrong = {i for i, c in enumerate(val) if c.target != pred[i]}
        if exp == "B3":
            base = wrong
        fp = sum(val[i].target == NONE for i in wrong)
        fn = sum(pred[i] == NONE for i in wrong)
        row = dict(
            model=exp,
            epoch=metrics["selected_epoch"],
            macro=round(metrics["macro_f1"], 6),
            **{k: round(v["f1"], 5) for k, v in metrics["by_vertical"].items()},
            errors=len(wrong),
            fp=fp,
            fn=fn,
            bad=len(wrong) - fp - fn,
            fixed=len(base - wrong),
            broken=len(wrong - base),
        )
        for n in (2, 3):
            ids = [i for i, c in enumerate(val) if counts[i] >= n and c.target != NONE]
            row[f"accuracy_{n}plus"] = round(sum(i not in wrong for i in ids) / len(ids), 5)
        print(row, flush=True)
        rows.append(row)
        cache = ROOT / f"{run_name}-probe.json"
        if run_probe and not cache.exists():
            result = probe(exp, path, val, metrics["thresholds"], pred)
            cache.write_text(json.dumps(result, indent=2), encoding="utf8")
        if cache.exists():
            probes.append(dict(model=exp, **json.loads(cache.read_text(encoding="utf8"))))
    for row, (lo, hi) in zip(rows, bootstrap(val, predictions, seed)):
        row.update(delta_lo=round(lo, 5), delta_hi=round(hi, 5))
    write(rows, f"comparison-s{seed}.csv")
    if probes:
        write(probes, f"probes-s{seed}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    p.add_argument("--seed", default=137, type=int)
    args = p.parse_args()
    compare(args.probe, args.seed)
