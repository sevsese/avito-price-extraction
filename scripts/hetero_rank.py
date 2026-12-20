"""CatBoostRanker на OOF-оценках B2, N1, Pointer, Cross-Encoder и CatBoost."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool

from price_qa.candidates import extract
from price_qa.common import NONE, finish, read_chats, split_train, write_score_rows
from scripts.hetero_oof import ROOT, V3, folds
from scripts.joint_ensemble import load

NAMES = ("b2", "n1", "pointer", "cross", "cat")


def stored(path, chats, biaffine=False):
    result = []
    with path.open(encoding="utf8") as f:
        for line, chat in zip(f, chats, strict=True):
            data = json.loads(line)
            if biaffine:
                key = data["chat_id"]
                scores = {c["text"]: c["margin"] for c in data["candidates"]}
            else:
                key, scores = data
            if key != chat.chat_id:
                raise ValueError(f"Misaligned scores in {path}")
            result.append(scores)
    return result


def oof(train):
    for fold, _, hold in folds(train):
        tables = [stored(V3 / f"cache_fold{fold}/meta.jsonl", hold, True)]
        tables.extend(stored(ROOT / f"{name}-{fold}.jsonl", hold) for name in NAMES[1:])
        yield from zip(hold, zip(*tables, strict=True), strict=True)


def csv_scores(folder, split, chats):
    table = {}
    with (Path("runs") / folder / f"cand_scores_{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            row = table.setdefault(r["chat_id"], {})
            key = r["answer"]
            if key != NONE:
                row[key] = max(row.get(key, -np.inf), float(r["score"]))
    if set(table) != {c.chat_id for c in chats}:
        raise ValueError(f"Wrong split for {folder}")
    return [table[c.chat_id] for c in chats]


def deployment(split, chats):
    starts, packed, scores = load(Path("runs/joint-cache"), 42, split, chats)
    strings = json.loads(packed)
    pointer = stored(ROOT / f"pointer-{split}.jsonl", chats)
    cross = csv_scores("bert-cross-v2", split, chats)
    cat = csv_scores("catboost-v2", split, chats)
    for i, c in enumerate(chats):
        a, b = starts[i : i + 2]
        rows = []
        for values in (scores[0], scores[2]):
            idx = a + np.argsort(-values[a:b])[:20]
            rows.append({strings[k]: float(values[k]) for k in idx})
        yield c, (*rows, pointer[i], cross[i], cat[i])


def group(chat, tables):
    """Одно место в группе на точный текст. NONE участвует как отдельная строка."""
    ordered, candidates = [], {NONE: None}
    for name, row in zip(NAMES, tables, strict=True):
        if name == "cat":
            row = {s: math.log(max(p, 1e-6) / max(1 - p, 1e-6)) for s, p in row.items()}
        ranked = sorted(row, key=row.get, reverse=True)
        candidates.update(dict.fromkeys(ranked[:5]))
        ordered.append((row, {s: i + 1 for i, s in enumerate(ranked)}, ranked))
    parsed = extract(chat)
    amounts = {x.answer: x.value for x in parsed}
    values = sorted(set(amounts.values()), reverse=True)
    for answer in candidates:
        x = {
            "none": answer == NONE,
            "length": len(answer),
            "digits": sum(c.isdigit() for c in answer),
            "parsed": answer in amounts,
            "value": math.log1p(amounts.get(answer, 0)),
            "amount_rank": values.index(amounts[answer]) if answer in amounts else -1,
            "messages": len(chat.messages),
            "mentions": len(parsed),
        }
        for v in ("Goods", "Realty", "Services", "Transport"):
            x[v] = chat.vertical == v
        votes = 0
        for name, (row, ranks, ranked) in zip(NAMES, ordered, strict=True):
            best = row[ranked[0]] if ranked else -30.0
            second = row[ranked[1]] if len(ranked) > 1 else -30.0
            score = 0.0 if answer == NONE else row.get(answer, -30.0)
            rank = ranks.get(answer, 99)
            votes += int(rank == 1)
            x.update(
                {
                    name + "_score": score,
                    name + "_rank": rank,
                    name + "_best": best,
                    name + "_gap": best - second,
                    name + "_delta": score - best,
                }
            )
        x["votes"] = votes
        yield answer, x


def dataset(stream, training=False):
    rows, labels, ids, groups = [], [], [], []
    skipped = 0
    for i, (c, tables) in enumerate(stream):
        names, features = zip(*group(c, tables))
        if training and (len(names) == 1 or c.target not in names):
            skipped += 1
            continue
        groups.append(names)
        rows.extend([list(r.values()) for r in features])
        ids.extend([i] * len(names))
        if training:
            labels.extend(int(a == c.target) for a in names)
    print("groups", len(groups), "rows", len(rows), "skipped", skipped, flush=True)
    pool = Pool(
        np.asarray(rows, dtype=np.float32),
        label=labels if training else None,
        group_id=ids,
        feature_names=list(features[0]),
    )
    return pool, groups


def score(model, split, chats):
    pool, groups = dataset(deployment(split, chats))
    logits = model.predict(pool, thread_count=6)
    start = 0
    guesses, dump = [], []
    for c, names in zip(chats, groups, strict=True):
        row = logits[start : start + len(names)]
        start += len(names)
        row = row - row[0]
        dump.extend((c.chat_id, s, float(x)) for s, x in zip(names, row))
        if len(names) == 1:
            guesses.append((NONE, -np.inf))
        else:
            best = int(row[1:].argmax()) + 1
            guesses.append((names[best], float(row[best])))
    write_score_rows(ROOT / f"cand_scores_{split}.csv", dump)
    return guesses


def main():
    train, _, cal = split_train(read_chats(Path("train.csv")), 42)
    val, test = read_chats(Path("val.csv")), read_chats(Path("test.csv"))
    pool, groups = dataset(oof(train), training=True)
    model = CatBoostRanker(
        loss_function="PairLogit",
        iterations=450,
        depth=6,
        learning_rate=0.06,
        l2_leaf_reg=5,
        thread_count=6,
        random_seed=42,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(pool)
    model.save_model(str(ROOT / "ranker.cbm"))
    model.load_model(str(ROOT / "ranker.cbm"))
    guesses = [score(model, name, split) for name, split in (("cal", cal), ("val", val), ("test", test))]
    finish(
        ROOT,
        cal,
        val,
        test,
        *guesses,
        oof_groups=len(groups),
        oof_rows=pool.num_row(),
        models=NAMES,
        features=pool.get_feature_names(),
    )


if __name__ == "__main__":
    main()
