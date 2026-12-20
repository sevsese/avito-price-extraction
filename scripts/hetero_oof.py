"""OOF-оценки пяти моделей на групповых фолдах B2 из V3."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from price_qa.baseline import CandidateData
from price_qa.bert import biaffine_loss, cross_examples, cross_loss, fit, loader, predict, qa_examples
from price_qa.common import read_chats, split_train
from price_qa.numqa import NumericalQA, prepare_numeric
from price_qa.token_pointer import TokenPointerQA, pointer_loss, training_windows
from scripts.export_joint_scores import layout

ROOT = Path("runs/hetero")
V3 = Path("runs/v3/oof")
BASE = "ai-forever/ruBert-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def folds(train):
    with (V3 / "folds.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [c.chat_id for c in train] != [r["chat_id"] for r in rows]:
        raise ValueError("V3 fold order differs from split 42")
    assignment = [int(r["fold"]) for r in rows]
    assert set(assignment) == {0, 1, 2}
    for fold in range(3):
        learn = [c for c, k in zip(train, assignment) if k != fold]
        hold = [c for c, k in zip(train, assignment) if k == fold]
        if {c.chat_id for c in learn} & {c.chat_id for c in hold}:
            raise ValueError("OOF leakage")
        yield fold, learn, hold


def dump(path, chats, scores):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for c, row in zip(chats, scores, strict=True):
            f.write(json.dumps([c.chat_id, row], ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def grouped(data, scores):
    stream = iter(scores)
    for candidates in data.candidates:
        row = {}
        for c in candidates:
            row[c.answer] = max(row.get(c.answer, -np.inf), float(next(stream)))
        yield row


def tabular(learn, hold, path):
    import pandas as pd
    from catboost import CatBoostClassifier, Pool

    tr = CandidateData.from_chats(learn)
    te = CandidateData.from_chats(hold)
    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        thread_count=6,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        Pool(
            pd.DataFrame(tr.rows),
            tr.labels,
            weight=tr.weights,
            cat_features=["vertical", "prev_word", "next_word"],
        )
    )
    dump(path, hold, grouped(te, model.predict_proba(pd.DataFrame(te.rows))[:, 1]))


def batches(tok, data):
    # Уменьшаем padding. Перемешиваем батчи при каждой эпохе.
    data.sort(key=lambda e: len(e[0]["input_ids"]))
    chunks = [list(range(i, min(i + 8, len(data)))) for i in range(0, len(data), 8)]
    return torch.utils.data.DataLoader(
        data,
        batch_sampler=torch.utils.data.SubsetRandomSampler(chunks),
        collate_fn=loader(tok, data, 8).collate_fn,
    )


def span_scores(tok, model, chats, numeric):
    examples, contexts = qa_examples(tok, chats, 256)
    starts, strings, indices = layout(examples, contexts)
    data = prepare_numeric(tok, chats, examples) if numeric else examples
    values = np.full(starts[-1], -np.inf, dtype=np.float32)
    it = iter(indices)
    for out, metadata in predict(model, loader(tok, data, 8, buyer_turns=not numeric), DEVICE):
        for scores, (i, cls, *_) in zip(out.scores.float().cpu().numpy(), metadata, strict=True):
            a, b, ids = next(it)
            np.maximum.at(values, starts[i] + ids, scores[a, b] - scores[cls, cls])
    for i, j in zip(starts[:-1], starts[1:]):
        yield {strings[k]: float(values[k]) for k in i + np.argsort(-values[i:j])[:20]}


def network(tok, kind, learn, hold, path):
    torch.manual_seed(42)
    args = SimpleNamespace(learning_rate=2e-5, epochs=1 if kind == "cross" else 2)
    if kind == "cross":
        model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1)
        data = cross_examples(tok, learn, CandidateData.from_chats(learn), 256)
        loss = cross_loss
    else:
        examples, _ = qa_examples(tok, learn, 256, training=True)
        if kind == "n1":
            model = NumericalQA(BASE, 128, numeric_only=True)
            data = prepare_numeric(tok, learn, examples)
            loss = biaffine_loss
        else:
            model = TokenPointerQA(AutoModel.from_pretrained(BASE))
            data = []
            for x, m in training_windows(examples, 20):
                item = {k: x[k] for k in tok.model_input_names}
                item["buyer_turns"] = [t + 1 for t in m[2]]
                data.append((item, m))
            loss = pointer_loss
        del examples
    model.to(DEVICE)
    history = fit(model, batches(tok, data), args, DEVICE, loss)
    if not np.isfinite([r[-1] for r in history]).all():
        raise ValueError("Nonfinite training loss")
    if kind == "cross":
        test = CandidateData.from_chats(hold)
        items = cross_examples(tok, hold, test, 256)
        scores = (
            v
            for out, _ in predict(model, loader(tok, items, 8), DEVICE)
            for v in out.logits[:, 0].float().tolist()
        )
        dump(path, hold, grouped(test, scores))
    else:
        dump(path, hold, span_scores(tok, model, hold, kind == "n1"))
    path.with_suffix(".log").write_text(
        json.dumps(
            [float(np.mean([v for _, e, v in history if e == epoch])) for epoch in range(1, args.epochs + 1)]
        )
    )


def main():
    torch.set_num_threads(6)
    ROOT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    train, _, cal = split_train(read_chats(Path("train.csv")), 42)
    for fold, learn, hold in folds(train):
        for kind in ("n1", "pointer", "cross", "cat"):
            dest = ROOT / f"{kind}-{fold}.jsonl"
            if dest.exists():
                continue
            print(dest, len(learn), len(hold), flush=True)
            if kind == "cat":
                tabular(learn, hold, dest)
            else:
                network(tok, kind, learn, hold, dest)
            torch.cuda.empty_cache()
    model = TokenPointerQA(AutoModel.from_pretrained(BASE))
    checkpoint = torch.load("runs/bert-pointer-s42/model/pointer.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model.to(DEVICE)
    for split, chats in [
        ("cal", cal),
        ("val", read_chats(Path("val.csv"))),
        ("test", read_chats(Path("test.csv"))),
    ]:
        dump(ROOT / f"pointer-{split}.jsonl", chats, span_scores(tok, model, chats, False))


if __name__ == "__main__":
    main()
