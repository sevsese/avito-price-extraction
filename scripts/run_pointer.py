"""Сравнение B2, P2 и иерархического указателя на фиксированном сплите 42."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from price_qa.common import NONE, calibrate, read_chats, split_train
from price_qa.pointer import PricePointer
from price_qa.v3core import BASE_DIR, RankerHead, export_candidates, load_b2, load_cache, macro_f1, save_cache


def export_val(output, device):
    val = read_chats(Path("val.csv"))
    run = Path("runs/B2-s42")
    model = load_b2(run, device)
    tokenizer = AutoTokenizer.from_pretrained(run / "model", use_fast=True)
    options = SimpleNamespace(max_length=256, batch_size=8)
    candidates, windows = export_candidates(model, tokenizer, val, options, device, tag="val-s42")
    save_cache(output / "val_s42", val, candidates, windows, "B2-s42")


class Split:
    def __init__(self, path, chats, *, oof=False):
        info = json.loads((path / "cache_info.json").read_text(encoding="utf-8"))
        expected = "oof_folds" if oof else "B2-s42"
        if info["b2_id"] != expected or info["k"] != 20:
            raise ValueError(f"Expected {expected} top-20 cache in {path}")
        arrays, self.meta, _ = load_cache(path)
        self.chats = chats
        self.features = torch.from_numpy(arrays["features"])
        self.margins = torch.from_numpy(arrays["margins"])
        self.valid = torch.from_numpy(arrays["valid"])
        self.messages = torch.full_like(self.valid, -1, dtype=torch.long)
        self.starts = torch.full_like(self.messages, -1)
        self.gold = torch.full((len(chats),), -1, dtype=torch.long)
        for i, (chat, row) in enumerate(zip(chats, self.meta, strict=True)):
            if chat.chat_id != row["chat_id"] or chat.vertical != row["vertical"]:
                raise ValueError(f"Cache order differs at {path}, row {i}")
            if chat.target == NONE:
                self.gold[i] = 0
            for j, cand in enumerate(row["candidates"]):
                self.messages[i, j] = cand["message_id"]
                self.starts[i, j] = cand["cs"]
                if cand["text"] == chat.target:
                    self.gold[i] = j + 1

    def batch(self, indices, stats, device):
        features = self.features.index_select(0, indices).to(device).float()
        margins = self.margins[indices].to(device)
        valid = self.valid[indices].to(device)
        z = ((margins - stats[0]) / stats[1]).masked_fill(~valid, 0)
        return features, z, margins, valid, self.messages[indices].to(device), self.starts[indices].to(device)

    def guesses(self, margins):
        scores, indices = margins.max(1)
        return [
            (row["candidates"][j]["text"] if row["k"] else NONE, score)
            for row, j, score in zip(self.meta, indices.tolist(), scores.tolist(), strict=True)
        ]


def load_splits():
    train, dev, cal = split_train(read_chats(Path("train.csv")), 42)
    oof = BASE_DIR / "oof"
    with (oof / "folds.csv").open(encoding="utf-8") as file:
        folds = {row["chat_id"]: int(row["fold"]) for row in csv.DictReader(file)}
    # Кеш собран по фолдам с сохранением порядка строк внутри фолда.
    # У повторяющихся chat_id встречаются разные target, поэтому берём метки построчно.
    train.sort(key=lambda chat: folds[chat.chat_id])
    if set(folds) != {chat.chat_id for chat in train}:
        raise ValueError("OOF membership differs from train seed 42")
    if set(folds).intersection(chat.chat_id for chat in dev + cal):
        raise ValueError("OOF leakage into dev/cal")
    data = Split(oof / "oof_cache", train, oof=True)
    if any(row["fold"] != folds[row["chat_id"]] for row in data.meta):
        raise ValueError("OOF cache fold mismatch")
    return data, Split(BASE_DIR / "A1/dev_s42", dev), Split(BASE_DIR / "A1/cal_s42", cal)


@torch.inference_mode()
def predict(model, split, stats, device):
    model.eval()
    predictions = []
    for indices in torch.arange(len(split.chats)).split(128):
        batch = split.batch(indices, stats, device)
        if isinstance(model, RankerHead):
            logits, _ = model(*batch[:4])
        else:
            logits = model(*batch)
        predictions.append((logits[:, 1:] - logits[:, :1]).cpu())
    return torch.cat(predictions).masked_fill(~split.valid, -torch.inf)


def train_pointer(train, dev, cal, stats, seed, device, output):
    torch.manual_seed(seed)
    model = PricePointer(train.features.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    indices = torch.where(train.gold >= 0)[0]
    best, best_epoch = -1, 0
    checkpoint = output / f"pointer_s{seed}.pt"
    for epoch in range(1, 11):
        model.train()
        for idx in indices[torch.randperm(len(indices))].split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*train.batch(idx, stats, device))
            loss = torch.nn.functional.cross_entropy(logits, train.gold[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        thresholds = calibrate(cal.chats, cal.guesses(predict(model, cal, stats, device)))
        score, _ = macro_f1(dev.chats, dev.guesses(predict(model, dev, stats, device)), thresholds)
        print(f"seed={seed} epoch={epoch} dev={score:.5f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(
                dict(
                    state=model.state_dict(),
                    stats=stats,
                    thresholds=thresholds,
                    epoch=epoch,
                    seed=seed,
                    split_seed=42,
                ),
                checkpoint,
            )
        elif epoch - best_epoch >= 2:
            break
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state"])
    return model, best_epoch


def evaluate(split, scores, thresholds):
    guesses = split.guesses(scores)
    f1, counts = macro_f1(split.chats, guesses, thresholds)
    predictions = []
    errors = dict(false_price=0, missed=0, wrong_price=0)
    top1 = 0
    multi = []
    for i, (chat, (answer, score)) in enumerate(zip(split.chats, guesses, strict=True)):
        cutoff = thresholds[chat.vertical]
        prediction = answer if cutoff is not None and score >= cutoff else NONE
        predictions.append(prediction)
        top1 += answer == chat.target != NONE
        if split.meta[i]["n_windows"] > 1:
            multi.append(i)
        if prediction != chat.target:
            if chat.target == NONE:
                errors["false_price"] += 1
            elif prediction == NONE:
                errors["missed"] += 1
            else:
                errors["wrong_price"] += 1
    multi_f1, _ = macro_f1([split.chats[i] for i in multi], [guesses[i] for i in multi], thresholds)
    return {
        "macro_f1": f1,
        "vertical_f1": {v: 2 * c / max(1, p + t) for v, (c, p, t) in counts.items()},
        "multi_f1": multi_f1,
        "top1_recall": top1 / sum(x[2] for x in counts.values()),
        "errors": errors,
    }, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/pointer"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output, device = args.output, torch.device(args.device)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    train, dev, cal = load_splits()
    margins = train.margins[train.valid]
    stats = (margins.mean().item(), margins.std().item())
    report = {
        "split_seed": 42,
        "train_rows": len(train.chats),
        "skipped": int((train.gold < 0).sum()),
        "epochs": {},
    }
    print(report, flush=True)
    models = {}
    for seed in (42, 137, 3407):
        model, epoch = train_pointer(train, dev, cal, stats, seed, device, output)
        models[f"pointer_s{seed}"] = model
        report["epochs"][seed] = epoch
    del train
    previous = torch.load(BASE_DIR / "rank/head_P2_s42.pt", map_location=device, weights_only=True)
    p2 = RankerHead("P2").to(device)
    p2.load_state_dict(previous["state_dict"])

    def get_scores(split):
        scores = {"B2": split.margins, "P2": predict(p2, split, previous["margin_stats"], device)}
        heads = {name: predict(model, split, stats, device) for name, model in models.items()}
        scores.update(heads)
        scores["pointer_mean"] = torch.stack(list(heads.values())).mean(0)
        return scores

    thresholds = {name: calibrate(cal.chats, cal.guesses(scores)) for name, scores in get_scores(cal).items()}
    report["thresholds"] = thresholds
    if not (output / "val_s42/cache_info.json").exists():
        export_val(output, device)
    val = Split(output / "val_s42", read_chats(Path("val.csv")))
    for name, split in [("dev", dev), ("val", val)]:
        report[name] = {}
        outputs = {}
        for key, scores in get_scores(split).items():
            metrics, outputs[key] = evaluate(split, scores, thresholds[key])
            report[name][key] = metrics
            print(name, key, metrics, flush=True)
        with (output / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chat_id", *outputs])
            for chat, row in zip(split.chats, zip(*outputs.values(), strict=True), strict=True):
                writer.writerow([chat.chat_id, *row])
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
