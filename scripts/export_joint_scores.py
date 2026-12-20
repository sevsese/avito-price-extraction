"""Все допустимые фрагменты покупателя и маржи к NONE для B2, B3 и N1."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from price_qa.bert import loader, predict, qa_examples
from price_qa.common import read_chats, split_train
from price_qa.numqa import NumericalQA, prepare_numeric
from price_qa.v3core import load_b2


def layout(examples, contexts):
    candidates = [{} for _ in contexts]
    indices = []
    for _, (i, cls, turns, offsets) in examples:
        t = np.asarray(turns)
        a, d = np.indices((len(t), 20))
        b = np.minimum(a + d, len(t) - 1)
        ok = (a + d < len(t)) & (t[a] >= 0) & (t[a] == t[b])
        a, b = a[ok], b[ok]
        table = candidates[i]
        ids = [table.setdefault(contexts[i][offsets[x][0] : offsets[y][1]], len(table)) for x, y in zip(a, b)]
        indices.append((a, b, np.asarray(ids, dtype=np.int64)))
    starts = np.cumsum([0] + [len(t) for t in candidates])
    return starts, [s for t in candidates for s in t], indices


def export(root, seed, device):
    path = root / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    _, dev, cal = split_train(read_chats(Path("train.csv")), seed)
    runs = [Path("runs") / f"{name}-s{seed}" for name in ("B2", "B3", "bert-numeric")]
    tokenizer = AutoTokenizer.from_pretrained(runs[0] / "model")
    splits = dict(cal=cal, dev=dev, val=read_chats(Path("val.csv")), test=read_chats(Path("test.csv")))
    prepared = {}
    for folder in runs:
        if folder != runs[-1]:
            model = load_b2(folder, device)
        else:
            model = NumericalQA("ai-forever/ruBert-base", 128, numeric_only=True)
            model.load_state_dict(
                torch.load(folder / "model/numqa.pt", map_location="cpu", weights_only=True)
            )
            model.to(device)
        print(folder, model.U.shape, flush=True)
        for name, chats in splits.items():
            dest = path / f"{name}-{folder.name}.npy"
            if name not in prepared:
                examples, contexts = qa_examples(tokenizer, chats, 256)
                starts, strings, indices = layout(examples, contexts)
                packed = json.dumps(strings, ensure_ascii=False).encode()
                np.savez_compressed(
                    path / f"{name}.npz",
                    starts=starts,
                    strings=np.frombuffer(packed, dtype=np.uint8),
                    ids=[c.chat_id for c in chats],
                )
                prepared[name] = (examples, indices, starts)
                del strings
            examples, indices, starts = prepared[name]
            if folder == runs[-1]:
                data = prepare_numeric(tokenizer, chats, examples)
            else:
                data = [({k: x[k] for k in tokenizer.model_input_names}, m) for x, m in examples]
            values = np.full(starts[-1], -np.inf, dtype=np.float32)
            cursor = 0
            for out, meta in predict(model, loader(tokenizer, data, 8), device):
                for scores, (i, cls, *_) in zip(out.scores.float().cpu().numpy(), meta, strict=True):
                    a, b, ids = indices[cursor]
                    np.maximum.at(values, starts[i] + ids, scores[a, b] - scores[cls, cls])
                    cursor += 1
            assert cursor == len(indices) and np.isfinite(values).all()
            np.save(dest, values)
            print(name, len(values), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 3407])
    parser.add_argument("--root", type=Path, default=Path("runs/joint-cache"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    for seed in args.seeds:
        export(args.root, seed, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
