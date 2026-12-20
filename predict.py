"""Применение обученной B3, D1 или D5 без чтения train.csv и val.csv."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from price_qa.bert import score_qa_split
from price_qa.common import NONE, read_chats
from price_qa.dialogue_model import build, prepare


def load_model(run, device):
    saved = torch.load(run / "model/mtqa.pt", map_location="cpu", weights_only=True)
    args = SimpleNamespace(
        experiment=saved.get("experiment", "B3"),
        checkpoint=saved["checkpoint"],
        batch_size=8,
        max_length=256,
        max_answer_tokens=20,
    )
    model = build(args)
    model.load_state_dict(saved["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(run / "model")
    return model.to(device).eval(), tokenizer, args


def score(bundle, chats, device):
    model, tokenizer, args = bundle
    preprocess = prepare if args.experiment in ("D4", "D5") else None
    guesses, _ = score_qa_split(
        model, tokenizer, chats, args, device, is_biaffine=True, prepare_examples=preprocess
    )
    return guesses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Каталог с metrics.json и model/")
    parser.add_argument("--input", type=Path, default=Path("test.csv"))
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Выберите отдельный файл для результата.")
    thresholds = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))["thresholds"]
    chats = read_chats(args.input)
    missing = {c.vertical for c in chats} - thresholds.keys()
    if missing:
        parser.error(f"Нет порогов для категорий {sorted(missing)}")
    device = torch.device(args.device)
    guesses = score(load_model(args.run, device), chats, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        for chat, (answer, margin, _) in zip(chats, guesses, strict=True):
            threshold = thresholds[chat.vertical]
            writer.writerow([chat.chat_id, answer if threshold is not None and margin >= threshold else NONE])


if __name__ == "__main__":
    main()
