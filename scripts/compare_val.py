"""Сравнение двух val_predictions.csv: какие ошибки исправлены, какие внесены."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from price_qa.common import read_chats


def load(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return {row["chat_id"]: row["target"] for row in csv.DictReader(file)}


def main():
    parser = argparse.ArgumentParser(description="Compare two val_predictions.csv files against gold.")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--data", type=Path, default=Path("val.csv"))
    args = parser.parse_args()

    chats = read_chats(args.data)
    a, b = load(args.first), load(args.second)
    stats = defaultdict(Counter)
    flips = defaultdict(list)
    for chat in chats:
        gold, pa, pb = chat.target, a[chat.chat_id], b[chat.chat_id]
        oka, okb = pa == gold, pb == gold
        key = (
            chat.vertical,
            "fixed"
            if (not oka and okb)
            else "broken"
            if (oka and not okb)
            else "both_ok"
            if okb
            else "both_bad",
        )
        stats[chat.vertical][key[1]] += 1
        if oka != okb and len(flips[key]) < 5:
            flips[key].append((gold, pa, pb))

    for vertical in sorted(stats):
        print(vertical, dict(stats[vertical]))
    for (vertical, kind), rows in sorted(flips.items()):
        print(f"--- {vertical} {kind}")
        for gold, pa, pb in rows:
            print(f"  gold={gold!r}  first={pa!r}  second={pb!r}")


if __name__ == "__main__":
    main()
