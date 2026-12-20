"""Запуск B3 и D1–D5. Флаг --full-train включает финальную калибровку по val."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from price_qa.common import finish, read_chats, split_train
from price_qa.dialogue_data import counterfactuals


def run(exp, seed, full_train=False):
    out = Path("runs/full_train" if full_train else "runs/dst") / f"{exp}-s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        print("Already complete", out)
        return
    args = SimpleNamespace(
        model="bert-qa",
        checkpoint="ai-forever/ruBert-base",
        seed=seed,
        output=out,
        device="cuda",
        threads=6,
        epochs=2,
        batch_size=8,
        max_length=256,
        max_answer_tokens=20,
        learning_rate=2e-5,
        eval_only=False,
        span_mode="biaffine",
        biaffine_dim=128,
        dialog_aware=False,
        length_emb=False,
        global_dialog=False,
        turn_emb=False,
        vertical_emb=False,
        answer_head=False,
        experiment=exp,
        full_train=full_train,
    )
    train = read_chats(Path("train.csv"))
    val, test = (read_chats(Path(s + ".csv")) for s in ("val", "test"))
    if full_train:
        dev, cal = [], val
    else:
        train, dev, cal = split_train(train, seed)
    real_count = len(train)
    if exp in ("D1", "D5"):
        train = list(train) + counterfactuals(seed)
    print(exp, seed, len(train), len(dev), len(cal), flush=True)
    from price_qa.bert import run_bert

    if full_train or exp not in ("B3", "D1"):
        from price_qa.dialogue_model import train_dialogue

        run_bert = train_dialogue
    guesses, extra = run_bert(args, train, dev, cal, val, test)
    finish(
        out,
        cal,
        val,
        test,
        *guesses,
        experiment=exp,
        seed=seed,
        real_chats=real_count,
        synthetic_chats=len(train) - real_count,
        calibration_source="val.csv" if full_train else "train split",
        **extra,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp", choices=["B3", "D1", "D2", "D3", "D4", "D5"])
    parser.add_argument(
        "--full-train", action="store_true", help="Train two epochs on train.csv and calibrate on val.csv"
    )
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    run(args.exp, args.seed, args.full_train)
