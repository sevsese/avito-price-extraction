"""Точка входа для обучения и оценки моделей извлечения цены."""

import argparse
import json
from pathlib import Path

from price_qa.common import finish, read_chats, split_train


def main():
    parser = argparse.ArgumentParser(description="Extract the buyer's maximum offer from Avito chats.")
    parser.add_argument("model", choices=["catboost", "bert-qa", "bert-cross", "bert-pointer", "bert-numqa"])
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--checkpoint", default="ai-forever/ruBert-base")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-answer-tokens", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training, load the saved model from --output and only score splits.",
    )
    parser.add_argument(
        "--answer-head",
        action="store_true",
        help="BERT QA: дополнительная голова наличия ответа (multi-task обучение).",
    )
    parser.add_argument(
        "--lambda-answer", type=float, help="Вес BCE-лосса головы наличия ответа (NumQA 0.5, остальные 0.3)."
    )
    parser.add_argument("--lambda-rank", type=float, default=0.5, help="NumQA: вес hard negative loss.")
    parser.add_argument(
        "--numeric-only",
        action="store_true",
        help="bert-numqa: только Numerical Encoder поверх Biaffine с исходным span loss.",
    )
    parser.add_argument("--rank-margin", type=float, default=1.0, help="NumQA: отступ между логитами.")
    parser.add_argument(
        "--split-seed", type=int, help="NumQA: фиксированное разбиение train (по умолчанию как у B3)."
    )
    parser.add_argument(
        "--span-mode",
        choices=["standard", "biaffine"],
        default="standard",
        help="BERT QA: standard — независимые головы start/end; biaffine — совместная матрица пар (Joint Span).",
    )
    parser.add_argument(
        "--biaffine-dim", type=int, default=128, help="Размерность проекций Biaffine (B2: 64, B3/B4: 128)."
    )
    parser.add_argument(
        "--length-emb", action="store_true", help="B4: добавить обучаемый эмбеддинг длины ответа."
    )
    parser.add_argument(
        "--global-dialog",
        action="store_true",
        help="Фаза F: одна функция потерь на диалог с глобальной нормировкой по всем окнам.",
    )
    parser.add_argument(
        "--dialog-aware",
        action="store_true",
        help="Фаза D: Dialogue-Aware embeddings (speaker) поверх Biaffine.",
    )
    parser.add_argument("--turn-emb", action="store_true", help="Фаза D: + эмбеддинг номера реплики.")
    parser.add_argument("--vertical-emb", action="store_true", help="Фаза D: + эмбеддинг вертикали.")
    args = parser.parse_args()
    if args.numeric_only and args.model != "bert-numqa":
        parser.error("--numeric-only is for bert-numqa")
    if args.output is None:
        args.output = Path("runs") / ("bert-numeric" if args.numeric_only else args.model)
    if args.lambda_answer is None:
        args.lambda_answer = 0.5 if args.model == "bert-numqa" else 0.3
    if args.split_seed is not None and args.model != "bert-numqa":
        parser.error("--split-seed is for bert-numqa")
    if args.model == "catboost":
        from price_qa.baseline import run_catboost as run
    elif args.model == "bert-pointer":
        from price_qa.token_pointer import run_pointer as run
    elif args.model == "bert-numqa":
        from price_qa.numqa import CONFIG_KEYS
        from price_qa.numqa import run_numqa as run

        if args.eval_only:
            config = json.loads((args.output / "model" / "config_numqa.json").read_text(encoding="utf-8"))
            vars(args).update({key: config[key] for key in CONFIG_KEYS})
            args.numeric_only = config.get("numeric_only", False)
        if args.numeric_only:
            if args.answer_head:
                parser.error("--numeric-only excludes --answer-head")
            args.lambda_answer = args.lambda_rank = args.rank_margin = 0.0
        if args.split_seed is None:
            args.split_seed = args.seed
        if args.global_dialog or args.dialog_aware or args.length_emb or args.turn_emb or args.vertical_emb:
            parser.error("NumQA uses its own window-level biaffine decoder.")
        if min(args.lambda_answer, args.lambda_rank, args.rank_margin) < 0:
            parser.error("NumQA loss weights and margin must be non-negative")
    else:
        from price_qa.bert import run_bert as run

    split_seed = 42 if args.model == "bert-pointer" else args.seed
    if args.model == "bert-numqa":
        split_seed = args.split_seed
    train, dev, calibration = split_train(read_chats(args.data / "train.csv"), split_seed)
    val = read_chats(args.data / "val.csv")
    test = read_chats(args.data / "test.csv")
    print(
        f"Train: {len(train)}, dev: {len(dev)}, calibration: {len(calibration)}, "
        f"val: {len(val)}, test: {len(test)}",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    guesses, extra = run(args, train, dev, calibration, val, test)
    finish(args.output, calibration, val, test, *guesses, **extra)


if __name__ == "__main__":
    main()
