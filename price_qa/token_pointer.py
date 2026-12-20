"""End-to-end ruBERT: наличие ответа, реплика покупателя, начало и конец цены."""

import csv
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from price_qa.bert import fit, loader, macro_f1_with_thresholds, qa_examples, score_qa_split
from price_qa.common import calibrate, write_score_rows


class TokenPointerQA(nn.Module):
    def __init__(self, encoder, max_answer_tokens=20, dim=128):
        super().__init__()
        self.encoder = encoder
        self.max_answer_tokens = max_answer_tokens
        hidden = encoder.config.hidden_size
        self.answer = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))
        self.project = nn.Sequential(nn.Linear(hidden, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.1))
        self.message_key = nn.Linear(dim, dim)
        self.message_query = nn.Linear(dim, dim)
        self.message_score = nn.Linear(dim, 1)
        self.start_key = nn.Linear(dim, dim)
        self.start_query = nn.Linear(dim, dim)
        self.start_score = nn.Linear(dim, 1)
        self.update = nn.GRUCell(dim, dim)
        self.end_key = nn.Linear(dim, dim)
        self.end_score = nn.Linear(dim, 1)

    def forward(self, buyer_turns, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state
        answer = self.answer(hidden[:, 0]).squeeze(-1).float()
        x = self.project(hidden)
        valid = buyer_turns > 0
        same = buyer_turns[:, :, None] == buyer_turns[:, None, :]
        length = same.sum(-1, keepdim=True)
        # Параллельно рассматриваем каждую реплику. Её вектор повторяется у
        # всех её токенов, поэтому в знаменателе делим массу на длину реплики.
        message = (same.float() / length) @ x
        message_logits = (
            self.message_score(torch.tanh(self.message_key(message) + self.message_query(x[:, :1])))
            .squeeze(-1)
            .float()
        )
        normalizer = (message_logits - length.squeeze(-1).log()).masked_fill(~valid, -1e4)
        log_message = message_logits - normalizer.logsumexp(1, keepdim=True)

        start_logits = (
            self.start_score(torch.tanh(self.start_key(x) + self.start_query(message))).squeeze(-1).float()
        )
        within_message = start_logits[:, None, :].masked_fill(~same, -1e4)
        log_start = start_logits - within_message.logsumexp(-1)

        # Состояние декодера зависит от выбранного начала и его реплики.
        # Вычисляем условное распределение конца для каждого возможного начала.
        query = self.update(x.flatten(0, 1), message.flatten(0, 1)).view_as(x)
        end_logits = query @ self.end_key(x).transpose(1, 2) / x.size(-1) ** 0.5
        end_logits = end_logits + self.end_score(x).transpose(1, 2)
        pos = torch.arange(x.size(1), device=x.device)
        distance = pos[None, :] - pos[:, None]
        allowed = same & valid[:, :, None] & (distance >= 0) & (distance < self.max_answer_tokens)
        log_end = end_logits.float().masked_fill(~allowed, -1e4).log_softmax(-1)
        spans = ((log_message + log_start).unsqueeze(-1) + log_end).masked_fill(~allowed, -torch.inf)
        # Декодер проекта вычитает S[CLS,CLS]. Получаем log P(фрагмент)/P(NONE).
        scores = spans.clone()
        scores[:, 0, 0] = -answer
        # Маржа уже включает голову наличия ответа. Для экспорта разность с NONE
        # должна использоваться ровно один раз, в том числе в ансамбле.
        return SimpleNamespace(scores=scores, presence_logits=answer)


def pointer_loss(output, metadata):
    """BCE наличия ответа плюс NLL всех совпадающих путей на положительных окнах."""
    targets, rows, starts, ends = [], [], [], []
    for row, (_, _, _, pairs, has_answer, *_) in enumerate(metadata):
        targets.append(float(has_answer))
        if pairs:
            rows.append(row)
            starts.append([a for a, _ in pairs])
            ends.append([b for _, b in pairs])
    answer = output.presence_logits
    bce = F.binary_cross_entropy_with_logits(answer, answer.new_tensor(targets), reduction="sum")
    if not rows:
        return bce / len(targets)
    width = max(map(len, starts))
    mask = (
        torch.arange(width, device=answer.device)
        < torch.tensor([len(s) for s in starts], device=answer.device)[:, None]
    )

    def padded(indices):
        return torch.tensor([seq + [0] * (width - len(seq)) for seq in indices], device=answer.device)

    batch = torch.tensor(rows, device=answer.device)[:, None]
    gold = output.scores[batch, padded(starts), padded(ends)]
    log_mass = gold.masked_fill(~mask, -torch.inf).logsumexp(-1)
    return (bce - log_mass.sum()) / len(targets)


def training_windows(examples, max_answer_tokens):
    # Как у B2, окна положительных чатов без доступного эталона исключены из loss.
    for inputs, (i, cls, turns, pairs, has_answer, offsets) in examples:
        valid = [(a, b) for a, b in pairs if b - a < max_answer_tokens]
        if valid or not has_answer:
            yield inputs, (i, cls, turns, valid, has_answer, offsets)


def run_pointer(args, train, dev, calibration, val, test):
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(args.threads)
    model_dir = args.output / "model"
    weights = model_dir / "pointer.pt"
    tokenizer = AutoTokenizer.from_pretrained(model_dir if args.eval_only else args.checkpoint, use_fast=True)
    if tokenizer.cls_token_id != tokenizer("Цена?", "100 рублей")["input_ids"][0]:
        raise ValueError("The pointer requires a BERT tokenizer with CLS at position 0")

    def score(chats):
        return score_qa_split(model, tokenizer, chats, args, device, is_biaffine=True, buyer_turns=True)

    if args.eval_only:
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        args.checkpoint = saved["checkpoint"]
        args.max_length = saved["max_length"]
        args.max_answer_tokens = saved["max_answer_tokens"]
        extra = saved["metrics"]
    model = TokenPointerQA(AutoModel.from_pretrained(args.checkpoint), args.max_answer_tokens)
    model.to(device)
    if not args.eval_only:
        model_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(model_dir)
        examples, _ = qa_examples(tokenizer, train, args.max_length, training=True)
        windows = list(training_windows(examples, args.max_answer_tokens))
        extra = dict(
            train_windows=len(examples),
            supervised_windows=len(windows),
            seed=args.seed,
            split_seed=42,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            dev_f1=[],
        )
        print(extra, flush=True)
        batches = loader(tokenizer, windows, args.batch_size, shuffle=True, buyer_turns=True)

        def select_epoch(epoch):
            thresholds = calibrate(calibration, score(calibration)[0])
            f1 = macro_f1_with_thresholds(dev, score(dev)[0], thresholds)
            print(f"Epoch {epoch}: dev macro-F1={f1:.6f}", flush=True)
            if not extra["dev_f1"] or f1 > max(extra["dev_f1"]):
                extra["selected_epoch"] = epoch
                tmp = weights.with_suffix(".tmp")
                torch.save(
                    dict(
                        state=model.state_dict(),
                        checkpoint=args.checkpoint,
                        max_length=args.max_length,
                        max_answer_tokens=args.max_answer_tokens,
                        metrics={**extra, "dev_f1": [*extra["dev_f1"], f1]},
                    ),
                    tmp,
                )
                tmp.replace(weights)
            extra["dev_f1"].append(f1)
            model.train()

        history = fit(model, batches, args, device, pointer_loss, select_epoch)
        with (args.output / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "epoch", "train_loss"])
            writer.writerows(history)
        saved = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"])
    del saved
    guesses = []
    for name, split in [("cal", calibration), ("val", val), ("test", test)]:
        guess, rows = score(split)
        guesses.append(guess)
        write_score_rows(args.output / f"cand_scores_{name}.csv", rows)
    return guesses, extra
