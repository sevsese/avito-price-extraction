"""End-to-end Biaffine QA с признаками чисел, наличием ответа и hard negatives."""

import csv
import json
import math
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from price_qa.bert import (
    BiaffineQA,
    biaffine_loss,
    buyer_intervals,
    fit,
    loader,
    macro_f1_with_thresholds,
    qa_examples,
    score_qa_split,
)
from price_qa.candidates import extract
from price_qa.common import calibrate, write_score_rows

FEATURES = 16
CONFIG_KEYS = (
    "checkpoint",
    "seed",
    "split_seed",
    "epochs",
    "batch_size",
    "learning_rate",
    "max_length",
    "max_answer_tokens",
    "biaffine_dim",
    "lambda_answer",
    "lambda_rank",
    "rank_margin",
)


def numeric_mentions(chat):
    """Признаки по всему диалогу, включая упоминания вне текущего окна."""
    offsets = {
        i: start
        for i, (start, _) in zip(
            (i for i, msg in enumerate(chat.messages) if not msg["side"] and msg["text"]),
            buyer_intervals(chat),
            strict=True,
        )
    }
    candidates = [c for c in extract(chat) if math.isfinite(c.value)]
    # Варианты «15», «15к», «15к руб.» с одним началом — одно упоминание.
    full = {}
    for c in candidates:
        start = offsets[c.turn] + c.start
        if start not in full or c.end > full[start].end:
            full[start] = c
    if not full:
        return []
    positions = sorted(full)
    order = {start: i for i, start in enumerate(positions)}
    values = sorted({c.value for c in full.values()}, reverse=True)
    rank = {v: i for i, v in enumerate(values)}
    mentions = []
    for c in candidates:
        start = offsets[c.turn] + c.start
        j = order[start]
        value = full[start].value
        previous = full[positions[j - 1]].value if j else value
        features = [
            min(math.log1p(c.value) / 16, 2),
            min(math.log1p(value) / 16, 2),
            rank[value] / max(1, len(values) - 1),
            value == values[0],
            value / max(1, values[0]),
            j / max(1, len(positions) - 1),
            j == len(positions) - 1,
            min(len(positions), 10) / 10,
            value > previous,
            value < previous,
            (value - previous) / max(1, value, previous),
            c.scaled,
            c.currency,
            c.period,
            c.is_range,
            c.end == full[start].end,
        ]
        mentions.append((start, offsets[c.turn] + c.end, features))
    return mentions


def prepare_numeric(tokenizer, chats, examples):
    mentions = [numeric_mentions(c) for c in chats]
    windows = []
    for inputs, meta in examples:
        i, cls, turns = meta[:3]
        if cls != 0:
            raise ValueError("NumQA expects CLS at token 0")
        offsets = meta[-1]
        starts = {s: k for k, (s, _) in enumerate(offsets) if turns[k] >= 0}
        ends = {e: k for k, (_, e) in enumerate(offsets) if turns[k] >= 0}
        rows = [
            [starts[s], ends[e], *f]
            for s, e, f in mentions[i]
            if s in starts and e in ends and turns[starts[s]] == turns[ends[e]]
        ]
        item = {key: inputs[key] for key in tokenizer.model_input_names}
        item["numeric"] = torch.tensor(rows, dtype=torch.float32).reshape(-1, FEATURES + 2)
        item["buyer_turns"] = [t + 1 for t in turns]
        windows.append((item, meta))
    return windows


class NumericalQA(BiaffineQA):
    def __init__(self, checkpoint, dim=128, numeric_only=False):
        super().__init__(checkpoint, dim)
        hidden = self.bert.config.hidden_size
        self.numbers = nn.Sequential(
            nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64)
        )
        self.context = nn.Linear(2 * hidden, 64)
        self.bonus = nn.Linear(64, 1)
        self.presence = None if numeric_only else nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, numeric, buyer_turns, **inputs):
        h = self.bert(**inputs).last_hidden_state
        scores = self._score_from(h).float()
        a, b = numeric[:, :, :2].long().unbind(-1)
        batch = torch.arange(h.size(0), device=h.device)[:, None]
        ctx = self.context(torch.cat([h[batch, a], h[batch, b]], dim=-1))
        num = self.numbers(numeric[:, :, 2:])
        delta = self.bonus(torch.tanh(ctx + num)).squeeze(-1).float()
        # Padding (0, 0) не меняет логит NONE. Спаны вне парсера остаются доступны.
        scores = (
            scores.flatten(1).scatter_add(1, a * h.size(1) + b, delta.masked_fill(a == 0, 0)).view_as(scores)
        )
        if self.presence is None:
            return SimpleNamespace(scores=scores)
        presence = self.presence(h[:, 0]).squeeze(-1).float()
        # Единственная добавка к марже при обучении, декодировании и экспорте.
        scores[:, 0, 0] = scores[:, 0, 0] - presence
        return SimpleNamespace(scores=scores, presence_logits=presence, turns=buyer_turns)


def numqa_loss(output, metadata, max_answer_tokens=20, lambda_answer=0.5, lambda_rank=0.5, margin=1.0):
    """Joint span NLL + BCE + hinge для сильнейшего неверного фрагмента покупателя."""
    scores, turns = output.scores.float(), output.turns
    pos = torch.arange(scores.size(1), device=scores.device)
    distance = pos[None, :] - pos[:, None]
    allowed = (
        (turns[:, :, None] == turns[:, None, :])
        & (turns[:, :, None] > 0)
        & (distance >= 0)
        & (distance < max_answer_tokens)
    )
    allowed[:, 0, 0] = True
    gold = torch.zeros_like(allowed)
    pairs = [
        (row, a, b) for row, meta in enumerate(metadata) for a, b in meta[3] if b - a < max_answer_tokens
    ]
    if pairs:
        row, a, b = torch.tensor(pairs, device=scores.device).unbind(1)
        gold[row, a, b] = True
    positive = torch.tensor([m[4] for m in metadata], device=scores.device, dtype=torch.bool)
    supervised = ~positive | gold.flatten(1).any(1)
    # Окна положительных чатов без эталона пропускаем, включая BCE.
    # Конечная заглушка для них предотвращает logsumexp(-inf) в backward.
    gold[:, 0, 0] = ~positive | ~supervised
    valid_scores = scores.masked_fill(~allowed, -torch.inf).flatten(1)
    gold_scores = scores.masked_fill(~gold, -torch.inf).flatten(1)
    nll = valid_scores.logsumexp(1) - gold_scores.logsumexp(1)
    bce = F.binary_cross_entropy_with_logits(output.presence_logits, positive.float(), reduction="none")
    # Все совпадающие с эталоном вхождения и CLS исключаются из конкурентов.
    negative = allowed & ~gold
    negative[:, 0, 0] = False
    hard = scores.masked_fill(~negative, -torch.inf).flatten(1).amax(1)
    rank = F.relu(margin + hard - gold_scores.amax(1)) * positive
    loss = nll + lambda_answer * bce + lambda_rank * rank
    return (loss * supervised).sum() / supervised.sum().clamp_min(1)


def run_numqa(args, train, dev, calibration, val, test):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dir = args.output / "model"
    weights = model_dir / "numqa.pt"
    log = model_dir / "training.json"
    tokenizer = AutoTokenizer.from_pretrained(model_dir if args.eval_only else args.checkpoint, use_fast=True)
    model = NumericalQA(args.checkpoint, args.biaffine_dim, args.numeric_only).to(device)

    def score(split):
        return score_qa_split(
            model, tokenizer, split, args, device, is_biaffine=True, prepare_examples=prepare_numeric
        )

    if not args.eval_only:
        model_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(model_dir)
        config = {k: getattr(args, k) for k in CONFIG_KEYS}
        config["numeric_only"] = args.numeric_only
        (model_dir / "config_numqa.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        examples, _ = qa_examples(tokenizer, train, args.max_length, training=True)
        windows = prepare_numeric(tokenizer, train, examples)
        del examples
        supervised = sum(not m[4] or any(b - a < args.max_answer_tokens for a, b in m[3]) for _, m in windows)
        extra = dict(
            **config,
            train_windows=len(windows),
            supervised_windows=supervised,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            dev_f1=[],
        )
        print(extra, flush=True)
        batches = loader(tokenizer, windows, args.batch_size, shuffle=True)

        def select_epoch(epoch):
            thresholds = calibrate(calibration, score(calibration)[0])
            f1 = macro_f1_with_thresholds(dev, score(dev)[0], thresholds)
            print(f"Epoch {epoch}: dev macro-F1={f1:.6f}", flush=True)
            if not extra["dev_f1"] or f1 > max(extra["dev_f1"]):
                extra["selected_epoch"] = epoch
                tmp = weights.with_suffix(".tmp")
                torch.save(model.state_dict(), tmp)
                tmp.replace(weights)
            extra["dev_f1"].append(f1)
            log.write_text(json.dumps(extra, indent=2), encoding="utf-8")
            model.train()

        if args.numeric_only:
            loss = partial(biaffine_loss, max_answer_tokens=args.max_answer_tokens)
        else:
            loss = partial(
                numqa_loss,
                max_answer_tokens=args.max_answer_tokens,
                lambda_answer=args.lambda_answer,
                lambda_rank=args.lambda_rank,
                margin=args.rank_margin,
            )
        history = fit(model, batches, args, device, loss, select_epoch)
        with (args.output / "train_log.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "epoch", "train_loss"])
            writer.writerows(history)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    guesses = []
    for name, split in [("cal", calibration), ("val", val), ("test", test)]:
        guess, rows = score(split)
        guesses.append(guess)
        write_score_rows(args.output / f"cand_scores_{name}.csv", rows)
    return guesses, json.loads(log.read_text(encoding="utf-8"))
