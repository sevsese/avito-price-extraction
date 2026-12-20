"""Dialogue ablations. Same optimizer, validation selection and decoder as B3."""

import random
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from price_qa.bert import (
    BiaffineQA,
    biaffine_loss,
    fit,
    loader,
    macro_f1_with_thresholds,
    qa_examples,
    score_qa_split,
)
from price_qa.common import calibrate, write_score_rows


def paired_collator(collate, tokenizer, args):
    # Add a neutral buyer turn before [SEP]. Retain original span coordinates.
    rng = random.Random(args.seed)
    tails = [
        tokenizer.encode("Покупатель: " + s, add_special_tokens=False)
        for s in (
            "Как с вами связаться?",
            "Приеду после 18 часов.",
            "Спасибо!",
            "Можно завтра в 12 подъехать?",
            "А где забирать?",
            "Фото еще есть?",
        )
    ]

    def paired(items):
        tail = rng.choice(tails)
        eligible = [
            i
            for i, (x, m) in enumerate(items)
            if len(x["input_ids"]) + len(tail) <= args.max_length
            and (m[3] or not m[4])
            and any(t >= 0 for t in m[2])
        ]
        if not eligible:
            return collate(items)
        i = rng.choice(eligible)
        x, m = items[i]
        y = {}
        turn = max(x["message_ids"]) + 1
        for key, values in x.items():
            fill = dict(
                attention_mask=1,
                token_type_ids=1,
                speaker_ids=2,
                turn_ids=min(turn, 31),
                message_ids=turn,
                vertical_ids=x["vertical_ids"][0],
            )
            new = tail if key == "input_ids" else [fill.get(key, 0)] * len(tail)
            y[key] = values[:-1] + new + values[-1:]
        return collate([*items, (y, ("pair", i, len(tail)))])

    return paired


def consistency(scores, meta, tail_len):
    # KL over original legal spans and CLS. Extra neutral spans take probability
    # mass only from the augmented distribution.
    _, cls, turns, *_ = meta
    original = list(turns[:-1])
    aug = original + [max(turns) + 1] * tail_len
    t = torch.tensor(aug, device=scores[0].device)
    idx = torch.arange(len(aug), device=t.device)
    distance = idx[None, :] - idx[:, None]
    mask = (t[:, None] == t[None, :]) & (t[:, None] >= 0) & (distance >= 0) & (distance < 20)
    mask[cls, cls] = True

    def logits(row, n):
        return row[:n, :n].float()[mask[:n, :n]]

    p = logits(scores[0], len(original)).detach().softmax(0)
    q = logits(scores[1], len(aug)).log_softmax(0)
    return F.kl_div(q[: len(p)], p, reduction="sum")


def objective(out, meta):
    aux = getattr(out, "aux", 0.0)
    if meta[-1][0] == "pair":
        _, i, n = meta[-1]
        aux = aux + 0.3 * consistency((out.scores[i], out.scores[-1]), meta[i], n)
        meta = meta[:-1]
    return biaffine_loss(out, meta, 20) + aux


def train_dialogue(args, train, dev, cal, val, test):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    exp = args.experiment
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    model = build(args).to(device)
    examples, _ = qa_examples(tok, train, args.max_length, training=True)
    full = getattr(args, "full_train", False)
    aligned = len({meta[0] for _, meta in examples})
    print("Aligned chats", aligned, "of", len(train), "windows", len(examples), flush=True)
    if exp in ("D4", "D5"):
        prepare(tok, train, examples)
    batches = loader(tok, examples, args.batch_size, shuffle=True)
    if getattr(args, "neutral", exp in ("D2", "D5")):
        batches.collate_fn = paired_collator(batches.collate_fn, tok, args)

    def score(split):
        return score_qa_split(
            model,
            tok,
            split,
            args,
            device,
            is_biaffine=True,
            prepare_examples=prepare if exp in ("D4", "D5") else None,
        )

    states = []

    def save(epoch):
        if not full:
            states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print("Completed epoch", epoch, flush=True)

    history = fit(model, batches, args, device, objective, save)
    with (args.output / "train_log.csv").open("w") as f:
        f.write("step,epoch,train_loss\n")
        for step, epoch, loss in history:
            f.write(f"{step},{epoch},{loss:.6f}\n")
    dev_scores = []
    for state in states:
        model.load_state_dict(state)
        thresholds = calibrate(cal, score(cal)[0])
        dev_scores.append(macro_f1_with_thresholds(dev, score(dev)[0], thresholds))
        print("dev", dev_scores[-1], flush=True)
    best = args.epochs - 1 if full else dev_scores.index(max(dev_scores))
    if not full:
        model.load_state_dict(states[best])
    states.clear()
    path = args.output / "model"
    tok.save_pretrained(path)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            checkpoint=args.checkpoint,
            experiment=exp,
            dim=128,
            kind="dialogue",
        ),
        path / "mtqa.pt",
    )
    predictions = []
    splits = [("val", val), ("test", test)] if full else [("cal", cal), ("val", val), ("test", test)]
    for name, split in splits:
        guesses, rows = score(split)
        write_score_rows(args.output / f"cand_scores_{name}.csv", rows)
        predictions.append(guesses)
    if full:
        predictions.insert(0, predictions[0])
    return predictions, dict(
        train_windows=len(examples), aligned_chats=aligned, selected_epoch=best + 1, dev_scores=dev_scores
    )


def build(args):
    if args.experiment in ("B3", "D1", "D2"):
        return BiaffineQA(args.checkpoint, 128)
    return HistoryQA(args.checkpoint, args.experiment, state_loss=getattr(args, "state", True))


def prepare(tok, chats, examples):
    """Weak action labels are used only in the training loss."""
    import re

    from price_qa.candidates import spans

    cache = {}
    for x, meta in examples:
        i = meta[0]
        if i not in cache:
            values, labels = [], []
            for msg in chats[i].messages:
                s = msg["text"].lower()
                value = max((a[2] for a in spans(s)), default=0.0) if not msg["side"] else 0.0
                # 0 unknown, 1 add, 2 replace, 3 retract, 4 ignore, 5 keep
                if msg["side"]:
                    label = 5
                elif re.search("передумал|отменяю предложение|больше не дам за", s):
                    label = 3
                elif not value:
                    label = 5
                elif re.search("ошибся|ошиблась|опечатка|имел в виду", s):
                    label = 2
                elif re.search(
                    "скиньте|скинете|на доставку|доставка|не готов|брать не буду|у соседей|у другого", s
                ):
                    label = 4
                elif re.search("заберу|предлож|могу дать|возьму|отдадите за|готов забрать", s):
                    label = 1
                else:
                    label = 0
                values.append(min(value, 1e12))
                labels.append(label)
            cache[i] = (values, labels)
        values, labels = cache[i]
        x["amount"] = [float(values[j]) if j >= 0 else 0.0 for j in x["message_ids"]]
        x["action"] = [labels[j] if j >= 0 else 0 for j in x["message_ids"]]
        # Counterfactuals have a known initial offer and a known final winner.
        # 1 = inactive/nonwinner, 2 = winner. Zero excludes real unlabelled rows.
        if len(meta) == 6 and chats[i].chat_id.startswith("cf-"):
            chat = chats[i]
            gold_value = 0 if chat.target == "NONE" else int(chat.target.split()[0])
            x["winner"] = [
                1 + int(values[j] == gold_value) if j >= 0 and values[j] > 0 else 0 for j in x["message_ids"]
            ]
        else:
            x["winner"] = [0] * len(x["message_ids"])
    return examples


class HistoryQA(BiaffineQA):
    """Message-level causal adapter over contextual window representations."""

    def __init__(self, checkpoint, exp, state_loss=True):
        super().__init__(checkpoint, 128)
        self.state_loss = state_loss
        self.temporal = exp in ("D3", "D5")
        self.memory = exp in ("D4", "D5")
        h = self.bert.config.hidden_size
        self.project = nn.Linear(h, 256)
        self.role = nn.Embedding(3, 256)
        self.position = nn.Embedding(64, 256)
        if self.temporal:
            layer = nn.TransformerEncoderLayer(256, 4, 512, batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.residual = nn.Linear(256, h, bias=False)
            nn.init.zeros_(self.residual.weight)
        if self.memory:
            self.actions = nn.Linear(256, 5)
            self.reference = nn.Linear(256, 128)
            self.keys = nn.Linear(256, 128)
            self.strength = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        input_ids,
        attention_mask,
        message_ids,
        speaker_ids,
        amount=None,
        action=None,
        winner=None,
        token_type_ids=None,
        **kw,
    ):
        h = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).last_hidden_state
        # Rebase overflow windows. Padding has speaker 0.
        ids = message_ids.masked_fill(speaker_ids == 0, 100000)
        ids = (ids - ids.amin(1, keepdim=True)).clamp(0, 63)
        slots = torch.arange(64, device=h.device)
        pool = ((ids[:, None, :] == slots[None, :, None]) & (speaker_ids[:, None, :] > 0)).float()
        used = pool.any(-1)
        pool = pool / pool.sum(-1, keepdim=True).clamp_min(1)

        def gather(x):
            return x.gather(1, ids.unsqueeze(-1).expand(-1, -1, x.size(-1))) * (speaker_ids > 0).unsqueeze(-1)

        def mean(x):
            return (pool @ x.float().unsqueeze(-1)).squeeze(-1)

        roles = mean(speaker_ids).round().long()
        z = self.project(pool @ h) + self.role(roles) + self.position(slots)
        future = slots[None, :] > slots[:, None]
        if self.temporal:
            z = self.encoder(z, mask=future, src_key_padding_mask=(~used & (slots != 0)))
            h = h + self.residual(gather(z))
        scores = self._score_from(h)
        if not self.memory:
            return SimpleNamespace(scores=scores)
        with torch.autocast(h.device.type, enabled=False):
            z = z.float()
            amounts = mean(amount)
            valid = (amounts > 0) & (roles == 2)
            logits = self.actions(z)
            add, replace, retract, ignore, keep = logits.softmax(-1).unbind(-1)
            # Each row may revoke one earlier offer. Product of retention
            # probabilities implements successive soft deletions.
            allowed = future.T[None] & valid[:, None, :]
            refs = (self.reference(z) @ self.keys(z).transpose(1, 2)) / 128**0.5
            refs = refs.masked_fill(~allowed, -1e4).softmax(-1) * allowed
            delete = (replace * valid + retract * (roles == 2)).unsqueeze(-1) * refs
            live = (add + replace) * valid * (1 - delete).prod(1)
            larger = amounts[:, None, :] > amounts[:, :, None]
            best = live * (1 - larger * live[:, None, :]).prod(-1)
            bias = gather((best - 0.2 * valid).unsqueeze(-1))
            scores = scores.float() + self.strength * bias
            out = SimpleNamespace(scores=scores)
            if self.training:
                target = mean(action).round().long()
                loss = F.cross_entropy(logits.transpose(1, 2), target - 1, ignore_index=-1, reduction="none")
                out.aux = 0.1 * loss.sum() / (target > 0).sum().clamp_min(1)
                if self.temporal and self.state_loss:
                    gold = mean(winner).round()
                    known = gold > 0
                    state = F.binary_cross_entropy(
                        best.clamp(1e-6, 1 - 1e-6), (gold == 2).float(), reduction="none"
                    )
                    out.aux = out.aux + 0.15 * (state * known).sum() / known.sum().clamp_min(1)
            return out
