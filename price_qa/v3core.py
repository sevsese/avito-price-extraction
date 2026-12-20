"""Ядро плана V3: экспорт кандидатов B2, диагностика A1, OOF-кеши, головы R1/R4/P2,
иерархическая ветка H2. Без regex-генератора, catboost, legacy cross и LLM."""

import hashlib
import json
import random
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from price_qa.bert import BiaffineQA, loader, qa_examples
from price_qa.common import NONE, calibrate

V = 5  # число векторов на кандидата
VECTORS = ("start", "end", "span_mean", "message_mean", "cls")
BASE_DIR = Path("runs/v3")


# ---------------------------------------------------------------- модели B2


def load_b2(run_dir, device):
    saved = torch.load(Path(run_dir) / "model" / "mtqa.pt", weights_only=False)
    model = BiaffineQA(saved["checkpoint"], saved.get("dim", 64), saved.get("length_emb", False))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


# ---------------------------------------------------------------- экспорт A1


def message_index(chats):
    """Для каждого чата — интервалы всех сообщений [(start, end, message_id)]."""
    index = []
    for chat in chats:
        intervals, offset = [], 0
        for msg_id, message in enumerate(chat.messages):
            prefix = "Продавец: " if message["side"] else "Покупатель: "
            start = offset + len(prefix)
            end = start + len(message["text"])
            intervals.append((start, end, msg_id))
            offset = end + 1
        index.append(intervals)
    return index


def export_candidates(model, tokenizer, chats, args, device, top_k=20, max_span_tokens=20, tag=""):
    """Экспорт A1: до top_k уникальных строк на чат с маржой и пятью векторами.

    Дедупликация: физический ключ (message_id, char_start, char_end) — максимум маржи,
    tie: ранняя реплика, меньший offset, меньшее окно; затем по тексту — самое уверенное
    вхождение. NONE хранится отдельно (базовый score NONE = 0)."""
    examples, contexts = qa_examples(tokenizer, chats, args.max_length)
    msg_index = message_index(chats)
    per_chat = [[] for _ in chats]
    windows = [0] * len(chats)
    start_time = time.time()
    total_batches = len(examples) // args.batch_size + 1
    with torch.inference_mode():
        for batch_idx, (inputs, metadata) in enumerate(loader(tokenizer, examples, args.batch_size)):
            inputs = inputs.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                output = model(**inputs, return_hidden=True)
            scores = output.scores.float()
            hidden = output.hidden
            for row, (i, cls, turns, offsets) in enumerate(metadata):
                windows[i] += 1
                keep = [t for t, turn in enumerate(turns) if turn >= 0]
                if not keep:
                    continue
                keep.append(cls)
                orig = np.asarray(keep)
                turn_arr = np.asarray([turns[t] if t != cls else -2 for t in keep])
                ia, ib = orig[:, None], orig[None, :]
                sel = (
                    (turn_arr[:, None] == turn_arr[None, :])
                    & (turn_arr[:, None] >= 0)
                    & (ib >= ia)
                    & (ia != cls)
                    & (ib != cls)
                    & ((ib - ia) < max_span_tokens)
                )
                sub = scores[row][np.ix_(keep, keep)]
                margins = (sub - sub[-1, -1]).cpu().numpy()
                take = np.argwhere(sel)
                vals = margins[sel]
                order = np.argsort(-vals)[: top_k * 2]
                hidden_row = hidden[row]
                intervals = msg_index[i]
                starts = [x[0] for x in intervals]
                for t in order:
                    a_pos, b_pos = take[t]
                    a, b = int(orig[a_pos]), int(orig[b_pos])
                    cs, ce = offsets[a][0], offsets[b][1]
                    m_pos = bisect_right(starts, cs) - 1
                    turn = turns[a]
                    msg_tokens = [j for j, tk in enumerate(turns) if tk == turn]
                    vecs = (
                        torch.cat(
                            [
                                hidden_row[a],
                                hidden_row[b],
                                hidden_row[a : b + 1].mean(0),
                                hidden_row[msg_tokens].mean(0),
                                hidden_row[cls],
                            ]
                        )
                        .half()
                        .cpu()
                        .numpy()
                    )
                    per_chat[i].append(
                        {
                            "message_id": intervals[m_pos][2] if 0 <= m_pos < len(intervals) else -1,
                            "cs": cs,
                            "ce": ce,
                            "margin": float(vals[t]),
                            "window": windows[i] - 1,
                            "text": contexts[i][cs:ce],
                            "vecs": vecs,
                        }
                    )
            if batch_idx % 300 == 0:
                print(f"  export {tag}: batch {batch_idx}/{total_batches}", flush=True)
    # склейка по физическому ключу и дедупликация по тексту
    merged = dedup_candidates(per_chat, top_k)
    print(f"  export {tag}: {len(chats)} чатов, {time.time() - start_time:.0f} с", flush=True)
    return merged, windows


def dedup_candidates(per_chat, top_k):
    """Склейка кандидатов: физический ключ (message_id, cs, ce) — max маржи
    (tie: ранняя реплика, меньший offset, меньшее окно), затем по тексту — max маржи."""
    merged = []
    for cands in per_chat:
        best = {}
        for c in cands:
            key = (c["message_id"], c["cs"], c["ce"])
            old = best.get(key)
            if old is None or (c["margin"], -c["message_id"], -c["cs"], -c["window"]) > (
                old["margin"],
                -old["message_id"],
                -old["cs"],
                -old["window"],
            ):
                c["repeats"] = (old["repeats"] + 1) if old else 1
                best[key] = c
            else:
                old["repeats"] += 1
        by_text = {}
        for c in best.values():
            old = by_text.get(c["text"])
            if old is None or (c["margin"], -c["message_id"], -c["cs"]) > (
                old["margin"],
                -old["message_id"],
                -old["cs"],
            ):
                by_text[c["text"]] = c
        merged.append(sorted(by_text.values(), key=lambda c: -c["margin"])[:top_k])
    return merged


def save_cache(path, chats, candidates, windows, b2_id, fold_map=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    k = max((len(c) for c in candidates), default=0)
    n = len(chats)
    width = len(candidates[0][0]["vecs"]) if k else V * 768
    features = np.zeros((n, k, width), dtype=np.float16)
    margins = np.full((n, k), -np.inf, dtype=np.float32)
    valid = np.zeros((n, k), dtype=bool)
    meta = []
    for i, chat in enumerate(chats):
        rows = [
            {key: c[key] for key in ("message_id", "cs", "ce", "margin", "window", "text", "repeats")}
            for c in candidates[i]
        ]
        for j, c in enumerate(candidates[i]):
            features[i, j] = c["vecs"]
            margins[i, j] = c["margin"]
            valid[i, j] = True
        meta.append(
            {
                "chat_id": chat.chat_id,
                "vertical": chat.vertical,
                "fold": (fold_map or {}).get(chat.chat_id, -1),
                "n_windows": windows[i],
                "k": len(rows),
                "candidates": rows,
            }
        )
    np.savez_compressed(path / "arrays.npz", features=features, margins=margins, valid=valid)
    with (path / "meta.jsonl").open("w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (path / "labels.jsonl").open("w", encoding="utf-8") as f:
        for chat in chats:
            f.write(
                json.dumps(
                    {"chat_id": chat.chat_id, "target": chat.target if chat.target is not None else None},
                    ensure_ascii=False,
                )
                + "\n"
            )
    info = {
        "b2_id": b2_id,
        "chats": n,
        "k": k,
        "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }
    (path / "cache_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def load_cache(path):
    path = Path(path)
    arrays = np.load(path / "arrays.npz")
    meta = [json.loads(line) for line in (path / "meta.jsonl").open(encoding="utf-8")]
    labels = {}
    labels_path = path / "labels.jsonl"
    if labels_path.exists():  # инференс должен работать без файла меток
        for line in labels_path.open(encoding="utf-8"):
            row = json.loads(line)
            labels[row["chat_id"]] = row["target"]
    return arrays, meta, labels


# ---------------------------------------------------------------- R0 и диагностика A1


def texts_of(cands):
    return [c["text"] for c in cands]


def r0_guesses(candidates):
    """Топ-1 уникальной строки по марже; пустой список → NONE с -inf."""
    return [(c[0]["text"], c[0]["margin"]) if c else (NONE, float("-inf")) for c in candidates]


def macro_f1(chats, guesses, thresholds):
    by = defaultdict(lambda: [0, 0, 0])
    for chat, guess in zip(chats, guesses, strict=True):
        answer, score = guess[0], guess[1]
        th = thresholds[chat.vertical]
        pred = answer if th is not None and score >= th else NONE
        c = by[chat.vertical]
        c[0] += pred == chat.target and pred != NONE
        c[1] += pred != NONE
        c[2] += chat.target != NONE
    return sum(2 * x[0] / max(1, x[1] + x[2]) for x in by.values()) / len(by), by


def r0_gave_price(chat, cands, thresholds):
    if not cands:
        return False
    th = thresholds[chat.vertical]
    return th is not None and cands[0]["margin"] >= th


def diagnostics(chats, candidates, windows, thresholds, ks=(1, 3, 5, 10, 20)):
    """Метрики A1 по плану: Recall@K, MRR@20, оракулы, разбор ошибок по группам."""
    by_vertical = defaultdict(list)
    by_windows = defaultdict(list)
    for i, chat in enumerate(chats):
        by_vertical[chat.vertical].append(i)
        by_windows["multi" if windows[i] > 1 else "single"].append(i)
    groups = [("all", list(range(len(chats))))]
    groups += [(f"vertical={v}", x) for v, x in sorted(by_vertical.items())]
    groups += [(f"windows={k}", x) for k, x in sorted(by_windows.items())]
    rows = []
    for name, idxs in groups:
        positives = [i for i in idxs if chats[i].target not in (NONE, None)]
        total_pos = len(positives)
        row = {"group": name, "chats": len(idxs), "positives": total_pos}
        if not total_pos:
            rows.append(row)
            continue
        texts = {i: texts_of(candidates[i]) for i in idxs}
        for k in ks:
            row[f"recall@{k}"] = round(sum(chats[i].target in texts[i][:k] for i in positives) / total_pos, 4)
        ranks = []
        for i in positives:
            ts = texts[i]
            r = ts.index(chats[i].target) + 1 if chats[i].target in ts[:20] else 0
            ranks.append(1.0 / r if r else 0.0)
        row["mrr@20"] = round(sum(ranks) / total_pos, 4)
        # полный оракул @10: gold при наличии в top-10 (forced, иначе порог убьёт ответ),
        # при отсутствии — NONE
        guesses = []
        for i in idxs:
            chat = chats[i]
            if chat.target in (NONE, None):
                guesses.append((NONE, 0.0))
            elif chat.target in texts[i][:10]:
                guesses.append((chat.target, float("inf")))
            else:
                guesses.append((NONE, 0.0))
        f1, _ = macro_f1([chats[i] for i in idxs], guesses, thresholds)
        row["oracle_f1@10"] = round(f1, 4)
        # оракул выбора строки: решения R0, но неверные цены заменены доступным gold (forced)
        fixed = []
        for i in idxs:
            chat = chats[i]
            if chat.target in (NONE, None):
                fixed.append((NONE, 0.0))
                continue
            ts = texts[i]
            gave = r0_gave_price(chat, candidates[i], thresholds)
            if gave and ts and ts[0] != chat.target and chat.target in ts[:10]:
                fixed.append((chat.target, float("inf")))
            elif gave:
                fixed.append((ts[0] if ts else NONE, float("inf")))
            else:
                fixed.append((NONE, 0.0))
        f1, _ = macro_f1([chats[i] for i in idxs], fixed, thresholds)
        row["oracle_string_f1"] = round(f1, 4)
        # ошибки R0 (absent — эталона нет в top-10, проверяется первым)
        fp = missed = absent = wrong = 0
        for i in idxs:
            chat = chats[i]
            ts = texts[i]
            gave = r0_gave_price(chat, candidates[i], thresholds)
            if chat.target in (NONE, None):
                fp += gave
            elif chat.target not in ts[:10]:
                absent += 1
            elif gave and ts and ts[0] == chat.target:
                pass
            elif gave:
                wrong += 1
            else:
                missed += 1
        row.update(
            {
                "err_false_price": fp,
                "err_missed_available": missed,
                "err_not_in_topk": absent,
                "err_wrong_price": wrong,
            }
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------- фолды OOF


def make_folds(chats, fold_count, seed):
    """Группировка по chat_id, стратификация по (вертикаль × наличие ответа).

    Контроль утечки: строки с одинаковым chat_id, но РАЗНЫМ содержимым —
    ошибка целостности данных; одинаковое содержимое — один чат, держим вместе."""
    by_id = defaultdict(list)
    for chat in chats:
        by_id[chat.chat_id].append(chat)
    for cid, copies in by_id.items():
        first = copies[0]
        for other in copies[1:]:
            if other.vertical != first.vertical or [m["text"] for m in other.messages] != [
                m["text"] for m in first.messages
            ]:
                raise ValueError(f"утечка OOF: chat_id {cid} с разным содержимым")
    groups = defaultdict(list)
    for copies in by_id.values():
        groups[copies[0].vertical, all(c.target == NONE for c in copies)].append(copies)
    rng = random.Random(seed)
    fold_map = {}
    sizes = [0] * fold_count
    for group in groups.values():
        rng.shuffle(group)
        for copies in group:
            fold = sizes.index(min(sizes))
            sizes[fold] += len(copies)
            for chat in copies:
                fold_map[chat.chat_id] = fold
    return fold_map, sizes


# ---------------------------------------------------------------- головы R1/R4/P2


class RankerHead(torch.nn.Module):
    """Общий интерфейс голов поверх замороженного B2: logits = base + delta, NONE в позиции 0."""

    def __init__(self, kind, in_dim=V * 768, hidden=256, heads=4, ffn=512, dropout=0.1, pointer_hidden=128):
        super().__init__()
        self.kind = kind
        self.proj = torch.nn.Linear(in_dim + 1, hidden)
        self.norm = torch.nn.LayerNorm(hidden)
        self.drop = torch.nn.Dropout(dropout)
        self.none_vector = torch.nn.Parameter(torch.zeros(hidden))
        if kind == "R4":
            layer = torch.nn.TransformerEncoderLayer(
                hidden, heads, ffn, dropout, activation="gelu", batch_first=True, norm_first=True
            )
            self.encoder = torch.nn.TransformerEncoder(layer, 1)
        if kind == "P2":
            self.Wx = torch.nn.Linear(hidden, pointer_hidden)
            self.Wq = torch.nn.Linear(pointer_hidden, pointer_hidden)
            self.v1 = torch.nn.Linear(pointer_hidden, 1)
            self.q0_proj = torch.nn.Linear(hidden, pointer_hidden)
            self.gru = torch.nn.GRUCell(hidden, pointer_hidden)
            self.v2 = torch.nn.Linear(pointer_hidden, 1)
            torch.nn.init.zeros_(self.v2.weight)
            torch.nn.init.zeros_(self.v2.bias)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(hidden, 128), torch.nn.GELU(), torch.nn.Linear(128, 1))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features, margin_z, base, valid):
        # features [B,K,5H] (padding обнулён), margin_z [B,K], base/valid [B,K]
        x = self.drop(
            torch.nn.functional.gelu(
                self.norm(self.proj(torch.cat([features, margin_z.unsqueeze(-1)], dim=-1)))
            )
        )
        none = self.none_vector.unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, x.shape[-1])
        X = torch.cat([none, x], dim=1)  # [B,K+1,H]
        base_ext = torch.cat([torch.zeros_like(base[:, :1]), base], dim=1)
        valid_ext = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        if self.kind == "R4":
            X = self.encoder(X, src_key_padding_mask=~valid_ext)
        if self.kind == "P2":
            q0 = self.q0_proj(X[:, 0])  # [B,P]
            a1 = self.v1(torch.tanh(self.Wx(X) + self.Wq(q0).unsqueeze(1))).squeeze(-1)
            p1 = torch.softmax(base_ext.masked_fill(~valid_ext, -1e9) + a1, dim=1)
            context = (p1.unsqueeze(-1) * X).sum(1)  # [B,H]
            q1 = self.gru(context, q0)
            delta = self.v2(torch.tanh(self.Wx(X) + self.Wq(q1).unsqueeze(1))).squeeze(-1)
            step1 = (base_ext + a1).masked_fill(~valid_ext, -1e9)
            logits = (base_ext + delta).masked_fill(~valid_ext, -1e9)
            return logits, (step1.argmax(1) != logits.argmax(1))
        delta = self.mlp(X).squeeze(-1)
        return (base_ext + delta).masked_fill(~valid_ext, -1e9), None


def head_loss(logits, gold_mask, valid_ext):
    """−log P(gold) с LSE по всем допустимым позициям и по золотым; без золотых → None."""
    masked = logits.masked_fill(~valid_ext, float("-inf"))
    log_z = torch.logsumexp(masked, dim=1)
    gold = masked.masked_fill(~gold_mask, float("-inf"))
    return (log_z - torch.logsumexp(gold, dim=1)).mean()


def gold_masks(meta_batch, labels, k_max):
    """Маски золотых позиций фиксированной ширины k_max+1: позиция 0 для NONE-чатов,
    иначе слоты с текстом target."""
    masks, skip = [], []
    for meta in meta_batch:
        target = labels.get(meta["chat_id"])
        mask = np.zeros(k_max + 1, dtype=bool)
        if target in (None, NONE):
            mask[0] = True
        else:
            for j, c in enumerate(meta["candidates"]):
                if c["text"] == target:
                    mask[j + 1] = True
            if not mask.any():
                skip.append(meta["chat_id"])  # положительный чат без эталона в top-K
        masks.append(mask)
    return masks, skip


class CacheDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, margin_stats=None):
        arrays, meta, labels = load_cache(cache_dir)
        self.features = torch.from_numpy(arrays["features"])
        self.margins = torch.from_numpy(arrays["margins"])
        self.valid = torch.from_numpy(arrays["valid"])
        self.meta = meta
        self.labels = labels
        real = self.margins[self.valid]
        if margin_stats is None:
            margin_stats = (real.mean().item(), real.std().item() or 1.0)
        self.margin_mean, self.margin_std = margin_stats
        self.margin_stats = margin_stats

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        return (self.features[i], self.margins[i], self.valid[i], torch.tensor(i, dtype=torch.long))


def collate_cache(batch):
    features, margins, valid, idx = zip(*batch)
    return (torch.stack(features), torch.stack(margins), torch.stack(valid), list(idx))


@torch.no_grad()
def head_guesses(head, dataset, device, batch_size=256):
    """Инференс головы: лучший текст по logit, score = logit_text − logit_NONE."""
    head.eval()
    guesses = []
    loader_ = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_cache)
    for features, margins, valid, idx in loader_:
        features = features.float().to(device)
        margins = margins.float().to(device)
        valid = valid.to(device)
        margin_z = (margins - dataset.margin_mean) / dataset.margin_std
        margin_z = torch.where(valid, margin_z, torch.zeros_like(margin_z))
        logits, _ = head(features, margin_z, margins, valid)
        none_logit = logits[:, 0]
        best = logits[:, 1:].argmax(1)
        for r in range(len(idx)):
            j = int(best[r])
            if not valid[r, j]:
                guesses.append((NONE, float("-inf")))
                continue
            meta = dataset.meta[idx[r]]
            text = meta["candidates"][j]["text"] if j < meta["k"] else NONE
            guesses.append((text, float(logits[r, j + 1] - none_logit[r])))
    return guesses


def train_head(kind, train_dir, dev_dir, cal_dir, dev_chats, cal_chats, cfg, seed, device, out_dir):
    """Обучение головы на OOF-кеше; пороги с cal, остановка по dev macro-F1."""
    torch.manual_seed(seed)
    train_ds = CacheDataset(train_dir)
    margin_stats = train_ds.margin_stats
    dev_ds = CacheDataset(dev_dir, margin_stats)
    cal_ds = CacheDataset(cal_dir, margin_stats)
    ranker = cfg["ranker"]
    head = RankerHead(
        kind,
        hidden=ranker["hidden"],
        heads=ranker["heads"],
        ffn=ranker["ffn"],
        dropout=ranker["dropout"],
        pointer_hidden=ranker["pointer_hidden"],
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=ranker["lr"], weight_decay=ranker["weight_decay"])
    batches = DataLoader(
        train_ds,
        batch_size=ranker["batch_size"],
        shuffle=True,
        collate_fn=collate_cache,
        generator=torch.Generator().manual_seed(seed),
    )
    best = {"dev_f1": -1.0, "epoch": 0, "state": None, "thresholds": None}
    patience_left = ranker["patience"]
    flip_stats = {"fixed": 0, "broken": 0}
    skip_total = 0
    for epoch in range(1, ranker["max_epochs"] + 1):
        head.train()
        total, skipped = 0.0, 0
        for features, margins, valid, idx in batches:
            features = features.float().to(device)
            margins = margins.float().to(device)
            valid = valid.to(device)
            margin_z = (margins - margin_stats[0]) / margin_stats[1]
            margin_z = torch.where(valid, margin_z, torch.zeros_like(margin_z))
            logits, flips = head(features, margin_z, margins, valid)
            valid_ext = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
            gold, skip = gold_masks(
                [train_ds.meta[i] for i in idx], train_ds.labels, train_ds.features.shape[1]
            )
            skip_set = set(skip)
            keep = torch.tensor([train_ds.meta[i]["chat_id"] not in skip_set for i in idx]).to(device)
            gold_t = torch.from_numpy(np.stack(gold)).to(device)
            if keep.any():
                loss = head_loss(logits[keep], gold_t[keep], valid_ext[keep])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["ranker"]["clip_grad_norm"])
                opt.step()
                total += loss.item()
            skipped += len(skip)
            if flips is not None:
                gold_pos = gold_t.float().argmax(1)
                flip_stats["fixed"] += int((flips & (logits.argmax(1) == gold_pos)).sum())
                flip_stats["broken"] += int((flips & (logits.argmax(1) != gold_pos)).sum())
        skip_total += skipped
        cal_guesses = head_guesses(head, cal_ds, device)
        thresholds = calibrate(cal_chats, cal_guesses)
        dev_guesses = head_guesses(head, dev_ds, device)
        dev_f1, _ = macro_f1(dev_chats, dev_guesses, thresholds)
        print(
            f"  head {kind} seed {seed} epoch {epoch}: loss={total / max(1, len(batches)):.4f} "
            f"skipped={skipped} dev_f1={dev_f1:.4f}",
            flush=True,
        )
        if dev_f1 > best["dev_f1"]:
            best = {
                "dev_f1": dev_f1,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "thresholds": thresholds,
            }
            patience_left = ranker["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": kind,
            "state_dict": best["state"],
            "margin_stats": margin_stats,
            "thresholds": best["thresholds"],
            "dev_f1": best["dev_f1"],
            "config": ranker,
            "flip_stats": flip_stats,
            "skipped_examples": skip_total,
        },
        out_dir / f"head_{kind}_s{seed}.pt",
    )
    return best
