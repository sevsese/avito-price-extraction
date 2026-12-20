"""BERT-модели: extractive QA (подход SQuAD 2.0) и cross-encoder ранжирования
кандидатов. QA читает диалог целиком и сам предсказывает границы ответа;
[CLS] играет роль NONE. MultiTaskQA добавляет голову наличия ответа."""

import math
import random
import re
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from price_qa.baseline import CandidateData
from price_qa.candidates import marked_text
from price_qa.common import NONE, calibrate, write_score_rows


def qa_contexts(chats, training=False):
    """Сливает каждый диалог в одну строку с префиксами ролей.

    Возвращает для каждого чата: вопрос, контекст, символьные интервалы реплик
    покупателя, золотые интервалы ответа (все вхождения эталонной строки) и
    turn_info — интервалы всех реплик с id говорящего (1 продавец, 2 покупатель)
    и номером реплики (для Dialogue-Aware embeddings, фаза D)."""
    questions, contexts, intervals, gold, turns_info = [], [], [], [], []
    for chat in chats:
        questions.append(f"Какую максимальную цену предложил покупатель? Категория {chat.vertical}.")
        parts, buyers, answers, info = [], [], [], []
        offset = 0
        for turn_id, message in enumerate(chat.messages):
            text = message["text"]
            prefix = "Продавец: " if message["side"] else "Покупатель: "
            start = offset + len(prefix)
            end = start + len(text)
            parts.append(prefix + text + "\n")
            offset = end + 1
            info.append((start, end, 1 if message["side"] else 2, turn_id))
            if not message["side"] and text:
                buyers.append((start, end))
                if training and chat.target != NONE:
                    answers.extend(
                        (start + match.start(), start + match.end())
                        for match in re.finditer(re.escape(chat.target), text)
                    )
        contexts.append("".join(parts))
        intervals.append(buyers)
        gold.append(answers)
        turns_info.append(info)
    return questions, contexts, intervals, gold, turns_info


VERTICAL_IDS = {"Goods": 1, "Realty": 2, "Services": 3, "Transport": 4}


def qa_examples(tokenizer, chats, max_length, training=False):
    questions, contexts, intervals, gold, turns_info = qa_contexts(chats, training)
    examples = []
    # Batch tokenization keeps Rust tokenizer throughput without a large temporary encoding.
    for batch_start in range(0, len(chats), 256):
        stop = batch_start + 256
        encoded = tokenizer(
            questions[batch_start:stop],
            contexts[batch_start:stop],
            max_length=max_length,
            truncation="only_second",
            stride=min(64, max_length // 4),
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            verbose=False,
        )
        first_window = len(examples)
        representable = set()
        for window, local_index in enumerate(encoded["overflow_to_sample_mapping"]):
            i = batch_start + local_index
            offsets = encoded["offset_mapping"][window]
            buyers = intervals[i]
            buyer_starts = [start for start, _ in buyers]
            turns = []
            for sequence, (start, end) in zip(encoded.sequence_ids(window), offsets, strict=True):
                turn = bisect_right(buyer_starts, start) - 1
                valid = sequence == 1 and turn >= 0 and start < end <= buyers[turn][1]
                turns.append(turn if valid else -1)
            cls = encoded["input_ids"][window].index(tokenizer.cls_token_id)
            inputs = {key: encoded[key][window] for key in tokenizer.model_input_names}
            # Фаза D: id говорящего (1 продавец, 2 покупатель, 0 прочее) и номер реплики.
            info = turns_info[i]
            info_starts = [t[0] for t in info]
            vertical_id = VERTICAL_IDS.get(chats[i].vertical, 0)
            speaker_ids, turn_ids = [], []
            for sequence, (start, end) in zip(encoded.sequence_ids(window), offsets, strict=True):
                k = bisect_right(info_starts, start) - 1
                if sequence == 1 and k >= 0 and end <= info[k][1]:
                    speaker_ids.append(info[k][2])
                    turn_ids.append(min(info[k][3], 31))
                else:
                    speaker_ids.append(0)
                    turn_ids.append(0)
            inputs["speaker_ids"] = speaker_ids
            inputs["turn_ids"] = turn_ids
            inputs["vertical_ids"] = [vertical_id] * len(speaker_ids)
            # H2: неклэмпованный номер реплики (-1 для служебных/вопроса)
            inputs["message_ids"] = [
                (info[k][3] if (sequence == 1 and k >= 0 and end <= info[k][1]) else -1)
                for sequence, (start, end) in zip(encoded.sequence_ids(window), offsets, strict=True)
                for k in [bisect_right(info_starts, start) - 1]
            ]
            if training:
                starts = {offsets[j][0]: j for j, turn in enumerate(turns) if turn >= 0}
                ends = {offsets[j][1]: j for j, turn in enumerate(turns) if turn >= 0}
                pairs = [
                    (starts[start], ends[end])
                    for start, end in gold[i]
                    if start in starts
                    and end in ends
                    and starts[start] <= ends[end]
                    and turns[starts[start]] == turns[ends[end]]
                ]
                if pairs:
                    representable.add(i)
                has_answer = chats[i].target != NONE
                examples.append((inputs, (i, cls, turns, pairs, has_answer, offsets)))
            else:
                examples.append((inputs, (i, cls, turns, offsets)))
        if training:
            # Discard mislabeled chats only when their answer cannot be aligned in any window.
            examples[first_window:] = [
                example
                for example in examples[first_window:]
                if chats[example[1][0]].target == NONE or example[1][0] in representable
            ]
    return examples, contexts


def cross_examples(tokenizer, chats, data, max_length):
    first, second = [], []
    counts = list(accumulate(map(len, data.candidates), initial=0))
    for chat, candidates in zip(chats, data.candidates, strict=True):
        ranks = {
            value: rank for rank, value in enumerate(sorted({c.value for c in candidates}, reverse=True), 1)
        }
        for cand in candidates:
            first.append(marked_text(chat, cand))
            context = [
                ("Продавец: " if message["side"] else "Покупатель: ")
                + (message["text"][-140:] if turn < cand.turn else message["text"][:140])
                for turn, message in enumerate(
                    chat.messages[max(0, cand.turn - 1) : cand.turn + 2], start=max(0, cand.turn - 1)
                )
                if turn != cand.turn
            ]
            second.append(
                f"Категория {chat.vertical}. Приведённая сумма {cand.value:g}. "
                f"Место по убыванию цены {ranks[cand.value]}. " + "\n".join(context)
            )
    examples = []
    for start in range(0, counts[-1], 512):
        stop = start + 512
        encoded = tokenizer(first[start:stop], second[start:stop], max_length=max_length, truncation=True)
        examples.extend(
            (
                {key: encoded[key][i] for key in tokenizer.model_input_names},
                (float(data.labels[start + i]), data.weights[start + i]),
            )
            for i in range(len(encoded["input_ids"]))
        )
    return examples


def span_terms(output, metadata):
    """Слагаемые span-лосса по строкам батча: [(терм, has_answer) или (None, has_answer)].

    Терм None — окно позитивного диалога без золотой пары: ответ есть, но в этом
    окне его нет; объявлять такое окно NONE-диалогом было бы конфликтной супервизией."""
    starts, ends = output.start_logits.float(), output.end_logits.float()
    terms = []
    for row, (_, cls, turns, pairs, has_answer, *_) in enumerate(metadata):
        if not pairs and has_answer:
            terms.append((None, has_answer))
            continue
        keep = [i for i, turn in enumerate(turns) if turn >= 0]
        keep.append(cls)
        keep = torch.tensor(keep, device=starts.device)
        start_logp = starts[row].index_select(0, keep).log_softmax(0)
        end_logp = ends[row].index_select(0, keep).log_softmax(0)
        position = {int(token): i for i, token in enumerate(keep)}
        pair_scores = torch.stack(
            [
                start_logp[position[begin]] + end_logp[position[stop]]
                for begin, stop in (pairs or [(cls, cls)])
            ]
        )
        terms.append((-torch.logsumexp(pair_scores, dim=0), has_answer))
    return terms


def qa_loss(output, metadata):
    """Минимизирует −log суммы вероятностей всех золотых пар (start, end) в окне.

    Эквивалентная форма: L = log Σ_Ω exp S_ij − log Σ_G exp S_ij, где S_ij — сырые
    логиты пары, Ω — допустимые позиции (реплики покупателя + [CLS]), G — золотые пары.
    Код реализует то же самое через log_softmax по маргиналам start и end, т.к.
    Σ_Ω exp(s_i + e_j) = (Σ exp s_i)·(Σ exp e_j) факторизуется.

    Если золотых пар нет (диалог с ответом NONE), единственная допустимая пара —
    ([CLS], [CLS]), и лосс толкает логит [CLS] выше логитов всех фрагментов."""
    losses = [term for term, _ in span_terms(output, metadata) if term is not None]
    if not losses:
        return output.start_logits.sum() * 0.0
    return torch.stack(losses).mean()


class MultiTaskQA(torch.nn.Module):
    """BERT с двумя головами: границы ответа (start/end) и наличие ответа.

    Голову наличия ответа обучаем BCE на том же батче: y = 1, если у диалога
    есть target. Сигнал каждого окна — оценка этого окна, ответ ли в диалоге есть."""

    def __init__(self, checkpoint):
        super().__init__()
        self.bert = AutoModel.from_pretrained(checkpoint)
        hidden = self.bert.config.hidden_size
        std = self.bert.config.initializer_range
        self.qa_head = torch.nn.Linear(hidden, 2)
        self.answer_head = torch.nn.Sequential(
            torch.nn.Dropout(0.15),
            torch.nn.Linear(hidden, 256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(256, 1),
        )
        for layer in (self.qa_head, self.answer_head[1], self.answer_head[4]):
            torch.nn.init.normal_(layer.weight, std=std)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, **inputs):
        hidden = self.bert(**inputs).last_hidden_state
        qa = self.qa_head(hidden)
        return SimpleNamespace(
            start_logits=qa[..., 0],
            end_logits=qa[..., 1],
            answer_logits=self.answer_head(hidden[:, 0, :]).squeeze(-1),
        )


class BiaffineQA(torch.nn.Module):
    """Joint Span Prediction: S_ij = w_s·h_i + w_e·h_j + q_iᵀ U k_j.

    Линейные головы сохранены; U инициализирован нулём — старт совпадает
    с обычным QA. Опционально добавляется обучаемый эмбеддинг длины ответа (B4)."""

    def __init__(self, checkpoint, dim=128, length_emb=False):
        super().__init__()
        self.bert = AutoModel.from_pretrained(checkpoint)
        hidden = self.bert.config.hidden_size
        std = self.bert.config.initializer_range
        self.qa = torch.nn.Linear(hidden, 2)
        self.q = torch.nn.Sequential(torch.nn.Linear(hidden, dim), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.k = torch.nn.Sequential(torch.nn.Linear(hidden, dim), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.U = torch.nn.Parameter(torch.zeros(dim, dim))
        self.scale = dim**-0.5
        self.length = torch.nn.Parameter(torch.zeros(20)) if length_emb else None
        for layer in (self.qa, self.q[0], self.k[0]):
            torch.nn.init.normal_(layer.weight, std=std)
            torch.nn.init.zeros_(layer.bias)

    def _score_from(self, hidden):
        logits = self.qa(hidden)
        start, end = logits[..., 0], logits[..., 1]
        q, k = self.q(hidden), self.k(hidden)
        interaction = torch.matmul(torch.matmul(q, self.U), k.transpose(1, 2)) * self.scale
        scores = start.unsqueeze(2) + end.unsqueeze(1) + interaction
        if self.length is not None:
            idx = torch.arange(scores.shape[-1], device=scores.device)
            dist = (idx.view(1, -1) - idx.view(-1, 1)).clamp(0, 19)
            scores = scores + self.length[dist]
        return scores

    def forward(self, return_hidden=False, **inputs):
        hidden = self.bert(**inputs).last_hidden_state
        output = SimpleNamespace(scores=self._score_from(hidden))
        if return_hidden:
            output.hidden = hidden
        return output


class H2BiaffineQA(BiaffineQA):
    """H2: контекст уровня реплик. Усреднение уникальных токенов по сообщениям
    (дубли в пересекающихся окнах — по исходным координатам), проекция 768→256,
    синусоидальная позиция, TransformerEncoderLayer, возврат через h + W_out(ctx).
    W_out нулевой — при нулевой проекции модель совпадает с B2 на тех же весах."""

    def __init__(self, checkpoint, dim=64, turn_dim=256, max_turns=64, dropout=0.1):
        super().__init__(checkpoint, dim, False)
        self.turn_proj = torch.nn.Linear(768, turn_dim)
        pos = torch.zeros(max_turns, turn_dim)
        for p in range(max_turns):
            for i in range(0, turn_dim, 2):
                freq = 10000 ** (i / turn_dim)
                pos[p, i] = math.sin(p / freq)
                if i + 1 < turn_dim:
                    pos[p, i + 1] = math.cos(p / freq)
        self.register_buffer("turn_pos", pos, persistent=False)
        layer = torch.nn.TransformerEncoderLayer(
            turn_dim, 4, 512, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.turn_encoder = torch.nn.TransformerEncoder(layer, 1)
        self.W_out = torch.nn.Linear(turn_dim, 768)
        torch.nn.init.zeros_(self.W_out.weight)
        torch.nn.init.zeros_(self.W_out.bias)

    def forward(self, input_ids, attention_mask, message_ids=None, offsets=None, **kw):
        hidden = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=kw.get("token_type_ids")
        ).last_hidden_state
        # батч целиком — окна одного чата (сэмплер dialog_batch_sampler)
        token_groups = defaultdict(list)  # (msg_id, char_start) -> вектора
        for b in range(hidden.shape[0]):
            for t in range(hidden.shape[1]):
                m = int(message_ids[b, t])
                if m >= 0:
                    token_groups[(m, offsets[b][t][0])].append(hidden[b, t])
        if not token_groups:
            return SimpleNamespace(scores=self._score_from(hidden))
        msg_vecs = defaultdict(list)
        for (m, _), vecs in token_groups.items():
            msg_vecs[m].append(torch.stack(vecs).mean(0))
        ids = sorted(msg_vecs)[: self.turn_pos.shape[0]]
        messages = torch.stack([torch.stack(msg_vecs[m]).mean(0) for m in ids])
        ctx = self.turn_encoder((self.turn_proj(messages) + self.turn_pos[: len(ids)]).unsqueeze(0)).squeeze(
            0
        )
        update = self.W_out(ctx)  # [n_msg, 768]
        row_of = torch.full((int(message_ids.max()) + 2,), -1, device=hidden.device)
        for j, m in enumerate(ids):
            row_of[m + 1] = j
        tok_row = row_of[(message_ids + 1).clamp(min=0)]
        has_msg = (message_ids >= 0).unsqueeze(-1)
        h_new = torch.where(has_msg, hidden + update[tok_row.clamp(min=0)], hidden)
        return SimpleNamespace(scores=self._score_from(h_new))


class DialogueAwareBiaffineQA(BiaffineQA):
    """Фаза D: добавляет обучаемые эмбеддинги говорящего, номера реплики и вертикали
    к inputs_embeds. Новые таблицы инициализированы нулями — старт без искажений
    предобученных представлений."""

    def __init__(self, checkpoint, dim=128, length_emb=False, speaker=True, turn=False, vertical=False):
        super().__init__(checkpoint, dim, length_emb)
        hidden = self.bert.config.hidden_size
        self.speaker_emb = torch.nn.Embedding(3, hidden) if speaker else None
        self.turn_emb = torch.nn.Embedding(32, hidden) if turn else None
        self.vertical_emb = torch.nn.Embedding(5, hidden) if vertical else None
        for emb in (self.speaker_emb, self.turn_emb, self.vertical_emb):
            if emb is not None:
                torch.nn.init.zeros_(emb.weight)

    def forward(
        self, input_ids, attention_mask, speaker_ids=None, turn_ids=None, vertical_ids=None, **kwargs
    ):
        inputs_embeds = self.bert.get_input_embeddings()(input_ids)
        if self.speaker_emb is not None:
            inputs_embeds = inputs_embeds + self.speaker_emb(speaker_ids)
        if self.turn_emb is not None:
            inputs_embeds = inputs_embeds + self.turn_emb(turn_ids)
        if self.vertical_emb is not None:
            inputs_embeds = inputs_embeds + self.vertical_emb(vertical_ids)
        return super().forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask)


def biaffine_terms(output, metadata, max_answer_tokens):
    """Слагаемые LSE_Ω(S) − LSE_G(S) по строкам батча (фаза B, совместный loss).

    Ω — все допустимые пары (один ход, i≤j, длина ≤ max) + (CLS, CLS);
    G — золотые пары; для отрицательного диалога G = {(CLS, CLS)}."""
    scores = output.scores.float()
    terms = []
    for row, (_, cls, turns, pairs, has_answer, *_) in enumerate(metadata):
        if not pairs and has_answer:
            terms.append((None, has_answer))
            continue
        keep = [t for t, turn in enumerate(turns) if turn >= 0]
        keep.append(cls)
        keep_t = torch.tensor(keep, device=scores.device)
        span_scores = scores[row].index_select(0, keep_t).index_select(1, keep_t)
        turn_t = torch.tensor([turns[t] if t != cls else -2 for t in keep], device=scores.device)
        ia, ib = keep_t.view(-1, 1), keep_t.view(1, -1)
        valid = ((ia == cls) & (ib == cls)) | (
            (turn_t.view(-1, 1) == turn_t.view(1, -1))
            & (turn_t.view(-1, 1) >= 0)
            & (ib >= ia)
            & (ia != cls)
            & (ib != cls)
            & ((ib - ia) < max_answer_tokens)
        )
        span_scores = span_scores.masked_fill(~valid, -torch.inf)
        position = {int(token): i for i, token in enumerate(keep)}
        gold = torch.stack([span_scores[position[a], position[b]] for a, b in (pairs or [(cls, cls)])])
        terms.append(
            (torch.logsumexp(span_scores.view(-1), dim=0) - torch.logsumexp(gold, dim=0), has_answer)
        )
    return terms


def biaffine_loss(output, metadata, max_answer_tokens=20):
    losses = [term for term, _ in biaffine_terms(output, metadata, max_answer_tokens) if term is not None]
    if not losses:
        return output.scores.sum() * 0.0
    return torch.stack(losses).mean()


def _row_fragments(output, row, cls, turns, offsets, max_answer_tokens, is_biaffine):
    """Допустимые фрагменты окна: (маржи тензором с градиентом, координаты [k,2]).

    Маржа фрагмента — его оценка минус оценка (CLS, CLS) этого окна."""
    size = len(turns)
    if is_biaffine:
        scores = output.scores.float()[row]
        keep = [t for t, turn in enumerate(turns) if turn >= 0] + [cls]
        sub = scores[keep][:, keep]
        orig = np.asarray(keep)
        turn_arr = np.asarray([turns[t] if t != cls else -2 for t in keep])
        ia, ib = orig[:, None], orig[None, :]
        sel = (
            (turn_arr[:, None] == turn_arr[None, :])
            & (turn_arr[:, None] >= 0)
            & (ib >= ia)
            & (ia != cls)
            & (ib != cls)
            & ((ib - ia) < max_answer_tokens)
        )
        margins = sub - sub[-1, -1]
        vals = margins[torch.from_numpy(sel).to(margins.device)]
        char_starts = np.asarray([offsets[o][0] for o in keep])
        char_ends = np.asarray([offsets[o][1] for o in keep])
    else:
        starts = output.start_logits.float()[row]
        ends = output.end_logits.float()[row]
        a_idx = np.arange(size)[:, None]
        b_idx = np.arange(size)[None, :]
        turn_arr = np.asarray(turns)
        sel = (
            (turn_arr[:, None] >= 0)
            & (turn_arr[:, None] == turn_arr[None, :])
            & (b_idx >= a_idx)
            & ((b_idx - a_idx) < max_answer_tokens)
        )
        grid = starts.view(-1, 1) + ends.view(1, -1) - starts[cls] - ends[cls]
        vals = grid[torch.from_numpy(sel).to(grid.device)]
        char_starts = np.asarray([offsets[o][0] for o in range(size)])
        char_ends = np.asarray([offsets[o][1] for o in range(size)])
    coords = np.stack(np.broadcast_arrays(char_starts[:, None], char_ends[None, :]), axis=0)[:, sel].T
    return vals, coords


def global_dialog_terms(output, metadata, max_answer_tokens, is_biaffine):
    """Одна функция потерь на диалог (фаза F): L = log(1 + Σ_a e^{r_a}) − LSE_{gold}(r),

    r_a = log-mean-exp маржей фрагмента по окнам диалога; для NONE второе слагаемое 0.
    Диалог целиком должен лежать внутри батча (сэмплер dialog_batch_sampler)."""
    device = output.scores.device if is_biaffine else output.start_logits.device
    dialogs = {}
    for row, (i, cls, turns, pairs, has_answer, offsets) in enumerate(metadata):
        entry = dialogs.setdefault(i, {"has_answer": has_answer, "vals": [], "coords": [], "gold": set()})
        vals, coords = _row_fragments(output, row, cls, turns, offsets, max_answer_tokens, is_biaffine)
        entry["vals"].append(vals)
        entry["coords"].append(coords)
        for a, b in pairs:
            entry["gold"].add((offsets[a][0], offsets[b][1]))
    terms = []
    for entry in dialogs.values():
        vals = torch.cat(entry["vals"])
        coords = np.concatenate(entry["coords"])
        unique, inverse = np.unique(coords, axis=0, return_inverse=True)
        ids = torch.from_numpy(inverse).to(device)
        sum_exp = torch.zeros(len(unique), device=device).index_add_(0, ids, vals.clamp(max=30).exp())
        counts = torch.zeros(len(unique), device=device).index_add_(0, ids, torch.ones_like(vals))
        frag_scores = sum_exp.log() - counts.log()
        log_z = torch.logaddexp(torch.zeros((), device=device), torch.logsumexp(frag_scores, dim=0))
        if entry["gold"]:
            gold_ids = [j for j, span in enumerate(unique) if tuple(span) in entry["gold"]]
            if not gold_ids:
                continue
            gold_score = torch.logsumexp(frag_scores[gold_ids], dim=0)
            terms.append((log_z - gold_score, entry["has_answer"]))
        else:
            terms.append((log_z, entry["has_answer"]))
    return terms


def global_dialog_loss(output, metadata, max_answer_tokens=20, is_biaffine=False):
    losses = [
        term
        for term, _ in global_dialog_terms(output, metadata, max_answer_tokens, is_biaffine)
        if term is not None
    ]
    if not losses:
        return (output.scores if is_biaffine else output.start_logits).sum() * 0.0
    return torch.stack(losses).mean()


def dialog_batch_sampler(examples, batch_size, seed):
    """Индексы батчей, внутри которых диалог не разрывается между окнами."""
    by_dialog = defaultdict(list)
    for idx, (_, (i, *rest)) in enumerate(examples):
        by_dialog[i].append(idx)
    dialogs = list(by_dialog)
    random.Random(seed).shuffle(dialogs)
    batch, size = [], 0
    for dialog in dialogs:
        if size + len(by_dialog[dialog]) > batch_size and batch:
            yield batch
            batch, size = [], 0
        batch.extend(by_dialog[dialog])
        size += len(by_dialog[dialog])
    if batch:
        yield batch


def make_multitask_loss(lambda_answer):
    """L = L_span + λ · BCE(answer_logits, есть ли ответ у диалога)."""

    def loss(output, metadata):
        terms = span_terms(output, metadata)
        span = [term for term, _ in terms if term is not None]
        total = torch.stack(span).mean() if span else output.start_logits.sum() * 0.0
        targets = torch.tensor(
            [float(has_answer) for _, has_answer in terms],
            device=output.answer_logits.device,
        )
        bce = F.binary_cross_entropy_with_logits(output.answer_logits.float(), targets)
        return total + lambda_answer * bce

    return loss


def cross_loss(output, metadata):
    scores = output.logits[:, 0].float()
    labels, weights = torch.tensor(metadata, device=scores.device).T
    return (F.binary_cross_entropy_with_logits(scores, labels, reduction="none") * weights).mean()


def loader(tokenizer, data, batch_size, shuffle=False, buyer_turns=False):
    def collate(items):
        inputs, metadata = zip(*items)
        if buyer_turns:
            # Ноль зарезервирован под продавца, вопрос и padding.
            inputs = [
                {
                    **{key: item[key] for key in tokenizer.model_input_names},
                    "buyer_turns": [turn + 1 for turn in meta[2]],
                }
                for item, meta in zip(inputs, metadata, strict=True)
            ]
        extra = [key for key in inputs[0] if key not in tokenizer.model_input_names]
        batch = tokenizer.pad(
            [{key: value for key, value in item.items() if key not in extra} for item in inputs],
            return_tensors="pt",
        )
        for key in extra:
            if key == "numeric":
                batch[key] = torch.nn.utils.rnn.pad_sequence([item[key] for item in inputs], batch_first=True)
                continue
            values = [list(item[key]) for item in inputs]
            width = max(len(row) for row in values)
            batch[key] = torch.tensor([row + [0] * (width - len(row)) for row in values])
        return batch, metadata

    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def fit(model, batches, args, device, loss_function, on_epoch_end=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = len(batches) * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    model.train()
    train_log = []
    step = 0
    for epoch in range(args.epochs):
        progress = tqdm(batches, desc=f"Train {epoch + 1}/{args.epochs}")
        for inputs, metadata in progress:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda, dtype=torch.float16):
                output = model(**inputs.to(device))
                loss = loss_function(output, metadata)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                schedule.step()
            step += 1
            train_log.append((step, epoch + 1, loss.detach().item()))
            progress.set_postfix(loss=f"{loss.detach().item():.3f}", refresh=False)
        if on_epoch_end:
            on_epoch_end(epoch + 1)
    return train_log


@torch.inference_mode()
def predict(model, batches, device):
    model.eval()
    for inputs, metadata in tqdm(batches, desc="Predict"):
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            yield model(**inputs.to(device)), metadata


def buyer_intervals(chat):
    """Символьные интервалы реплик покупателя в контексте (та же раскладка, что qa_contexts)."""
    intervals, offset = [], 0
    for message in chat.messages:
        prefix = "Продавец: " if message["side"] else "Покупатель: "
        start = offset + len(prefix)
        end = start + len(message["text"])
        offset = end + 1
        if not message["side"] and message["text"]:
            intervals.append((start, end))
    return intervals


def qa_guesses(outputs, contexts, max_answer_tokens, top_k=5, merge=False):
    """Лучший фрагмент на чат + детали (координаты, top-k спанов) для метрик фазы A3."""
    candidates = [[] for _ in contexts]
    for output, metadata in outputs:
        starts = output.start_logits.float().cpu().numpy()
        ends = output.end_logits.float().cpu().numpy()
        for row, (i, cls, turns, offsets) in enumerate(metadata):
            if not any(turn >= 0 for turn in turns):
                continue
            size = len(turns)
            start = np.arange(size)[:, None]
            end = np.minimum(start + np.arange(max_answer_tokens), size - 1)
            turn_arr = np.asarray(turns)
            valid = (turn_arr[start] >= 0) & (turn_arr[start] == turn_arr[end])
            scores = np.where(valid, starts[row, start] + ends[row, end], -np.inf)
            cls_score = starts[row, cls] + ends[row, cls]
            flat = scores.ravel()
            k = min(top_k, int(np.isfinite(flat).sum()))
            for f in np.argpartition(flat, -k)[-k:] if k else []:
                begin, step = np.unravel_index(f, scores.shape)
                stop = end[begin, step]
                candidates[i].append(
                    (
                        float(scores[begin, step] - cls_score),
                        contexts[i][offsets[begin][0] : offsets[stop][1]],
                        offsets[begin][0],
                        offsets[stop][1],
                    )
                )
    return _assemble_guesses(candidates, merge=merge)


def biaffine_guesses(outputs, contexts, max_answer_tokens, top_k=5, merge=False):
    """Инференс Joint Span: совместная матрица оценок пар (start, end)."""
    candidates = [[] for _ in contexts]
    for output, metadata in outputs:
        scores_all = output.scores.float().cpu().numpy()
        for row, (i, cls, turns, offsets) in enumerate(metadata):
            if not any(turn >= 0 for turn in turns):
                continue
            keep = [t for t, turn in enumerate(turns) if turn >= 0]
            keep.append(cls)
            orig = np.asarray(keep)
            turn_arr = np.asarray([turns[t] if t != cls else -2 for t in keep])
            ia, ib = orig[:, None], orig[None, :]
            # Кандидаты — только реальные пары; (CLS,CLS) не является ответом-строкой,
            # он служит лишь базой маржи (иначе пустой спан '' побеждает при всех
            # отрицательных маржах).
            valid = (
                (turn_arr[:, None] == turn_arr[None, :])
                & (turn_arr[:, None] >= 0)
                & (ib >= ia)
                & (ia != cls)
                & (ib != cls)
                & ((ib - ia) < max_answer_tokens)
            )
            sub = scores_all[row][np.ix_(keep, keep)]
            cls_pos = len(keep) - 1
            base = sub[cls_pos, cls_pos]
            masked = np.where(valid, sub, -np.inf)
            margins = masked - base
            flat = margins.ravel()
            k = min(top_k, int(np.isfinite(flat).sum()))
            for f in np.argpartition(flat, -k)[-k:] if k else []:
                a, b = np.unravel_index(f, margins.shape)
                candidates[i].append(
                    (
                        float(margins[a, b]),
                        contexts[i][offsets[orig[a]][0] : offsets[orig[b]][1]],
                        offsets[orig[a]][0],
                        offsets[orig[b]][1],
                    )
                )
    return _assemble_guesses(candidates, merge=merge)


def _logmeanexp(values):
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values) / len(values))


def _assemble_guesses(candidates, top_k=5, merge=False):
    guesses = []
    for cands in candidates:
        if merge and cands:
            # Фаза F: дубли фрагмента в пересекающихся окнах объединяем log-mean-exp.
            merged = {}
            for margin, span, start, end in cands:
                merged.setdefault((start, end), []).append((margin, span))
            cands = [
                (_logmeanexp([m for m, _ in group]), group[0][1], coords[0], coords[1])
                for coords, group in merged.items()
            ]
        cands.sort(key=lambda item: item[0], reverse=True)
        if cands:
            margin, span, start, end = cands[0]
            guesses.append(
                (
                    span,
                    margin,
                    {
                        "start": start,
                        "end": end,
                        "topk": [span for _, span, _, _ in cands[:top_k]],
                    },
                )
            )
        else:
            guesses.append((NONE, float("-inf"), {"start": -1, "end": -1, "topk": []}))
    return guesses


def score_qa_split(
    model, tokenizer, chats, args, device, is_biaffine=False, buyer_turns=False, prepare_examples=None
):
    """Оценивает сплит: лучший фрагмент на чат + дамп-строки + детали метрик A3."""
    examples, contexts = qa_examples(tokenizer, chats, args.max_length)
    if prepare_examples is not None:
        examples = prepare_examples(tokenizer, chats, examples)
    batches = loader(tokenizer, examples, args.batch_size, buyer_turns=buyer_turns)
    buffered = list(predict(model, batches, device))
    merge = getattr(args, "global_dialog", False)
    guess_fn = biaffine_guesses if is_biaffine else qa_guesses
    guess = guess_fn(iter(buffered), contexts, args.max_answer_tokens, merge=merge)
    windows = [0] * len(chats)
    chat_offsets = [[] for _ in chats]
    for output, metadata in buffered:
        for row, (i, cls, turns, offsets) in enumerate(metadata):
            windows[i] += 1
            chat_offsets[i].append(offsets)
    # NONE-строка дампа получает средний answer-логит окон чата (0.0 без головы).
    answer_logits = defaultdict(list)
    for output, metadata in buffered:
        logits = getattr(output, "answer_logits", None)
        if logits is None:
            continue
        for row, (i, cls, turns, offsets) in enumerate(metadata):
            answer_logits[i].append(float(logits[row]))
    for i, chat in enumerate(chats):
        detail = guess[i][2]
        detail["windows"] = windows[i]
        detail["multi_window"] = windows[i] > 1
        if chat.target and chat.target != NONE:
            buyers = buyer_intervals(chat)
            gold_spans = [
                (match.start(), match.end())
                for match in re.finditer(re.escape(chat.target), contexts[i])
                if any(s <= match.start() and match.end() <= e for s, e in buyers)
            ]
            detail["gold_spans"] = gold_spans
            alignable = False
            for offsets in chat_offsets[i]:
                starts = {o[0] for o in offsets}
                ends = {o[1] for o in offsets}
                if any(gs in starts and ge in ends for gs, ge in gold_spans):
                    alignable = True
                    break
            detail["gold_alignable"] = alignable
    rows = [(chat.chat_id, guess[i][0], guess[i][1]) for i, chat in enumerate(chats)]
    # NONE-строка дампа: НЕГАТИВНЫЙ средний answer-логит (высокий answer_logit =
    # уверенность, что ответ ЕСТЬ, т.е. NONE маловероятен). Прямая запись логита
    # переворачивала бы знак сигнала в фьюжне.
    rows += [
        (chats[i].chat_id, NONE, -sum(answer_logits[i]) / len(answer_logits[i]) if answer_logits[i] else 0.0)
        for i in range(len(chats))
    ]
    return guess, rows


def macro_f1_with_thresholds(chats, guesses, thresholds):
    by_vertical = defaultdict(lambda: [0, 0, 0])
    for chat, guess in zip(chats, guesses, strict=True):
        answer, score = guess[0], guess[1]
        threshold = thresholds[chat.vertical]
        prediction = answer if threshold is not None and score >= threshold else NONE
        counts = by_vertical[chat.vertical]
        counts[0] += prediction == chat.target and prediction != NONE
        counts[1] += prediction != NONE
        counts[2] += chat.target != NONE
    return sum(2 * c / max(1, p + t) for c, p, t in by_vertical.values()) / len(by_vertical)


def run_bert(args, train, dev, calibration, val, test):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(
        args.output / "model" if args.eval_only else args.checkpoint, use_fast=True
    )
    is_qa = args.model == "bert-qa"
    is_biaffine = is_qa and (args.span_mode == "biaffine" or args.dialog_aware)
    is_dialog = is_qa and args.dialog_aware
    kind = (
        "dialog"
        if is_dialog
        else ("biaffine" if is_biaffine else ("mt" if is_qa and args.answer_head else "standard"))
    )
    mt_path = args.output / "model" / "mtqa.pt"

    def build_model():
        if is_dialog:
            return DialogueAwareBiaffineQA(
                args.checkpoint,
                args.biaffine_dim,
                args.length_emb,
                speaker=True,
                turn=args.turn_emb,
                vertical=args.vertical_emb,
            )
        if is_biaffine:
            return BiaffineQA(args.checkpoint, args.biaffine_dim, args.length_emb)
        if is_qa and args.answer_head:
            return MultiTaskQA(args.checkpoint)
        if is_qa:
            return AutoModelForQuestionAnswering.from_pretrained(args.checkpoint)
        return AutoModelForSequenceClassification.from_pretrained(args.checkpoint, num_labels=1)

    if args.eval_only:
        if is_qa and mt_path.exists():
            saved = torch.load(mt_path, weights_only=False)
            saved_kind = saved.get("kind", "mt")
            if saved_kind == "dialog":
                model = DialogueAwareBiaffineQA(
                    saved["checkpoint"],
                    saved.get("dim", 128),
                    saved.get("length_emb", False),
                    speaker=True,
                    turn=saved.get("turn_emb", False),
                    vertical=saved.get("vertical_emb", False),
                )
            elif saved_kind == "biaffine":
                model = BiaffineQA(saved["checkpoint"], saved.get("dim", 128), saved.get("length_emb", False))
            elif saved_kind == "mt":
                model = MultiTaskQA(saved["checkpoint"])
            else:
                model = AutoModelForQuestionAnswering.from_pretrained(args.output / "model")
            model.load_state_dict(saved["state_dict"])
        else:
            model_cls = AutoModelForQuestionAnswering if is_qa else AutoModelForSequenceClassification
            model = model_cls.from_pretrained(args.output / "model")
        extra = {}
    else:
        if is_qa:
            model = build_model()
            examples, _ = qa_examples(tokenizer, train, args.max_length, training=True)
            extra = {"train_windows": len(examples), "span_mode": args.span_mode}
        else:
            model = build_model()
            examples = cross_examples(tokenizer, train, CandidateData.from_chats(train), args.max_length)
            extra = {"train_candidates": len(examples)}
        model.to(device)
        val_log = []
        epoch_states = []
        on_epoch_end = None
        if is_qa:
            positives = [chat for chat in val if chat.target != NONE]
            val_batches = loader(
                tokenizer,
                qa_examples(tokenizer, positives, args.max_length, training=True)[0],
                args.batch_size,
            )
            pos_loss = (
                (lambda out, meta: biaffine_loss(out, meta, args.max_answer_tokens))
                if is_biaffine
                else qa_loss
            )

            def on_epoch_end(epoch):
                model.eval()
                losses = []
                with (
                    torch.inference_mode(),
                    torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16),
                ):
                    for inputs, metadata in val_batches:
                        losses.append(pos_loss(model(**inputs.to(device)), metadata).item())
                model.train()
                val_log.append((epoch, sum(losses) / max(1, len(losses))))
                # Состояние каждой эпохи — кандидат на финальную модель:
                # переобучение наступает раньше конца обучения (см. val_pos_loss).
                epoch_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                print(f"epoch {epoch}: val_pos_loss={val_log[-1][1]:.4f}", flush=True)

        loss_fn = cross_loss
        if is_qa:
            if args.global_dialog:
                loss_fn = lambda out, meta: global_dialog_loss(out, meta, args.max_answer_tokens, is_biaffine)
            elif is_biaffine:
                loss_fn = lambda out, meta: biaffine_loss(out, meta, args.max_answer_tokens)
            elif args.answer_head:
                loss_fn = make_multitask_loss(args.lambda_answer)
            else:
                loss_fn = qa_loss
        train_loader = loader(tokenizer, examples, args.batch_size, shuffle=True)
        if is_qa and args.global_dialog:
            sampler = list(dialog_batch_sampler(examples, args.batch_size, args.seed))
            train_loader = DataLoader(examples, batch_sampler=sampler, collate_fn=train_loader.collate_fn)
        train_log = fit(model, train_loader, args, device, loss_fn, on_epoch_end)
        del examples
        with (args.output / "train_log.csv").open("w", encoding="utf-8") as file:
            file.write("step,epoch,train_loss\n")
            for row in train_log:
                file.write(f"{row[0]},{row[1]},{row[2]:.6f}\n")
            file.write("\nepoch,val_pos_loss\n")
            for row in val_log:
                file.write(f"{row[0]},{row[1]:.6f}\n")
        if is_qa and epoch_states:
            # Выбор лучшей эпохи (фаза A1): пороги с calibration, критерий — dev macro-F1.
            # Val в выборе не участвует — только итоговый отчёт.
            best_f1, best_state, best_epoch = -1.0, None, 0
            for k, state in enumerate(epoch_states, 1):
                model.load_state_dict(state)
                cal_guess, _ = score_qa_split(model, tokenizer, calibration, args, device, is_biaffine)
                dev_guess, _ = score_qa_split(model, tokenizer, dev, args, device, is_biaffine)
                f1 = macro_f1_with_thresholds(dev, dev_guess, calibrate(calibration, cal_guess))
                print(f"epoch {k}: selected dev macro-F1={f1:.4f}", flush=True)
                if f1 > best_f1:
                    best_f1, best_state, best_epoch = f1, state, k
            model.load_state_dict(best_state)
            extra["selected_epoch"] = best_epoch
        if is_qa and kind != "standard":
            mt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "kind": kind,
                    "state_dict": model.state_dict(),
                    "checkpoint": args.checkpoint,
                    "dim": args.biaffine_dim,
                    "length_emb": args.length_emb,
                    "turn_emb": args.turn_emb,
                    "vertical_emb": args.vertical_emb,
                },
                mt_path,
            )
        else:
            model.save_pretrained(args.output / "model")
        tokenizer.save_pretrained(args.output / "model")
    model.to(device)

    guesses = []
    for split, name in zip((calibration, val, test), ("cal", "val", "test")):
        if is_qa:
            guess, rows = score_qa_split(model, tokenizer, split, args, device, is_biaffine)
            guesses.append(guess)
            write_score_rows(args.output / f"cand_scores_{name}.csv", rows)
        else:
            data = CandidateData.from_chats(split, name)
            examples = cross_examples(tokenizer, split, data, args.max_length)
            outputs = predict(model, loader(tokenizer, examples, args.batch_size), device)
            scores = [score for output, _ in outputs for score in output.logits[:, 0].tolist()]
            guesses.append(list(data.best(iter(scores))))
            rows = []
            cursor = iter(scores)
            for chat, candidates in zip(split, data.candidates, strict=True):
                rows.extend((chat.chat_id, candidate.answer, float(next(cursor))) for candidate in candidates)
                rows.append((chat.chat_id, NONE, 0.0))
            write_score_rows(args.output / f"cand_scores_{name}.csv", rows)
            if split is val:
                extra["val_candidate_recall"] = data.coverage(val)
    return guesses, extra
