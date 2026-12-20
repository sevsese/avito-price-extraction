"""Указатель на реплику, начало и конец среди фрагментов замороженного B2."""

import torch
from torch import nn


def group_logsumexp(scores, same_group):
    """Для каждого листа дерева суммируем массу всех листьев с тем же префиксом."""
    return scores[:, None, :].masked_fill(~same_group, -torch.inf).logsumexp(-1)


class PointerStep(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.key = nn.Linear(hidden, hidden)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.score = nn.Linear(hidden, 1, bias=False)
        # До обучения вероятности всех путей совпадают с softmax исходных оценок B2.
        nn.init.zeros_(self.score.weight)

    def forward(self, keys, query):
        return self.score(torch.tanh(self.key(keys) + self.query(query))).squeeze(-1)


class PricePointer(nn.Module):
    """Точное декодирование всех путей без жадного отсечения реплик или начал."""

    def __init__(self, input_size, hidden=96):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(input_size + 1, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1)
        )
        self.message = PointerStep(hidden)
        self.start = PointerStep(hidden)
        self.end = PointerStep(hidden)
        self.update = nn.GRUCell(hidden, hidden)

    def advance(self, keys, query):
        return self.update(keys.flatten(0, 1), query.expand_as(keys).flatten(0, 1)).view_as(keys)

    def forward(self, features, margin_z, margins, valid, message_ids, starts):
        # Пустые слоты образуют одно техническое поддерево с конечными логитами.
        # Маски отделяют его от реальных путей, даже если координаты совпадают.
        same_message = message_ids[:, :, None] == message_ids[:, None, :]
        same_message &= valid[:, :, None] == valid[:, None, :]
        same_start = same_message & (starts[:, :, None] == starts[:, None, :])
        base = margins.masked_fill(~valid, -1e4)
        x = self.encode(torch.cat([features, margin_z.unsqueeze(-1)], dim=-1))
        query = x.masked_fill(~valid.unsqueeze(-1), 0).sum(1, keepdim=True)
        query = query / valid.sum(1).clamp_min(1)[:, None, None]

        # Одинаковые префиксы получают один вектор и одну оценку на каждом шаге.
        def pool(group):
            weights = base[:, None, :].masked_fill(~group, -torch.inf).softmax(-1)
            return weights @ x

        message_keys = pool(same_message)
        start_keys = pool(same_start)
        message_score = group_logsumexp(base, same_message) + self.message(message_keys, query)
        query = self.advance(message_keys, query)
        start_score = group_logsumexp(base, same_start) + self.start(start_keys, query)
        query = self.advance(start_keys, query)
        end_score = base + self.end(x, query)

        # Логарифм P(реплика)/P(NONE) + log P(начало|реплика) + log P(конец|начало).
        # Сумма по всем листьям одного начала даёт ровно его вероятность.
        start_mass = group_logsumexp(start_score - same_start.sum(-1).log(), same_message)
        scores = message_score + (start_score - start_mass)
        scores = scores + (end_score - group_logsumexp(end_score, same_start))
        none = scores.new_zeros(len(scores), 1)
        return torch.cat([none, scores.masked_fill(~valid, -torch.inf)], dim=1)
