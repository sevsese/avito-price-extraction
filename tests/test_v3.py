"""Тесты плана V3 (раздел 7 плана). Синтетические чаты, tiny-модель, CPU."""

from pathlib import Path

import numpy as np
import pytest
import torch

from price_qa.common import NONE
from price_qa.v3core import (
    CacheDataset,
    RankerHead,
    dedup_candidates,
    diagnostics,
    export_candidates,
    head_loss,
    load_cache,
    macro_f1,
    make_folds,
    r0_guesses,
    save_cache,
)

TINY = "cointegrated/rubert-tiny2"
DEVICE = torch.device("cpu")


class Args:
    max_length = 128
    batch_size = 4


class Chat:
    def __init__(self, chat_id, vertical, messages, target):
        self.chat_id, self.vertical = chat_id, vertical
        self.messages = [{"side": s, "text": t} for s, t in messages]
        self.target = target


def tiny_model():
    from price_qa.bert import BiaffineQA

    torch.manual_seed(0)
    model = BiaffineQA(TINY, dim=32)
    model.eval()
    return model


def tiny_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TINY)


def export(model, tok, chats, top_k=10):
    return export_candidates(model, tok, chats, Args(), DEVICE, top_k=top_k, tag="test")


def cand(text, margin, msg=0, cs=0, ce=0, window=0, vecs=None):
    return {
        "text": text,
        "margin": margin,
        "message_id": msg,
        "cs": cs,
        "ce": ce,
        "window": window,
        "repeats": 1,
        "vecs": vecs if vecs is not None else np.zeros(8),
    }


def test_two_surface_forms_are_distinct_strings():
    per_chat = [[cand("12,5к", 5.0, cs=10, ce=15), cand("12 500", 4.0, cs=19, ce=25)]]
    merged = dedup_candidates(per_chat, 10)
    assert [c["text"] for c in merged[0]] == ["12,5к", "12 500"]  # две разные строки
    assert len({c["text"] for c in merged[0]}) == 2  # без дублей по тексту


def test_same_price_two_windows_and_messages_one_string():
    per_chat = [
        [
            cand("10к", 3.0, msg=0, cs=4, ce=7, window=0),
            cand("10к", 5.0, msg=2, cs=810, ce=813, window=2),  # то же число, другая реплика
            cand("10к", 4.0, msg=0, cs=4, ce=7, window=1),  # то же вхождение, другое окно
            cand("8к", 2.0, msg=1, cs=20, ce=22, window=0),
            cand("8к", 1.0, msg=1, cs=20, ce=22, window=3),  # повтор вхождения во 2-м окне
        ]
    ]
    merged = dedup_candidates(per_chat, 10)
    texts = [c["text"] for c in merged[0]]
    assert texts.count("10к") == 1
    winner = merged[0][texts.index("10к")]
    assert winner["margin"] == 5.0 and winner["message_id"] == 2
    eight = merged[0][texts.index("8к")]
    assert eight["margin"] == 2.0 and eight["repeats"] == 2


def test_local_indices_do_not_merge_across_windows():
    per_chat = [
        [
            cand("5к", 3.0, msg=0, cs=4, ce=6, window=0),
            cand("7к", 4.0, msg=1, cs=4, ce=6, window=1),  # те же ЛОКАЛЬНЫЕ координаты, другое вхождение
        ]
    ]
    merged = dedup_candidates(per_chat, 10)
    assert len(merged[0]) == 2  # не склеились по локальным позициям
    assert {c["text"] for c in merged[0]} == {"5к", "7к"}


def test_seller_only_spans_excluded():
    chats = [Chat("c1", "Goods", [(True, "цена 5000 рублей")], NONE)]
    cands, _ = export(tiny_model(), tiny_tokenizer(), chats)
    assert cands[0] == []
    assert r0_guesses(cands)[0][0] == NONE


def test_positive_without_gold_in_topk_stays_in_denominator():
    chats = [Chat("c1", "Goods", [(False, "не скажу цифру просто дорого")], "999к")]
    cands = [[cand("дорого", 1.0), cand("не", 0.5)]]
    windows = [1]
    rows = diagnostics(chats, cands, windows, {"Goods": 0.0})
    row = rows[0]
    assert row["positives"] == 1 and row["recall@10"] == 0.0
    assert row["err_not_in_topk"] == 1


def test_none_logit_growth_does_not_promote_text():
    head = RankerHead("R1").eval()
    with torch.no_grad():
        head.mlp[-1].weight.normal_(0.05)  # иначе нулевая дельта игнорирует NONE-вектор
        head.mlp[-1].bias.normal_(0.05)
    b, k, h = 2, 3, 5 * 768
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(b, k, h, generator=g)
    margins = torch.tensor([[1.0, 0.5, -0.5], [0.2, 0.1, 0.0]])
    valid = torch.ones(b, k, dtype=torch.bool)
    valid[0, 2] = False
    mz = (margins - margins[valid].mean()) / margins[valid].std()
    with torch.no_grad():
        head.none_vector -= 5.0  # NONE стал «увереннее»
        l1, _ = head(feats, mz, margins, valid)
        p_text_1 = torch.softmax(l1, 1)[:, 1:].sum()
        head.none_vector += 10.0  # NONE ещё выше
        l2, _ = head(feats, mz, margins, valid)
        p_text_2 = torch.softmax(l2, 1)[:, 1:].sum()
    assert p_text_2 < p_text_1


def test_padding_invariance_eval():
    head = RankerHead("R4").eval()
    g = torch.Generator().manual_seed(1)
    feats = torch.randn(1, 6, 5 * 768, generator=g)
    margins = torch.tensor([[2.0, 1.0, 0.5, -1.0, -1.0, -1.0]])
    valid6 = torch.tensor([[True, True, True, False, False, False]])
    valid3 = valid6[:, :3].clone()
    mz6 = torch.where(valid6, (margins - 0.4) / 0.9, torch.zeros_like(margins))
    mz3 = mz6[:, :3].clone()
    with torch.no_grad():
        l6, _ = head(feats, mz6, margins, valid6)
        l3, _ = head(feats[:, :3], mz3, margins[:, :3], valid3)
    assert torch.allclose(l6[0, :4], l3[0, :4], atol=1e-5)


def test_permutation_equivariance_r4():
    head = RankerHead("R4").eval()
    g = torch.Generator().manual_seed(2)
    feats = torch.randn(1, 4, 5 * 768, generator=g)
    margins = torch.tensor([[1.5, 0.5, 1.0, 0.2]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    perm = torch.tensor([2, 0, 3, 1])
    mz = (margins - margins.mean()) / margins.std()
    with torch.no_grad():
        l, _ = head(feats, mz, margins, valid)
        lp, _ = head(feats[:, perm], mz[:, perm], margins[:, perm], valid[:, perm])
    assert torch.allclose(l[0, 1:][perm], lp[0, 1:], atol=1e-5)
    assert torch.allclose(l[0, 0], lp[0, 0], atol=1e-5)  # NONE на месте


def test_zero_delta_heads_reproduce_r0():
    chats = [
        Chat("c1", "Goods", [(False, "за 100 заберу")], "100"),
        Chat("c2", "Goods", [(False, "не продам")], NONE),
    ]
    cands, windows = export(tiny_model(), tiny_tokenizer(), chats)
    ds_dir = Path("runs/v3/test_cache")
    save_cache(ds_dir, chats, cands, windows, "tiny")
    ds = CacheDataset(ds_dir)
    in_dim = ds.features.shape[-1]
    heads = []
    for kind in ("R1", "R4", "P2"):
        head = RankerHead(kind, in_dim=in_dim).eval()
        with torch.no_grad():
            # нулевая дельта: logits = base ⇒ порядок как у R0
            head.mlp[-1].weight.zero_()
            head.mlp[-1].bias.zero_()
            if kind == "P2":
                head.v2.weight.zero_()
                head.v2.bias.zero_()
            feats = ds.features.float()
            mz = torch.where(
                ds.valid, (ds.margins - ds.margin_mean) / ds.margin_std, torch.zeros_like(ds.margins)
            )
            logits, _ = head(feats, mz, ds.margins.float(), ds.valid)
        none = logits[:, 0]
        best = logits[:, 1:].argmax(1)
        heads.append(
            [
                (ds.meta[r]["candidates"][int(best[r])]["text"], float(logits[r, int(best[r]) + 1] - none[r]))
                for r in range(2)
            ]
        )
    r0 = r0_guesses(cands)
    for got in heads:
        assert [g[0] for g in got] == [g[0] for g in r0]
        assert np.allclose([g[1] for g in got], [g[1] for g in r0], atol=1e-4)


def test_p2_gradients_flow():
    head = RankerHead("P2").train()
    g = torch.Generator().manual_seed(3)
    feats = torch.randn(4, 3, 5 * 768, generator=g)
    margins = torch.tensor([[1.0, 0.5, 0.1]] * 4)
    valid = torch.ones(4, 3, dtype=torch.bool)
    valid[3, 2] = False
    mz = (margins - 0.4) / 0.3
    opt = torch.optim.SGD(head.parameters(), lr=0.05)
    for _ in range(2):
        logits, _ = head(feats, mz, margins, valid)
        valid_ext = torch.cat([torch.ones(4, 1, dtype=torch.bool), valid], 1)
        gold = torch.zeros(4, 4, dtype=torch.bool)
        gold[torch.arange(4), torch.tensor([1, 1, 2, 0])] = True
        loss = head_loss(logits, gold, valid_ext)
        head.zero_grad()
        loss.backward()
        opt.step()
    assert head.v1.weight.grad is not None and head.v1.weight.grad.abs().sum() > 0
    assert head.gru.weight_ih.grad is not None and head.gru.weight_ih.grad.abs().sum() > 0
    assert head.v2.weight.grad is not None  # v2 обучается (нулевая инициализация — градиент есть)


def test_oof_leak_rejected():
    chats = [
        Chat("dup", "Goods", [(False, "за 100")], "100"),
        Chat("dup", "Goods", [(False, "за 200")], "200"),
        Chat("ok", "Goods", [(False, "за 300")], "300"),
    ]
    with pytest.raises(ValueError):
        make_folds(chats, 3, 2025)


def test_metric_control_example():
    class C:
        def __init__(self, v, t):
            self.vertical, self.target = v, t

    chats = [C("Goods", "100"), C("Goods", "200"), C("Goods", NONE)]
    f1, _ = macro_f1(chats, [("100", 1.0), ("999", 1.0), (NONE, 0.0)], {"Goods": 0.5})
    assert abs(f1 - 0.5) < 1e-9


def test_cache_roundtrip_without_labels(tmp_path):
    chats = [Chat("c1", "Goods", [(False, "за 500 отдадите?")], "500")]
    cands, windows = export(tiny_model(), tiny_tokenizer(), chats)
    path = tmp_path / "cache"
    save_cache(path, chats, cands, windows, "tiny")
    (path / "labels.jsonl").unlink()  # инференс без меток
    arrays, meta, labels = load_cache(path)
    assert labels == {}
    assert arrays["features"].shape[1] == max(len(c) for c in cands)
    assert meta[0]["k"] > 0
    assert all(c["cs"] < c["ce"] for c in meta[0]["candidates"])  # целостность срезов
