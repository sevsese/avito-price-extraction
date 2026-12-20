from types import SimpleNamespace

import torch
from transformers import BertConfig, BertModel

from price_qa.bert import biaffine_loss, qa_contexts
from price_qa.common import Chat
from price_qa.numqa import FEATURES, NumericalQA, numeric_mentions, numqa_loss, prepare_numeric


def test_mentions_use_all_buyer_turns_without_labels():
    chat = Chat(
        "a",
        "Goods",
        [
            {"side": False, "text": "за 15к"},
            {"side": True, "text": "только 30000"},
            {"side": False, "text": "17000"},
        ],
        "17000",
    )
    text = qa_contexts([chat])[1][0]
    rows = numeric_mentions(chat)
    chat.target = "NONE"
    assert numeric_mentions(chat) == rows
    features = {text[a:b]: f for a, b, f in rows}
    assert set(features) == {"15", "15к", "17000"}
    assert features["17000"][3] and features["17000"][8]
    assert not features["15к"][3]
    assert features["15"][7] == 0.2
    # Только последняя реплика попала в окно, но сравнение с первой сохранилось.
    start = text.index("17000")
    meta = (0, 0, [-1, 1], [(0, 0), (start, start + 5)])
    tok = SimpleNamespace(model_input_names=["input_ids"])
    item, _ = prepare_numeric(tok, [chat], [({"input_ids": [1, 2]}, meta)])[0]
    assert item["numeric"].shape == (1, FEATURES + 2)
    assert item["numeric"][0, 10] == 1


def test_loss_excludes_gold_duplicates_seller_cross_turn_none_and_long_spans():
    scores = torch.full((1, 7, 7), 100.0)
    scores[0, 0, 0] = 50
    scores[0, 1, 1], scores[0, 5, 5] = 5, 6
    scores[0, 1, 2], scores[0, 2, 3] = 7, 4
    scores[0, 2, 2], scores[0, 3, 3] = 2, 3
    scores[0, 4, 4] = 1
    out = SimpleNamespace(
        scores=scores.requires_grad_(),
        presence_logits=torch.zeros(1),
        turns=torch.tensor([[0, 1, 1, 1, 2, 3, 0]]),
    )
    meta = [(0, 0, [-1, 0, 0, 0, 1, 2, -1], [(1, 1), (5, 5)], True)]
    base = biaffine_loss(out, meta, 2)
    torch.testing.assert_close(numqa_loss(out, meta, 2, 0, 0), base)
    # 1 + 7 - 6 = 2. CLS и недопустимые пары имеют больший логит.
    rank = numqa_loss(out, meta, 2, 0, 1) - base
    torch.testing.assert_close(rank, torch.tensor(2.0))
    rank.backward()
    assert scores.grad[0, 1, 2] == 1 and scores.grad[0, 5, 5] == -1


def test_no_negatives_unanswerable_and_skipped_window():
    out = SimpleNamespace(
        scores=torch.zeros(3, 2, 2, requires_grad=True),
        presence_logits=torch.zeros(3, requires_grad=True),
        turns=torch.tensor([[0, 1], [0, 0], [0, 1]]),
    )
    meta = [(0, 0, [-1, 0], [(1, 1)], True), (1, 0, [-1, -1], [], False), (2, 0, [-1, 0], [], True)]
    loss = numqa_loss(out, meta, lambda_answer=1)
    torch.testing.assert_close(loss, torch.tensor(2.0).log() * 1.5)
    loss.backward()
    assert out.scores.grad.isfinite().all() and out.scores.grad[2].abs().sum() == 0
    torch.testing.assert_close(out.presence_logits.grad, torch.tensor([-0.25, 0.25, 0.0]))


def test_numerical_qa_joint_gradients_and_padding(monkeypatch):
    torch.manual_seed(42)
    encoder = BertModel(
        BertConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
        )
    )
    monkeypatch.setattr("price_qa.bert.AutoModel.from_pretrained", lambda _: encoder)
    model = NumericalQA("tiny", dim=8).eval()
    tokens = torch.tensor([[1, 2, 3], [1, 4, 5]])
    turns = torch.tensor([[0, 1, 1], [0, 1, 1]])
    num = torch.zeros(2, 1, FEATURES + 2)
    num[0, 0] = 1
    out = model(num, turns, input_ids=tokens)
    no_numbers = model(num[:, :0], turns, input_ids=tokens)
    torch.testing.assert_close(out.scores[1], no_numbers.scores[1])
    torch.testing.assert_close(out.scores[:, 0, 0], no_numbers.scores[:, 0, 0])
    assert out.scores[0, 1, 1] != no_numbers.scores[0, 1, 1]
    meta = [(0, 0, [-1, 0, 0], [(1, 1)], True), (1, 0, [-1, 0, 0], [], False)]
    numqa_loss(out, meta).backward()
    for weight in [
        encoder.embeddings.word_embeddings.weight,
        model.U,
        model.numbers[0].weight,
        model.presence[1].weight,
        model.context.weight,
    ]:
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0


def test_numeric_only_preserves_cls_and_trains_with_original_biaffine_loss(monkeypatch):
    torch.manual_seed(42)
    encoder = BertModel(
        BertConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
        )
    )
    monkeypatch.setattr("price_qa.bert.AutoModel.from_pretrained", lambda _: encoder)
    model = NumericalQA("tiny", dim=8, numeric_only=True).eval()
    assert not any(k.startswith("presence.") for k in model.state_dict())
    tokens = torch.tensor([[1, 2, 3], [1, 4, 5]])
    turns = torch.tensor([[0, 1, 1], [0, 1, 1]])
    num = torch.zeros(2, 1, FEATURES + 2)
    num[0, 0] = 1
    out = model(num, turns, input_ids=tokens)
    base = model._score_from(encoder(input_ids=tokens).last_hidden_state)
    assert not hasattr(out, "presence_logits")
    assert (out.scores != base).nonzero().tolist() == [[0, 1, 1]]
    meta = [(0, 0, [-1, 0, 0], [(1, 1)], True), (1, 0, [-1, 0, 0], [], False)]
    loss = biaffine_loss(out, meta)
    expected = out.scores[:, [0, 1, 1, 2], [0, 1, 2, 2]].logsumexp(1)
    torch.testing.assert_close(loss, (expected - out.scores[[0, 1], [1, 0], [1, 0]]).mean())
    loss.backward()
    for weight in [
        encoder.embeddings.word_embeddings.weight,
        model.U,
        model.numbers[0].weight,
        model.bonus.weight,
        model.context.weight,
    ]:
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0


def test_paired_comparison_uses_same_chats():
    import numpy as np

    from scripts.compare_numqa import paired_interval, summarize

    chats = [
        Chat(str(i), v, [{"side": False, "text": "100"}], "100") for i, v in enumerate(["Goods", "Transport"])
    ]
    correct = np.array(["100", "100"])
    wrong = np.array(["NONE", "200"])
    result = summarize(chats, wrong, correct)
    assert result["fixed"] == 2 and result["broken"] == 0
    assert result["B3"]["missed"] == result["B3"]["wrong_price"] == 1
    assert result["NumQA"]["digit_turns_1"] == [2, 2]
    assert result["bootstrap_95"] == [1.0, 1.0]
    assert paired_interval(np.array(["a", "a"]), correct, wrong, wrong, repeats=100) == [0.0, 0.0]
