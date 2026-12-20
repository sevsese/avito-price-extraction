import torch
from transformers import BertConfig, BertModel

from price_qa.token_pointer import TokenPointerQA, pointer_loss, training_windows


def tiny_pointer():
    torch.manual_seed(42)
    encoder = BertModel(
        BertConfig(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
        )
    )
    return TokenPointerQA(encoder, max_answer_tokens=2, dim=8).eval()


def test_normalized_paths_mask_and_duplicate_gold():
    model = tiny_pointer()
    # CLS, вопрос, три токена покупателя, продавец, следующая реплика покупателя.
    turns = torch.tensor([[0, 0, 1, 1, 1, 0, 2]])
    tokens = torch.arange(7).unsqueeze(0)
    out = model(turns, input_ids=tokens)
    scores = out.scores[0]
    allowed = {(0, 0), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (6, 6)}
    assert set(map(tuple, scores.isfinite().nonzero().tolist())) == allowed
    torch.testing.assert_close(scores[1:].exp().sum(), torch.tensor(1.0))
    torch.testing.assert_close(scores[0, 0], -out.presence_logits[0])
    pairs = [(2, 3), (6, 6)]
    loss = pointer_loss(out, [(0, 0, [], pairs, True)])
    expected = -out.presence_logits[0].sigmoid().log() - torch.logaddexp(scores[2, 3], scores[6, 6])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for weight in [
        model.encoder.embeddings.word_embeddings.weight,
        model.answer[1].weight,
        model.message_score.weight,
        model.start_score.weight,
        model.update.weight_ih,
        model.end_score.weight,
    ]:
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0


def test_no_buyer_and_windows_without_gold():
    model = tiny_pointer()
    out = model(torch.zeros(1, 5, dtype=torch.long), input_ids=torch.arange(5).unsqueeze(0))
    assert out.scores.isfinite().sum() == 1
    examples = [
        ({}, (0, 0, [], [], False, [])),
        ({}, (1, 0, [], [], True, [])),
        ({}, (2, 0, [], [(1, 3)], True, [])),
    ]
    assert list(training_windows(examples, 2)) == examples[:1]
    loss = pointer_loss(out, [examples[0][1]])
    torch.testing.assert_close(loss, torch.nn.functional.softplus(out.presence_logits[0]))
    loss.backward()
    assert model.answer[1].weight.grad.isfinite().all()
