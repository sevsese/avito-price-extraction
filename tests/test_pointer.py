import torch

from price_qa.pointer import PricePointer


def test_pointer_starts_at_b2_and_handles_empty_chats():
    model = PricePointer(8, hidden=4)
    base = torch.tensor([[3.0, 1.0, 2.0, 2.0, -torch.inf], [-torch.inf] * 5])
    valid = base.isfinite()
    messages = torch.tensor([[0, 0, 0, 1, -1], [-1] * 5])
    starts = torch.tensor([[1, 1, 4, 7, -1], [-1] * 5])
    logits = model(torch.randn(2, 5, 8), torch.zeros_like(base), base, valid, messages, starts)
    torch.testing.assert_close(logits[:, 1:], base)
    torch.testing.assert_close(logits[:, 0], torch.zeros(2))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 0]))
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    for step in [model.message, model.start, model.end]:
        assert step.score.weight.grad.abs().sum() > 0


def test_end_pointer_preserves_parent_mass_and_candidate_order_invariance():
    torch.manual_seed(42)
    model = PricePointer(8, hidden=4).eval()
    inputs = [
        torch.randn(1, 4, 8),
        torch.zeros(1, 4),
        torch.tensor([[1.0, -1.0, 3.0, 2.0]]),
        torch.ones(1, 4, dtype=torch.bool),
        torch.tensor([[0, 0, 0, 1]]),
        torch.tensor([[1, 1, 3, 5]]),
    ]
    original = model(*inputs).exp()
    torch.nn.init.normal_(model.end.score.weight)
    updated = model(*inputs).exp()
    assert not torch.allclose(original[:, 1:3], updated[:, 1:3])
    torch.testing.assert_close(original[:, 1:3].sum(), updated[:, 1:3].sum())
    torch.testing.assert_close(original[:, 3:], updated[:, 3:])
    order = torch.tensor([1, 3, 0, 2])
    permuted = model(*(x[:, order] for x in inputs)).exp()
    torch.testing.assert_close(permuted[:, 1:], updated[:, 1:][:, order])
