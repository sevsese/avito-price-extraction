"""Проверки протокола на маленьких чатах, без загрузки весов."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run_dialogue
from price_qa.common import NONE, Chat, calibrate
from scripts.full_report import crossfit, folds, macro, predict, verify


def test_model_names_preserve_checkpoint_ids():
    assert run_dialogue.model_id("biaffine-turn-transformer-memory") == "D5"
    for name, key in run_dialogue.MODEL_IDS.items():
        assert run_dialogue.model_id(name) == run_dialogue.model_id(key) == key


@pytest.mark.parametrize("name", ["biaffine-consistency", "D2"])
def test_retired_training_mode(name):
    with pytest.raises(argparse.ArgumentTypeError):
        run_dialogue.model_id(name)


def test_memory_training_keeps_standard_collator(monkeypatch, tmp_path):
    from price_qa import dialogue_model as dm

    args = SimpleNamespace(
        seed=137,
        device="cpu",
        experiment="D5",
        checkpoint="local",
        max_length=256,
        full_train=True,
        batch_size=8,
        output=tmp_path,
    )
    monkeypatch.setattr(dm, "torch", Mock())
    batches = SimpleNamespace(collate_fn=object())
    original = batches.collate_fn
    monkeypatch.setattr(dm, "AutoTokenizer", Mock())
    monkeypatch.setattr(dm, "build", Mock())
    monkeypatch.setattr(dm, "qa_examples", Mock(return_value=([], [])))
    monkeypatch.setattr(dm, "loader", Mock(return_value=batches))

    class ReachedFit(Exception):
        pass

    monkeypatch.setattr(dm, "fit", Mock(side_effect=ReachedFit))
    with pytest.raises(ReachedFit):
        dm.train_dialogue(args, [], [], [], [], [])
    assert batches.collate_fn is original


@pytest.mark.parametrize("aux", [None, 0.25])
def test_dialogue_objective_uses_original_batch(monkeypatch, aux):
    from price_qa import dialogue_model

    meta = [(0, 0, [], [], False, [])]
    out = SimpleNamespace()
    if aux is not None:
        out.aux = aux

    def loss(output, batch, limit):
        assert output is out and batch is meta and limit == 20
        return 1.0

    monkeypatch.setattr(dialogue_model, "biaffine_loss", loss)
    assert dialogue_model.objective(out, meta) == 1.0 + (aux or 0.0)


def chat(i, target):
    return Chat(str(i), "Goods", [dict(side=True, text="500"), dict(side=False, text="за 100")], target)


@pytest.mark.parametrize("exp,extra", [("B3", 0), ("D1", 480), ("D5", 480)])
def test_all_training_rows_and_only_val_for_calibration(monkeypatch, tmp_path, exp, extra):
    from price_qa import dialogue_model

    monkeypatch.chdir(tmp_path)
    train = [chat(i, "100") for i in range(8)]
    val = [chat(9, NONE), chat(10, "100")]
    test = [chat(11, None)]
    monkeypatch.setattr(
        run_dialogue, "read_chats", lambda p: {"train": train, "val": val, "test": test}[p.stem]
    )

    def fake_fit(args, learn, dev, cal, validation, unseen):
        assert len(learn) == len(train) + extra and learn[: len(train)] == train
        assert not dev and cal is val and validation is val and unseen is test
        assert args.epochs == 2
        scores = [("100", 1), ("100", 2)]
        return (scores, scores, [("100", 1.5)]), {}

    monkeypatch.setattr(dialogue_model, "train_dialogue", fake_fit)
    old_metrics = Path("runs/full_train/D5-s137/metrics.json")
    old_metrics.parent.mkdir(parents=True)
    old_metrics.write_text("{}", encoding="utf-8")
    run_dialogue.run(exp, 137, full_train=True)
    assert old_metrics.read_text(encoding="utf-8") == "{}"
    name = "biaffine-turn-transformer-memory" if exp == "D5" else exp
    answer = Path(f"runs/full_train/{name}-s137/answer.csv")
    assert answer.read_bytes() == b"chat_id,target_price\n11,NONE\n"


def test_threshold_ties_and_stratified_folds():
    data = [chat(i, "100" if i % 2 else NONE) for i in range(20)]
    scores = [("100", int(i % 2)) for i in range(20)]
    assert sorted(i for fold in folds(data) for i in fold) == list(range(20))
    assert macro(data, crossfit(data, scores)) == 1
    tied = [("100", 1)] * 20
    assert macro(data, predict(data, tied, calibrate(data, tied))) == pytest.approx(2 / 3)


def test_no_seller_span(tmp_path):
    (tmp_path / "answer.csv").write_text("chat_id,target_price\n1,500\n")
    with pytest.raises(ValueError, match="chat_id=1"):
        verify(tmp_path, "answer.csv", [chat(1, None)], [("500", 2)], {"Goods": 1})
