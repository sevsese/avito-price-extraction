"""Проверки протокола на маленьких чатах, без загрузки весов."""

from pathlib import Path

import pytest

import run_dialogue
from price_qa.common import NONE, Chat, calibrate
from scripts.full_report import crossfit, folds, macro, predict, verify


def test_model_names_preserve_checkpoint_ids():
    assert run_dialogue.model_id("biaffine-turn-transformer-memory") == "D5"
    for name, key in run_dialogue.MODEL_IDS.items():
        assert run_dialogue.model_id(name) == run_dialogue.model_id(key) == key


@pytest.mark.parametrize("mode", run_dialogue.AUGMENTATIONS)
def test_augmentation_switches(tmp_path, monkeypatch, mode):
    from price_qa import dialogue_model

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_dialogue, "read_chats", lambda path: [chat(1, "100")])

    def check(args, train, dev, cal, val, test):
        assert args.experiment == "D5"
        assert len(train) == (1 if mode in ("none", "neutral") else 481)
        assert args.neutral == (mode in ("neutral", "both", "both-state"))
        assert args.state == mode.endswith("-state")
        assert args.output == Path("runs/augmentation") / f"{mode}-s137"
        return ([("100", 1)],) * 3, {}

    monkeypatch.setattr(dialogue_model, "train_dialogue", check)
    run_dialogue.run("D5", 137, full_train=True, augmentation=mode)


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
    run_dialogue.run(exp, 137, full_train=True)
    answer = Path(f"runs/full_train/{exp}-s137/answer.csv")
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
