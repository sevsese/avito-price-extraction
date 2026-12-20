from price_qa.common import NONE, Chat
from scripts.hetero_rank import dataset, group


def test_joint_candidates_and_target_independence():
    chat = Chat("1", "Goods", [{"side": False, "text": "за 100 или 110?"}], "100")
    tables = [{"100": 3.0, "110": 2.0}, {"110": 6.0}, {}, {"100": 1.0}, {"110": 0.9}]
    rows = dict(group(chat, tables))
    assert list(rows) == [NONE, "100", "110"]
    assert rows["110"]["votes"] == 2
    assert rows["100"]["cat_rank"] == 99
    assert rows["100"]["b2_delta"] == 0
    assert rows["110"]["cat_score"] > 2
    chat.target = NONE
    assert dict(group(chat, tables)) == rows


def test_oof_skips_unavailable_gold_and_preserves_duplicates():
    a = Chat("x", "Services", [], "90")
    b = Chat("x", "Services", [], NONE)
    missing = Chat("y", "Goods", [], "12")
    tables = [{"90": 1.0}] + [{} for _ in range(4)]
    stream = [(a, tables), (missing, tables), (b, tables)]
    pool, names = dataset(stream, training=True)
    assert len(names) == 2
    assert list(pool.get_label()) == [0, 1, 1, 0]
    assert pool.get_group_id_hash()[0] != pool.get_group_id_hash()[2]
    assert len(dataset(stream)[1]) == 3
