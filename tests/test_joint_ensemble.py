import numpy as np

from price_qa.common import NONE, Chat
from scripts.export_joint_scores import layout
from scripts.joint_ensemble import centered, decide, metrics, winners


def test_shared_second_choice_and_vertical_threshold():
    chats = [Chat("1", "Goods", [], "40"), Chat("2", "Realty", [], NONE)]
    cfg = {
        "Goods": {"weights": [0.25, 0.25, 0.5], "threshold": 0.0},
        "Realty": {"weights": [0.25, 0.25, 0.5], "threshold": 5.0},
    }
    scores = np.tile([[6, 0, 0, 4], [0, 6, 0, 4], [0, 0, 6, 4]], (1, 2))
    starts = [0, 4, 8]
    margins = centered(chats, starts, scores, cfg)
    g = winners(starts, ["10", "20", "30", "40"] * 2, margins)
    assert g == [("40", 4.0), ("40", -1.0)]
    assert decide(g) == ["40", NONE]
    assert metrics(chats, decide(g))["correct"] == 1


def test_layout_repeats_no_seller_or_cross_turn():
    examples = [({}, (0, 0, [-1, 0, -1, 1], [(0, 0), (0, 2), (3, 5), (6, 8)]))]
    starts, strings, indices = layout(examples * 2, ["10 50 10", ""])
    assert starts.tolist() == [0, 1, 1]
    assert strings == ["10"]
    assert indices[0][-1].tolist() == indices[1][-1].tolist() == [0, 0]
    assert decide(winners(starts, strings, np.array([1.0]))) == ["10", NONE]
