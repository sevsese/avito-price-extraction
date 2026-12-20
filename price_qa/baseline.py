"""CatBoost-бейзлайн: классификация кандидатов генератора по табличным признакам."""

from dataclasses import dataclass

from price_qa.candidates import extract, features
from price_qa.common import NONE, write_score_rows


@dataclass
class CandidateData:
    candidates: list
    rows: list
    labels: list
    weights: list
    name: str = ""

    @classmethod
    def from_chats(cls, chats, name=""):
        data = cls([], [], [], [], name)
        for chat in chats:
            candidates = extract(chat)
            data.candidates.append(candidates)
            data.rows.extend(features(chat, candidates))
            data.labels.extend(cand.answer == chat.target for cand in candidates)
            data.weights.extend([1 / max(1, len(candidates))] * len(candidates))
        return data

    def coverage(self, chats):
        positives = [
            any(cand.answer == chat.target for cand in candidates)
            for chat, candidates in zip(chats, self.candidates, strict=True)
            if chat.target != NONE
        ]
        return sum(positives) / max(1, len(positives))

    def best(self, scores):
        scores = iter(scores)
        for candidates in self.candidates:
            yield max(
                ((cand.answer, float(next(scores))) for cand in candidates),
                key=lambda pair: pair[1],
                default=(NONE, float("-inf")),
            )


def run_catboost(args, train, dev, calibration, val, test):
    import pandas as pd
    from catboost import CatBoostClassifier, Pool

    train_data, cal_data, val_data, test_data = (
        CandidateData.from_chats(chats, name)
        for chats, name in zip((train, calibration, val, test), ("train", "cal", "val", "test"))
    )
    categorical = ["vertical", "prev_word", "next_word"]
    model = CatBoostClassifier(
        iterations=args.iterations,
        depth=6,
        learning_rate=0.1,
        random_seed=args.seed,
        thread_count=args.threads,
        verbose=100,
        allow_writing_files=False,
    )
    if args.eval_only:
        model.load_model(str(args.output / "model.cbm"))
    else:
        model.fit(
            Pool(
                pd.DataFrame(train_data.rows),
                train_data.labels,
                cat_features=categorical,
                weight=train_data.weights,
            )
        )
        model.save_model(str(args.output / "model.cbm"))
    guesses = []
    for chats, data in zip((calibration, val, test), (cal_data, val_data, test_data)):
        scores = model.predict_proba(pd.DataFrame(data.rows))[:, 1] if data.rows else []
        guesses.append(list(data.best(scores)))
        dump_candidate_scores(args.output, chats, data, scores)
    return guesses, {"val_candidate_recall": val_data.coverage(val)}


def dump_candidate_scores(output, chats, data, scores):
    rows = []
    cursor = iter(scores)
    for chat, candidates in zip(chats, data.candidates, strict=True):
        # NONE pseudo-score for a probability-based model: 1 - max candidate proba.
        none_score = 1.0
        for candidate in candidates:
            score = float(next(cursor))
            none_score = min(none_score, 1.0 - score)
            rows.append((chat.chat_id, candidate.answer, score))
        rows.append((chat.chat_id, NONE, none_score))
    write_score_rows(output / f"cand_scores_{data.name}.csv", rows)
