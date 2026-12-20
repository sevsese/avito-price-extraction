"""Парный анализ серий протокола v2 из docs/EXPERIMENTS.md."""

import json
import statistics as st
from pathlib import Path

SEEDS = ["42", "137", "3407"]

GROUPS = [
    ("Фаза B: Joint Span / Biaffine", "B0", None),
    ("  B2 — Biaffine d=64", "B2", "B0"),
    ("  B3 — Biaffine d=128", "B3", "B0"),
    ("  N1 — Biaffine d=128 + числа", "bert-numeric", "B3"),
    ("  B4 — + эмбеддинг длины", "B4", "B0"),
    ("Ветка SberQuAD", "SB2", "B2"),
    ("Фаза F: Global Dialogue QA", "F2", "B2"),
    ("Фаза D: + speaker", "D1", "B2"),
    ("Фаза D: + turn", "D2", "B2"),
    ("Фаза D: + vertical", "D3", "B2"),
]


def load(prefix, seed):
    path = Path(f"runs/{prefix}-s{seed}") / "metrics.json"
    return json.load(open(path, encoding="utf-8")) if path.exists() else None


def main():
    print(f"{'серия':38s} {'mean ± σ':16s} {'d̄ ± σd':18s} {'посевы'}")
    for label, prefix, base_prefix in GROUPS:
        vals, marks = [], []
        diffs = []
        for seed in SEEDS:
            m = load(prefix, seed)
            if not m:
                marks.append("—")
                continue
            vals.append(m["macro_f1"])
            marks.append(f"{m['macro_f1']:.3f}")
            if base_prefix:
                b = load(base_prefix, seed)
                if b:
                    diffs.append(m["macro_f1"] - b["macro_f1"])
        mean_sd = (
            f"{st.mean(vals):.4f} ±{st.stdev(vals):.4f}"
            if len(vals) > 1
            else (f"{vals[0]:.4f}" if vals else "—")
        )
        if len(diffs) > 1:
            pair = f"{st.mean(diffs):+.4f} ±{st.stdev(diffs):.4f}"
        elif diffs:
            pair = f"{diffs[0]:+.4f}"
        else:
            pair = "—"
        print(f"{label:38s} {mean_sd:16s} {pair:18s} {' '.join(marks)}")

    b2_all = [load("B2", s)["macro_f1"] for s in SEEDS] + [
        load("B2", s)["macro_f1"] for s in ["2025", "777"] if load("B2", s)
    ]
    if len(b2_all) > 2:
        print(f"\nB2 на {len(b2_all)} seed'ах: {st.mean(b2_all):.4f} ±{st.stdev(b2_all):.4f}")

    print("\nДиагностика A3 победителя (B2, среднее по 3 seed'ам):")
    keys = [
        "top5_span_recall",
        "positive_em",
        "start_accuracy",
        "end_accuracy",
        "answerability_macro_f1",
        "single_window_f1",
        "multi_window_f1",
        "token_boundary_coverage",
    ]
    for key in keys:
        values = [load("B2", s)["qa_diagnostics"][key] for s in SEEDS]
        print(f"  {key:26s} {st.mean(values):.4f}")


if __name__ == "__main__":
    main()
