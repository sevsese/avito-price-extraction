"""Создать таблицу проведённых запусков из сохранённых metrics.json."""

import csv
import json
from pathlib import Path


def row(name, metrics):
    scores = metrics.get("by_vertical", metrics.get("vertical_f1"))
    result = {"run": name, "macro_f1": metrics["macro_f1"]}
    for category in ("Goods", "Realty", "Services", "Transport"):
        value = scores[category]
        result[category] = value["f1"] if isinstance(value, dict) else value
    return result


def main():
    root = Path("runs")
    files = [
        *root.glob("*/metrics.json"),
        *root.glob("dst/*/metrics.json"),
        root / "ensemble-joint/equal/metrics.json",
    ]
    results = []
    for path in sorted(files):
        name = path.parent.relative_to(root).as_posix()
        if name.startswith("smoke-") or not path.exists() or name in {"final", "ensemble-final"}:
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if name == "pointer":
            results.extend(row("pointer/" + k, v) for k, v in data["val"].items())
        elif "macro_f1" in data:
            results.append(row(name, data))
    if not results:
        raise SystemExit("Нет результатов для сводки")
    with Path("docs/history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results), "runs")


if __name__ == "__main__":
    main()
