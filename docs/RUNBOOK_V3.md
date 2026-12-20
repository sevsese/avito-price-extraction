# RUNBOOK_V3 — проверенные команды (корень проекта, окружение neuro_clean)

Все этапы идемпотентны: `--resume` пропускает завершённые стадии.
Порядок строго последовательный: каждая команда проверяет входы предыдущих.

```powershell
# 0. Конфиг (уже создан: configs/v3.json — перенесён из плана один в один)
# 1. Аудит (inventory: runs/v3/inventory.md)
python -m scripts.run_v3 audit --config configs/v3.json

# 2. Тесты (13 штук, синтетические чаты; ОБЯЗАТЕЛЬНО до oof и перед финальной оценкой)
python -m pytest -q tests/test_v3.py

# 3. Смоук (32 синтетических чата: экспорт, кеш, метрика F1=0.5)
python -m scripts.run_v3 smoke --config configs/v3.json

# 4. Диагностика A1 (экспорт dev/cal × 3 seed B2, diagnostics.csv, decision.json)
python -m scripts.run_v3 diagnose --config configs/v3.json

# 5. OOF (3 фолд-модели B2 на train + кеши; ~30 мин GPU)
python -m scripts.run_v3 oof --config configs/v3.json --resume

# 6. Головы R1/R4/P2 (9 лёгких обучений на OOF-кеше; ~5 мин GPU)
python -m scripts.run_v3 rank --config configs/v3.json --resume

# 7. H2 — запускает сама себя только при выполнении условий §8 (126 multi / 0.119 / 0.034 — выполнены);
#    иначе пишет runs/v3/h2/SKIPPED (~40 мин GPU)
python -m scripts.run_v3 hierarchy --config configs/v3.json --resume

# 8. Отбор (критерии §10, selection.json)
python -m scripts.run_v3 select --config configs/v3.json

# 9. Отчёт (val открывается после select, результат в runs/v3/REPORT_V3.json)
python -m scripts.run_v3 report --config configs/v3.json
```

Возобновление после прерывания: повторить ту же команду с `--resume`.
Завершённые стадии определяются по существованию артефактов (metrics.json,
arrays.npz, mtqa.pt, selection.json). Журнал: runs/v3/experiments.csv.

Ограничения плана: без regex-генератора, catboost, legacy cross, LLM; runs/final/
не изменяется; val не используется до фиксации selection.json; test не участвует
в выборе модели и порогов.
