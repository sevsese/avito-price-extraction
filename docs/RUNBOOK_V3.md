# Как повторить сравнение способов ранжирования

Сначала [обучите ruBERT со слоем Biaffine размерности 64](RUNS.md#исследовательские-запуски) с `seed` 42, 137 и 3407. Затем выполните команды из корня проекта. По умолчанию используется [configs/v3.json](../configs/v3.json).

```bash
python -m scripts.run_v3 diagnose
python -m scripts.run_v3 oof --resume
python -m scripts.run_v3 rank --resume
python -m scripts.run_v3 hierarchy --resume
python -m scripts.run_v3 select
python -m scripts.run_v3 report
```

Этап `oof` формирует предсказания для обучения ранжировщиков. Каждый диалог получает оценки от модели, которая на нём не обучалась.

Результат сохраняется в `runs/v3/REPORT_V3.json`. [Результаты сравнения](REPORT_V3.md).
