# Запуск проекта

Выполняйте команды из корня проекта. Для обучения нужна сборка PyTorch с CUDA. При первом запуске потребуется доступ к `ai-forever/ruBert-base`. [Проверенные версии пакетов](environment.txt).

```bash
python -m pip install -r requirements.txt
```

В корень поместите `train.csv`, `val.csv` и `test.csv`. Поля — `chat_id`, `vertical` (категория), `payload` (список сообщений в JSON). В train и val также нужен `target`. В сообщении `side=false` означает покупателя, `side=true` — продавца.

## Финальные модели

Каждая команда обучения запускает одну модель. Для лучшей достаточно третьей команды. Флаг `--full-train` задаёт две эпохи на train с последующим подбором порогов по val. Параметр `--seed` фиксирует начальное значение генератора случайных чисел.

```bash
python run_dialogue.py biaffine-128 --full-train --seed 137
python run_dialogue.py biaffine-pairs --full-train --seed 137
python run_dialogue.py biaffine-turn-transformer-memory --full-train --seed 137
python -m scripts.full_report
```

Скрипт `full_report` проверяет порядок диалогов, наличие ответа в реплике покупателя и расчёт метрик. Сводка доступна в `runs/full_train/comparison-s137.csv`. В ней `macro` — оценка после настройки порогов на val, `crossfit_mean` — среднее по 20 разбиениям val, `zero` — результат с порогом 0.

Веса лучшей модели, `metrics.json` с порогами и `answer.csv` находятся в `runs/full_train/D5-s137/`. Если `metrics.json` уже существует, обучение пропускается. Для новых диалогов с сохранёнными весами выполните

```bash
python predict.py runs/full_train/D5-s137 --input test.csv --output predictions.csv
```

## Имена в командах и файлах

Короткие коды сохранены для совместимости с ранее обученными моделями. Все варианты ниже используют ruBERT и Biaffine размерности 128.

| Вариант | Имя в команде | Код |
|---|---|---|
| Базовая модель | `biaffine-128` | B3 |
| Парные примеры | `biaffine-pairs` | D1 |
| Согласованность после нейтральной реплики | `biaffine-consistency` | D2 |
| Transformer по репликам | `biaffine-turn-transformer` | D3 |
| Память предложений | `biaffine-offer-memory` | D4 |
| Все изменения вместе | `biaffine-turn-transformer-memory` | D5 |

В [таблице запусков](history.csv) серия истории торга отмечена префиксом `dst/`. В более ранних запусках D1–D3 без префикса обозначают признаки автора, позиции и категории. B0 — независимые границы, B2 — Biaffine размерности 64, B4 — учёт длины ответа, N1 — числовые признаки.

## Исследовательские запуски

Здесь часть train используется для выбора эпохи и подбора порогов. Старые версии правил и декодера менялись, поэтому возможны расхождения с историческими результатами.

```bash
python -m scripts.run catboost --output runs/catboost-v2
python -m scripts.run bert-cross --device cuda --output runs/bert-cross-v2
python -m scripts.run bert-qa --device cuda --output runs/bert-qa
python -m scripts.run bert-pointer --device cuda --seed 42 --output runs/bert-pointer-s42
python -m scripts.run bert-numqa --device cuda --seed 42 --output runs/bert-numqa-s42
```

Сравнение моделей на трёх разбиениях и проверка истории торга в PowerShell

```powershell
foreach ($s in 42,137,3407) {
    python -m scripts.run bert-qa --seed $s --output runs/B0-s$s
    python -m scripts.run bert-qa --span-mode biaffine --biaffine-dim 64 --seed $s --output runs/B2-s$s
    python -m scripts.run bert-qa --span-mode biaffine --biaffine-dim 128 --seed $s --output runs/B3-s$s
    python -m scripts.run bert-numqa --numeric-only --seed $s --split-seed $s --output runs/bert-numeric-s$s
}
python -m scripts.compare_n1_seeds
python -m scripts.export_joint_scores
python -m scripts.joint_ensemble

foreach ($model in 'biaffine-pairs','biaffine-consistency','biaffine-turn-transformer','biaffine-offer-memory','biaffine-turn-transformer-memory') {
    python run_dialogue.py $model --seed 137
}
python -m scripts.compare_dialogue --probe
```

Для ансамбля с CatBoostRanker нужны результаты команд выше и [ранжирования кандидатов](RUNBOOK_V3.md). Затем выполните `python -m scripts.hetero_oof` и `python -m scripts.hetero_rank`.

## Проверки

Для трёх тестов требуется доступ к `cointegrated/rubert-tiny2` или локальная копия модели.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```
