# Запуск проекта

Выполняйте команды из корня проекта. Для обучения нужна сборка PyTorch с CUDA. При первом запуске потребуется доступ к `ai-forever/ruBert-base`. [Проверенные версии пакетов](environment.txt).

```bash
python -m pip install -r requirements.txt
```

В корень поместите `train.csv`, `val.csv` и `test.csv`. Поля — `chat_id`, `vertical` (категория), `payload` (список сообщений в JSON). В train и val также нужен `target`. В сообщении `side=false` означает покупателя, `side=true` — продавца.

## Финальные модели

Для [итоговой модели с трансформером по репликам и памятью предложений](MODEL.md) достаточно одной команды.

```bash
python run_dialogue.py biaffine-turn-transformer-memory --full-train --seed 137 --augmentation both
```

Режим `both` включает парные примеры и нейтральные реплики. Без флага `--augmentation` дополнительно включается штраф за состояние памяти. [Все шесть режимов](AUGMENTATION.md).

Для воспроизведения остальных строк итоговой таблицы и проверки CSV выполните

```bash
python run_dialogue.py biaffine-128 --full-train --seed 137
python run_dialogue.py biaffine-pairs --full-train --seed 137
python run_dialogue.py biaffine-turn-transformer-memory --full-train --seed 137
python -m scripts.full_report
```

В `runs/full_train/comparison-s137.csv` строки `B3`, `D1`, `D5` и `both` идут в том же порядке, что и в [итоговой таблице](../README.md#результаты).

## Предсказание на новых диалогах

Веса модели с памятью, `metrics.json` с порогами и `answer.csv` находятся в `runs/augmentation/both-s137/`. Если в этой папке уже есть `metrics.json`, обучение пропускается. Для предсказания со старыми весами подставьте путь к их каталогу в команду ниже.

```bash
python predict.py runs/augmentation/both-s137 --input test.csv --output predictions.csv
```

## Варианты модели

Все варианты используют ruBERT и Biaffine размерности 128.

| Вариант | Имя в команде |
|---|---|
| Базовая модель | `biaffine-128` |
| Парные примеры | `biaffine-pairs` |
| Нейтральные реплики и штраф за изменение ответа | `biaffine-consistency` |
| Трансформер по репликам | `biaffine-turn-transformer` |
| Память предложений | `biaffine-offer-memory` |
| Трансформер по репликам и память предложений | `biaffine-turn-transformer-memory` |

## Исследовательские запуски

Здесь часть train используется для выбора эпохи и подбора порогов. Старые версии правил и декодера менялись, поэтому возможны расхождения с историческими результатами.

```bash
python -m scripts.run catboost --output runs/catboost-v2
python -m scripts.run bert-cross --device cuda --output runs/bert-cross-v2
python -m scripts.run bert-qa --device cuda --output runs/bert-qa
python -m scripts.run bert-pointer --device cuda --seed 42 --output runs/bert-pointer-s42
python -m scripts.run bert-numqa --device cuda --seed 42 --output runs/bert-numqa-s42
```

В PowerShell можно последовательно запустить сравнение моделей на трёх разбиениях и [эксперименты с историей торга](REPORT_DST.md).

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
python -m scripts.compare_dialogue
```

Для ансамбля с CatBoostRanker нужны результаты команд выше и [ранжирования кандидатов](RUNBOOK_V3.md). Затем выполните `python -m scripts.hetero_oof` и `python -m scripts.hetero_rank`.
