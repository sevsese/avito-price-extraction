# Как запустить модель

В репозитории есть [ответы для тестовых диалогов](../answer.csv). Веса и исходные выборки в него не входят. Если у вас уже есть каталог обученной модели, переходите к [предсказанию](#новые-диалоги).

## Подготовка

Запускайте команды из корня проекта. Для обучения D5 нужна сборка PyTorch с CUDA. При первом запуске понадобится доступ к `ai-forever/ruBert-base`. [Версии пакетов](environment.txt).

```bash
python -m pip install -r requirements.txt
```

Положите в корень проекта `train.csv`, `val.csv` и `test.csv`. Одна строка соответствует одному диалогу.

| Поле | Содержимое |
|---|---|
| `chat_id` | Идентификатор диалога |
| `vertical` | `Goods`, `Realty`, `Services` или `Transport` |
| `payload` | Массив сообщений в формате JSON. У покупателя `side=false`, у продавца `side=true` |
| `target` | Точная строка с ценой или `NONE`. Требуется только для `train.csv` и `val.csv` |

Пример содержимого поля `payload`

```json
[
  {"side": false, "text": "За 950 заберу"},
  {"side": true, "text": "Готов отдать за 980"},
  {"side": false, "text": "Я ошибся, имел в виду 850"}
]
```

## Обучение D5

```bash
python run_dialogue.py biaffine-turn-transformer-memory --full-train --seed 137
```

В `runs/full_train/D5-s137/` появятся каталог `model/` с весами и токенизатором, файл `metrics.json` с порогами и `answer.csv` с ответами для `test.csv`. Если `metrics.json` уже есть, скрипт пропустит обучение.

## Новые диалоги

Достаточно входного CSV без `target` и каталога модели с `metrics.json`. Скрипт сам выберет GPU или CPU.

```bash
python predict.py runs/full_train/D5-s137 --input test.csv --output predictions.csv
```

В `predictions.csv` будут два столбца, `chat_id` и `target_price`. Порядок диалогов сохраняется.

## Сравнение с B3 и D1

После обучения D5 запустите базовую модель и вариант с парными примерами.

```bash
python run_dialogue.py biaffine-128 --full-train --seed 137
python run_dialogue.py biaffine-pairs --full-train --seed 137
python -m scripts.full_report
```

Результат — `runs/full_train/comparison-s137.csv`. В [готовой таблице](final.csv) столбец `macro` показывает Macro F1 с порогами по категориям, `zero` — с нулевым порогом, `crossfit_mean` — средний результат при подборе порогов на других частях валидационной выборки.

<details>
<summary>Команды для ранних экспериментов (PowerShell)</summary>

Старые версии правил и алгоритма выбора ответа менялись, поэтому результаты могут отличаться от [сохранённых](history.csv).

```powershell
python -m scripts.run catboost --output runs/catboost-v2
python -m scripts.run bert-cross --device cuda --output runs/bert-cross-v2
python -m scripts.run bert-qa --device cuda --output runs/bert-qa
python -m scripts.run bert-pointer --device cuda --seed 42 --output runs/bert-pointer-s42
python -m scripts.run bert-numqa --device cuda --seed 42 --output runs/bert-numqa-s42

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

В `history.csv` строки с префиксом `dst/` относятся к [моделям с историей торга](EXPERIMENTS.md#зачем-понадобилась-история-торга). Коды D1–D3 без этого префикса обозначают более ранние опыты с признаками автора, позиции и категории.

Для повторного ранжирования понадобятся три запуска B2 из цикла выше. Параметры заданы в [v3.json](../configs/v3.json), результат сохраняется в `runs/v3/REPORT_V3.json`.

```powershell
python -m scripts.run_v3 diagnose
python -m scripts.run_v3 oof --resume
python -m scripts.run_v3 rank --resume
python -m scripts.run_v3 hierarchy --resume
python -m scripts.run_v3 select
python -m scripts.run_v3 report
```

После этого можно запустить иерархический указатель и ансамбль с CatBoostRanker.

```powershell
python -m scripts.run_pointer
python -m scripts.hetero_oof
python -m scripts.hetero_rank
```

</details>
