# Воспроизведение и карта кода

Все команды выполняются в корне проекта. Финальный прогон проверен на Windows, Python 3.13.18, NVIDIA RTX 3070 Ti Laptop 8 ГБ, PyTorch 2.11.0+cu126 и Transformers 5.22.2. Версии основных пакетов собраны в [environment.txt](environment.txt). Для GPU установите сборку PyTorch, совместимую с драйвером. При первом запуске потребуется доступ к модели `ai-forever/ruBert-base` или её локальный кэш.

## Вход и выход

Положите исходные `train.csv`, `val.csv`, `test.csv` в корень. Формат CSV — UTF-8 с заголовком. Нужны поля `chat_id`, `vertical`, `payload` и для размеченных файлов `target`. В `payload` хранится JSON-массив сообщений, где `side=false` означает покупателя. Сохраняются порядок диалогов и точная запись цены.

```json
[{"side":false,"text":"Готов отдать 15 тыс"},{"side":true,"text":"За 18 отдам"}]
```

Для этого примера ожидается `15 тыс`. Если предложения нет, ответ равен `NONE`.

## Имена моделей

Все варианты используют ruBERT и Biaffine d=128. CLI принимает описательные имена и прежние ключи. Имена каталогов, метки в CSV и формат весов сохранены.

| Модель | Аргумент run_dialogue.py | Ключ |
|---|---|---|
| Biaffine d=128 | `biaffine-128` | `B3` |
| Biaffine + контрфактические пары | `biaffine-pairs` | `D1` |
| Biaffine + согласование распределений | `biaffine-consistency` | `D2` |
| Biaffine + Transformer по репликам | `biaffine-turn-transformer` | `D3` |
| Biaffine + память предложений | `biaffine-offer-memory` | `D4` |
| Biaffine + Transformer по репликам + память предложений | `biaffine-turn-transformer-memory` | `D5` |

В старых таблицах `B0` обозначает QA с независимыми границами, `B2` — Biaffine d=64, `B4` — вариант с эмбеддингом длины, `N1` — Biaffine с числовым энкодером. В `history.csv` ранние `D1–D3` без префикса относятся к эмбеддингам роли, номера реплики и категории. Для серии истории торга используется префикс `dst/`.

## Финальный протокол

```bash
python -m pip install -r requirements.txt
python run_dialogue.py biaffine-128 --full-train --seed 137
python run_dialogue.py biaffine-pairs --full-train --seed 137
python run_dialogue.py biaffine-turn-transformer-memory --full-train --seed 137
python -m scripts.full_report
```

Один запуск обучает одну модель. Нужна CUDA. Базовая и парная конфигурации используют одну архитектуру. Парная и полная конфигурации добавляют по 240 пар синтетических диалогов. Базовый батч содержит восемь окон, при обучении с согласованием возможна дополнительная копия одного окна. Использованы AdamW, начальный максимум learning rate 2e-5, линейное расписание с разогревом 10%, ограничение нормы градиента 1. Окно 256 токенов, перекрытие 64. Обучение заканчивается после второй эпохи. Некоторые CUDA-операции допускают недетерминированность.

Каталог `runs/full_train/<модель>-s137/` содержит веса и токенизатор в `model/`, пороги и метрики в `metrics.json`, историю обучения, оценки кандидатов и файлы `val_predictions.csv` и `answer.csv`. Наличие `metrics.json` означает, что повторная команда пропустит обучение. Для чистого повтора используйте новую рабочую копию без результатов.

Скрипт `full_report` сверяет порядок идентификаторов, точное вхождение ответа в текст покупателя, пересчитывает пороги и метрики. Он обрабатывает завершённые модели. В `runs/full_train/comparison-s137.csv` есть три оценки.

- `macro` использует пороги с целой val. Именно они применены к test.
- `zero` показывает результат с общим нулевым порогом.
- `crossfit` разбивает val на пять частей по категории и наличию ответа. Для каждой части четыре порога подбираются по остальным частям, затем результат считается по объединённым предсказаниям. Веса ruBERT неизменны. Это проверка чувствительности к порогам. Исследовательские решения уже опирались на val.

Для повторного предсказания нужна папка конкретного запуска и доступный базовый ruBERT. Повторная калибровка не выполняется.

```bash
python predict.py runs/full_train/D5-s137 --input test.csv --output predictions.csv
```

В столбцах `crossfit_mean` и `crossfit_std` приведены среднее и выборочное стандартное отклонение Macro F1 по 20 разбиениям val (137–156). Меняется только состав частей для проверки калибровки. Эти значения не измеряют разброс при повторном обучении нейросети.

## Исследовательские запуски

Эти команды используют внутреннее разбиение train. Они воспроизводят архитектуры текущим кодом. Первые версии регулярных выражений и декодера позднее изменились, поэтому точное совпадение исторических результатов для старых версий не гарантируется.

```bash
python -m scripts.run catboost --output runs/catboost-v2
python -m scripts.run bert-cross --device cuda --output runs/bert-cross-v2
python -m scripts.run bert-qa --device cuda --output runs/bert-qa
python -m scripts.run bert-pointer --device cuda --seed 42 --output runs/bert-pointer-s42
python -m scripts.run bert-numqa --device cuda --seed 42 --output runs/bert-numqa-s42
```

Для сопоставления на тех же разбиениях в PowerShell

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
```

Для экспериментов с историей торга используйте [протокол абляций](REPORT_DST.md). Для обучения ранжировщиков на фолдах сначала подготовьте B2 и выполните [этапы V3](RUNBOOK_V3.md). После подготовки этих фолдов, совместных оценок и моделей Pointer, Cross-Encoder и CatBoost можно запускать `python -m scripts.hetero_oof` и `python -m scripts.hetero_rank`.

## Где что находится

Основные модули находятся в `price_qa/`, вспомогательные команды в `scripts/`.

| Задача | Файлы |
|---|---|
| Данные, пороги, метрики | `common.py` |
| Генератор цен и CatBoost | `candidates.py`, `baseline.py` |
| ruBERT, окна, Biaffine, обучение и декодирование | `bert.py`, `scripts/run.py` |
| История торга и финальный протокол | `dialogue_data.py`, `dialogue_model.py`, `run_dialogue.py`, `predict.py` |
| Числа, указатели и перенос обучения | `numqa.py`, `pointer.py`, `token_pointer.py`, `sberquad_pretrain.py` |
| Ранжирование, ансамбли и сравнение | `v3core.py`, `ensemble.py`, `scripts/`, `compare_*.py`, `analyze_paired.py`, `plot_curves.py` |

## Проверки

Три теста V3 загружают `cointegrated/rubert-tiny2` из Hugging Face. Для первого запуска нужен доступ к модели, затем достаточно локального кэша.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Исходные данные, кэши и веса в репозиторий не входят. Таблицы в docs фиксируют результаты проведённых экспериментов. Скрипт `python -m scripts.catalog` обновляет историю из доступных локальных запусков, поэтому для полного каталога требуется исходный архив runs.
