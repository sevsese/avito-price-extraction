"""Промежуточное обучение ruBERT на SberQuAD (extractive QA) — ветка §9 плана.

Сохранённый чекпоинт используется как --checkpoint для дообучения на Авито:
ruBERT (претрейн) -> SberQuAD (промежуточный QA-скилл) -> диалоги Авито.
Бюджет сопоставим с Авито-прогоном: 1 эпоха, стандартный span CE loss."""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from price_qa.bert import fit


def build_examples(tokenizer, data, max_length, with_text=False):
    """Окна (question, context) с позициями ответа; неразмечиваемые окна пропускаются.

    with_text=True добавляет к каждому примеру (context, gold_text) — для EM-оценки."""
    examples = []
    for start in range(0, len(data), 2000):
        chunk = data.select(range(start, min(start + 2000, len(data))))
        encoded = tokenizer(
            list(chunk["question"]),
            list(chunk["context"]),
            max_length=max_length,
            truncation="only_second",
            stride=128,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            verbose=False,
        )
        for window, i in enumerate(encoded["overflow_to_sample_mapping"]):
            item = chunk[i.item() if hasattr(i, "item") else i]
            answer = item["answers"]
            text, a_start = answer["text"][0], answer["answer_start"][0]
            a_end = a_start + len(text)
            offsets = encoded["offset_mapping"][window]
            span = [
                j
                for j, (s, e) in enumerate(offsets)
                if encoded.sequence_ids(window)[j] == 1 and s < a_end and e > a_start and s < e
            ]
            if not span:
                continue
            inputs = {key: encoded[key][window] for key in tokenizer.model_input_names}
            example = (inputs, (span[0], span[-1]))
            if with_text:
                example += (item["context"], text, offsets)
            examples.append(example)
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="ai-forever/ruBert-base")
    parser.add_argument("--output", type=Path, default=Path("runs/sberquad-base"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--eval-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    dataset = load_dataset("kuznetsoffandrey/sberquad")

    train_examples = build_examples(tokenizer, dataset["train"], args.max_length)
    print(f"SberQuAD train windows: {len(train_examples)}", flush=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.checkpoint).to(device)

    def collate(items):
        inputs, meta = zip(*items)
        batch = tokenizer.pad(list(inputs), return_tensors="pt")
        batch["start_positions"] = torch.tensor([m[0] for m in meta])
        batch["end_positions"] = torch.tensor([m[1] for m in meta])
        return batch, meta

    batches = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    fit(model, batches, args, device, lambda output, _: output.loss)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    # Быстрая проверка качества: exact match на первых eval_size примерах валидации.
    model.eval()
    val_examples = build_examples(
        tokenizer, dataset["validation"].select(range(args.eval_size)), args.max_length, with_text=True
    )
    hits = total = 0
    with torch.inference_mode():
        for start in range(0, len(val_examples), 64):
            chunk = val_examples[start : start + 64]
            batch, _ = collate([(item[0], item[1]) for item in chunk])
            output = model(**batch.to(device))
            starts = output.start_logits.argmax(dim=1).tolist()
            ends = output.end_logits.argmax(dim=1).tolist()
            for (inputs, _, context, gold, offsets), s, e in zip(chunk, starts, ends):
                if s >= len(offsets) or e >= len(offsets):
                    continue
                total += 1
                pred = context[offsets[s][0] : offsets[e][1]]
                hits += pred.strip().lower() == gold.strip().lower()
    report = {"sberquad_em": round(hits / max(1, total), 4), "eval_total": total}
    (args.output / "sberquad_report.json").write_text(
        __import__("json").dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report, flush=True)
    print(f"saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
