"""CLI плана V3. Подкоманды: audit, smoke, diagnose, oof, rank, hierarchy, select, report.
Все артефакты — в runs/v3/<experiment_id>/; возобновление через --resume."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from price_qa import bert, common, v3core
from price_qa.bert import H2BiaffineQA
from price_qa.common import NONE, read_chats, split_train
from price_qa.v3core import (
    BASE_DIR,
    CacheDataset,
    diagnostics,
    export_candidates,
    head_guesses,
    load_b2,
    load_cache,
    macro_f1,
    make_folds,
    r0_guesses,
    save_cache,
    train_head,
)

BASE_SEEDS = [42, 137, 3407]


def log_journal(path, row):
    exists = Path(path).exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["experiment", "seed", "fold", "status", "elapsed_sec", "metrics_path", "note"]
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def get_splits():
    return split_train(read_chats(Path("train.csv")), 42)


def args_like(device="cuda"):
    class A:
        max_length = 256
        batch_size = 8
        max_answer_tokens = 20

    return A()


def cmd_audit(cfg):
    print("A0: inventory.md, хеши и проверка сплита — выполнены при старте плана V3.")
    print(f"config: {json.dumps(cfg, ensure_ascii=False)[:200]}...")
    return 0


def cmd_smoke(cfg):
    """Проверка на 32 синтетических чатах: экспорт, R0, кеш, метрики."""
    from price_qa.common import Chat

    smoke_dir = BASE_DIR / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    chats = []
    payloads = [
        ([(False, "Здравствуйте, за 15к заберу?"), (True, "Нет, 20 минимум")], "15к"),
        ([(False, "готов дать 12 500"), (True, "ок")], "12 500"),
        ([(True, "цена 3000"), (False, "сколько скидка?")], NONE),
        ([(False, "за 1 млн 200 продадите? максимум"), (True, "думайте")], "1 млн 200"),
    ] * 8
    for i, (messages, target) in enumerate(payloads):
        msgs = [{"side": s, "text": t} for s, t in messages]
        if i % 5 == 4:
            msgs += [{"side": bool(j % 2), "text": f"сообщение {j} " * 60} for j in range(30)]
        chats.append(Chat(str(1000 + i), ["Goods", "Realty", "Services", "Transport"][i % 4], msgs, target))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_b2("runs/B2-s42", device)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("runs/B2-s42/model", use_fast=True)
    cands, windows = export_candidates(model, tokenizer, chats, args_like(), device, tag="smoke")
    r0 = r0_guesses(cands)
    empty = sum(1 for c in cands if not c)
    print(f"smoke: {len(chats)} чатов, пустых списков {empty}, R0 выдал цену {sum(g != NONE for g, _ in r0)}")
    save_cache(smoke_dir / "cache", chats, cands, windows, "B2-s42")
    arrays, meta, labels = load_cache(smoke_dir / "cache")
    assert arrays["features"].shape[0] == len(chats)
    assert all((m["k"] == 0) == (len(m["candidates"]) == 0) for m in meta)
    # метрика F1 на контрольном примере из плана §7
    from price_qa.v3core import macro_f1 as f1

    class C:
        def __init__(self, v, t):
            self.vertical, self.target = v, t

    chats3 = [C("Goods", "100"), C("Goods", "200"), C("Goods", NONE)]
    guesses3 = [("100", 1.0), ("999", 1.0), ("5", 0.0)]  # третий — верный NONE
    f1v, by = f1(chats3, guesses3, {"Goods": 0.5})
    assert abs(f1v - 0.5) < 1e-9, f"метрика: {f1v}"
    print("smoke OK: экспорт, кеш, метрика F1=0.5 на контрольном примере")
    return 0


def cmd_diagnose(cfg):
    """A1: экспорт dev/cal по трём базовым seed'ам, R0, diagnostics.csv, решение."""
    out = BASE_DIR / "A1"
    out.mkdir(parents=True, exist_ok=True)
    train, dev, cal = get_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    thresholds_by_seed = {}
    rows_all = []
    r0_dev = {}
    for seed in BASE_SEEDS:
        run = f"runs/B2-s{seed}"
        model = load_b2(run, device)
        tokenizer = AutoTokenizer.from_pretrained(f"{run}/model", use_fast=True)
        tag = f"B2-s{seed}"
        cal_cache = out / f"cal_s{seed}"
        dev_cache = out / f"dev_s{seed}"
        if (cal_cache / "arrays.npz").exists() and dev_cache.joinpath("arrays.npz").exists():
            print(f"  кеши {tag} на месте, пропуск экспорта")
        else:
            cands_cal, win_cal = export_candidates(
                model, tokenizer, cal, args_like(), device, tag=f"cal-{tag}"
            )
            save_cache(cal_cache, cal, cands_cal, win_cal, tag)
            cands_dev, win_dev = export_candidates(
                model, tokenizer, dev, args_like(), device, tag=f"dev-{tag}"
            )
            save_cache(dev_cache, dev, cands_dev, win_dev, tag)
        cands_cal, win_cal = None, None
        _, meta_cal, labels_cal = load_cache(cal_cache)
        _, meta_dev, labels_dev = load_cache(dev_cache)
        cal_candidates = [
            [{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_cal
        ]
        dev_candidates = [
            [{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_dev
        ]
        win_cal = [m["n_windows"] for m in meta_cal]
        win_dev = [m["n_windows"] for m in meta_dev]
        thresholds = common.calibrate(cal, r0_guesses(cal_candidates))
        thresholds_by_seed[seed] = thresholds
        f1_cal, _ = macro_f1(cal, r0_guesses(cal_candidates), thresholds)
        f1_dev, by_dev = macro_f1(dev, r0_guesses(dev_candidates), thresholds)
        r0_dev[seed] = f1_dev
        rows = diagnostics(dev, dev_candidates, win_dev, thresholds, ks=tuple(cfg["diagnostic_k"]))
        for row in rows:
            row["seed"] = seed
        rows_all += rows
        print(
            f"  {tag}: cal F1={f1_cal:.4f} dev R0 F1={f1_dev:.4f} oracle@10={rows[0]['oracle_f1@10']:.4f}",
            flush=True,
        )
    with (out / "diagnostics.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = sorted({k for row in rows_all for k in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_all)
    oracle_all = [rows_all[i]["oracle_f1@10"] for i in range(0, len(rows_all), len(rows_all) // 3)]
    decision = float(np.mean([o - r0_dev[s] for o, s in zip(oracle_all, BASE_SEEDS)]))
    (out / "decision.json").write_text(
        json.dumps(
            {
                "mean_oracle_minus_r0_dev": round(decision, 4),
                "threshold": cfg["decision"]["min_oracle_gain"],
                "proceed_to_oof": decision >= cfg["decision"]["min_oracle_gain"],
                "r0_dev_by_seed": r0_dev,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"A1 решение: средний разрыв oracle@10 − R0 на dev = {decision:.4f} "
        f"(порог {cfg['decision']['min_oracle_gain']}) → "
        f"{'OOF' if decision >= cfg['decision']['min_oracle_gain'] else 'пропуск R'}"
    )
    return 0


def train_fold_b2(fold_train, fold_dev, fold_cal, cfg, device, out_path):
    """Обучение B2 на двух фолдах: выбор эпохи по внутреннему dev, пороги с внутреннего cal."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("ai-forever/ruBert-base", use_fast=True)
    torch.manual_seed(cfg["oof_seed"])
    model = bert.BiaffineQA("ai-forever/ruBert-base", 64).to(device)
    examples, _ = bert.qa_examples(tokenizer, fold_train, 256, training=True)
    epoch_states = []

    def on_epoch_end(epoch):
        epoch_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    args = args_like()
    args.epochs = 2
    args.learning_rate = 2e-5
    args.batch_size = 8
    args.seed = cfg["oof_seed"]
    bert.fit(
        model,
        bert.loader(tokenizer, examples, 8, shuffle=True),
        args,
        device,
        lambda out, meta: bert.biaffine_loss(out, meta, 20),
        on_epoch_end,
    )
    best_f1, best_state = -1.0, None
    for state in epoch_states:
        model.load_state_dict(state)
        cal_guess, _ = bert.score_qa_split(model, tokenizer, fold_cal, args, device, True)
        dev_guess, _ = bert.score_qa_split(model, tokenizer, fold_dev, args, device, True)
        th = common.calibrate(fold_cal, cal_guess)
        f1, _ = macro_f1(fold_dev, dev_guess, th)
        if f1 > best_f1:
            best_f1, best_state = f1, state
    model.load_state_dict(best_state)
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "biaffine",
            "state_dict": best_state,
            "checkpoint": "ai-forever/ruBert-base",
            "dim": 64,
            "length_emb": False,
            "fold_dev_f1": best_f1,
        },
        out_path / "mtqa.pt",
    )
    tokenizer.save_pretrained(out_path / "tokenizer")
    return best_f1


def cmd_oof(cfg):
    """R: 3 фолда, обучение B2 на двух из них, экспорт удержанного → OOF-кеш."""
    out = BASE_DIR / "oof"
    out.mkdir(parents=True, exist_ok=True)
    train, dev, cal = get_splits()
    folds_csv = out / "folds.csv"
    if folds_csv.exists():
        fold_map = {}
        with folds_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fold_map[row["chat_id"]] = int(row["fold"])
        print(f"folds.csv на месте: {len(fold_map)} чатов")
    else:
        fold_map, sizes = make_folds(train, cfg["fold_count"], cfg["fold_seed"])
        with folds_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["chat_id", "fold"])
            writer.writeheader()
            for chat in train:
                writer.writerow({"chat_id": chat.chat_id, "fold": fold_map[chat.chat_id]})
        print(f"folds: {sizes}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    for fold in range(cfg["fold_count"]):
        model_dir = out / f"fold{fold}"
        cache_dir = out / f"cache_fold{fold}"
        fold_train = [c for c in train if fold_map[c.chat_id] != fold]
        fold_hold = [c for c in train if fold_map[c.chat_id] == fold]
        if not (model_dir / "mtqa.pt").exists():
            t0 = time.time()
            inner_train, inner_dev, inner_cal = split_train(fold_train, cfg["oof_seed"])
            f1 = train_fold_b2(inner_train, inner_dev, inner_cal, cfg, device, model_dir)
            print(f"fold{fold}: обучение {time.time() - t0:.0f} с, внутренний dev F1={f1:.4f}", flush=True)
            log_journal(
                BASE_DIR / "experiments.csv",
                {
                    "experiment": f"oof_fold{fold}",
                    "seed": cfg["oof_seed"],
                    "fold": fold,
                    "status": "done",
                    "elapsed_sec": round(time.time() - t0),
                    "metrics_path": str(model_dir),
                    "note": f"inner_dev_f1={f1:.4f}",
                },
            )
        if not (cache_dir / "arrays.npz").exists():
            saved = torch.load(model_dir / "mtqa.pt", weights_only=False)
            model = bert.BiaffineQA(saved["checkpoint"], 64)
            model.load_state_dict(saved["state_dict"])
            model = model.to(device).eval()
            tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", use_fast=True)
            cands, windows = export_candidates(
                model, tokenizer, fold_hold, args_like(), device, tag=f"fold{fold}"
            )
            save_cache(cache_dir, fold_hold, cands, windows, f"fold{fold}", fold_map=fold_map)
            print(f"fold{fold}: кеш {len(fold_hold)} чатов", flush=True)
    # объединение фолдовых кешей в единый OOF
    oof_cache = out / "oof_cache"
    if not (oof_cache / "arrays.npz").exists():
        oof_cache.mkdir(parents=True, exist_ok=True)
        parts = [load_cache(out / f"cache_fold{f}") for f in range(cfg["fold_count"])]
        k = max(a["features"].shape[1] for a, _, _ in parts)
        n = sum(a["features"].shape[0] for a, _, _ in parts)
        feats = np.zeros((n, k, parts[0][0]["features"].shape[2]), dtype=np.float16)
        margs = np.full((n, k), -np.inf, dtype=np.float32)
        valids = np.zeros((n, k), dtype=bool)
        meta, labels = [], {}
        pos = 0
        for arrays, m, lab in parts:
            cnt = arrays["features"].shape[0]
            feats[pos : pos + cnt, : arrays["features"].shape[1]] = arrays["features"]
            margs[pos : pos + cnt, : arrays["margins"].shape[1]] = arrays["margins"]
            valids[pos : pos + cnt, : arrays["valid"].shape[1]] = arrays["valid"]
            meta += m
            labels.update(lab)
            pos += cnt
        np.savez_compressed(oof_cache / "arrays.npz", features=feats, margins=margs, valid=valids)
        with (oof_cache / "meta.jsonl").open("w", encoding="utf-8") as f:
            for row in meta:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (oof_cache / "labels.jsonl").open("w", encoding="utf-8") as f:
            for chat in train:
                f.write(
                    json.dumps({"chat_id": chat.chat_id, "target": chat.target}, ensure_ascii=False) + "\n"
                )
        (oof_cache / "cache_info.json").write_text(
            json.dumps({"b2_id": "oof_folds", "chats": n, "k": k}, indent=2), encoding="utf-8"
        )
    print(f"OOF-кеш готов: {oof_cache}")
    return 0


def cmd_rank(cfg):
    """R1/R4/P2: обучение на OOF-кеше, парные сравнения с B2 и R0 на dev."""
    out = BASE_DIR / "rank"
    out.mkdir(parents=True, exist_ok=True)
    train, dev, cal = get_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_cache = BASE_DIR / "oof" / "oof_cache"
    assert (oof_cache / "arrays.npz").exists(), "сначала выполните oof"
    results = []
    for seed in BASE_SEEDS:
        dev_cache = BASE_DIR / "A1" / f"dev_s{seed}"
        cal_cache = BASE_DIR / "A1" / f"cal_s{seed}"
        for kind in ("R1", "R4", "P2"):
            t0 = time.time()
            best = train_head(kind, oof_cache, dev_cache, cal_cache, dev, cal, cfg, seed, device, out)
            head_path = out / f"head_{kind}_s{seed}.pt"
            saved = torch.load(head_path, weights_only=False)
            dev_ds = CacheDataset(dev_cache, saved["margin_stats"])
            head = v3core.RankerHead(
                kind,
                in_dim=dev_ds.features.shape[-1],
                hidden=cfg["ranker"]["hidden"],
                heads=cfg["ranker"]["heads"],
                ffn=cfg["ranker"]["ffn"],
                dropout=cfg["ranker"]["dropout"],
                pointer_hidden=cfg["ranker"]["pointer_hidden"],
            ).to(device)
            head.load_state_dict(saved["state_dict"])
            guesses = head_guesses(head, dev_ds, device)
            f1_dev, _ = macro_f1(dev, guesses, saved["thresholds"])
            # диагностика с фиксированными порогами R0
            decision = json.loads((BASE_DIR / "A1" / "decision.json").read_text(encoding="utf-8"))
            r0_th_path = BASE_DIR / "A1" / f"r0_thresholds_s{seed}.json"
            if not r0_th_path.exists():
                _, meta_cal, _ = load_cache(cal_cache)
                cal_cands = [
                    [{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_cal
                ]
                th = common.calibrate(cal, r0_guesses(cal_cands))
                r0_th_path.write_text(json.dumps(th), encoding="utf-8")
            th_r0 = json.loads(r0_th_path.read_text(encoding="utf-8"))
            th_r0 = {k: (None if v is None else float(v)) for k, v in th_r0.items()}
            f1_fixed, _ = macro_f1(dev, guesses, th_r0)
            results.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "dev_f1": round(f1_dev, 4),
                    "dev_f1_r0_thresholds": round(f1_fixed, 4),
                    "best_epoch": best["epoch"],
                    "flips": saved["flip_stats"],
                    "elapsed_sec": round(time.time() - t0),
                }
            )
            log_journal(
                BASE_DIR / "experiments.csv",
                {
                    "experiment": f"head_{kind}",
                    "seed": seed,
                    "fold": -1,
                    "status": "done",
                    "elapsed_sec": round(time.time() - t0),
                    "metrics_path": str(head_path),
                    "note": f"dev_f1={f1_dev:.4f}",
                },
            )
            print(
                f"  {kind} s{seed}: dev F1={f1_dev:.4f} (R0-пороги: {f1_fixed:.4f}) epoch={best['epoch']}",
                flush=True,
            )
    with (out / "rank_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    # парная сводка
    decision = json.loads((BASE_DIR / "A1" / "decision.json").read_text(encoding="utf-8"))
    r0_dev = {int(k): v for k, v in decision["r0_dev_by_seed"].items()}
    for kind in ("R1", "R4", "P2"):
        diffs_b2, diffs_r0 = [], []
        wins = 0
        for seed in BASE_SEEDS:
            r = next(x for x in results if x["kind"] == kind and x["seed"] == seed)
            diffs_b2.append(r["dev_f1"] - r0_dev[seed])
            diffs_r0.append(r["dev_f1"] - r0_dev[seed])
            wins += r["dev_f1"] > r0_dev[seed]
        mean = float(np.mean(diffs_b2))
        print(
            f"{kind}: среднее к B2/R0 {mean:+.4f}, побед {wins}/3, по seed {[round(d, 4) for d in diffs_b2]}"
        )
    return 0


def cmd_hierarchy(cfg):
    """H2: условная ветка для длинных диалогов. Проверка условий → 3 полных обучения."""
    out = BASE_DIR / "h2"
    out.mkdir(parents=True, exist_ok=True)
    train, dev, cal = get_splits()
    # условия по плану §8
    rows = list(csv.DictReader((BASE_DIR / "A1" / "diagnostics.csv").open(encoding="utf-8")))
    multi = [r for r in rows if r["group"] == "windows=multi"]
    multi_chats = sum(int(r["chats"]) for r in multi) / max(1, len(multi))
    gaps, gains = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    for seed in BASE_SEEDS:
        dev_cache = BASE_DIR / "A1" / f"dev_s{seed}"
        _, meta_dev, _ = load_cache(dev_cache)
        cands = [[{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_dev]
        windows = [m["n_windows"] for m in meta_dev]
        r0 = r0_guesses(cands)
        _, meta_cal, _ = load_cache(BASE_DIR / "A1" / f"cal_s{seed}")
        cal_cands = [[{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_cal]
        th = common.calibrate(cal, r0_guesses(cal_cands))
        f1_all, _ = macro_f1(dev, r0, th)

        # F1 по группам окон
        def group_f1(idxs):
            sub_dev = [dev[i] for i in idxs]
            return macro_f1(sub_dev, [r0[i] for i in idxs], th)[0]

        multi_idxs = [i for i in range(len(dev)) if windows[i] > 1]
        single_idxs = [i for i in range(len(dev)) if windows[i] == 1]
        f1_multi, f1_single = group_f1(multi_idxs), group_f1(single_idxs)
        gaps.append(f1_single - f1_multi)
        # резерв: исправить только ошибки многооконных чатов
        fixed = list(r0)
        for i in multi_idxs:
            if dev[i].target not in (NONE, None) and any(c["text"] == dev[i].target for c in cands[i][:10]):
                fixed[i] = (dev[i].target, float("inf"))
            elif dev[i].target in (NONE, None):
                fixed[i] = (NONE, float("-inf"))
        f1_fixed, _ = macro_f1(dev, fixed, th)
        gains.append(f1_fixed - f1_all)
    cond = {
        "multi_chats": round(multi_chats, 1),
        "gap_mean": round(float(np.mean(gaps)), 4),
        "gain_mean": round(float(np.mean(gains)), 4),
    }
    (out / "conditions.json").write_text(json.dumps(cond, indent=2), encoding="utf-8")
    print(
        f"H2 условия: многооконных {cond['multi_chats']} (нужно ≥100), "
        f"разрыв {cond['gap_mean']} (нужно ≥0.08), резерв {cond['gain_mean']} (нужно ≥0.005)"
    )
    if not (multi_chats >= 100 and np.mean(gaps) >= 0.08 and np.mean(gains) >= 0.005):
        (out / "SKIPPED").write_text(json.dumps({"reason": cond}, indent=2), encoding="utf-8")
        print("H2: SKIPPED")
        return 0

    results = []
    for seed in BASE_SEEDS:
        model_dir = out / f"h2_s{seed}"
        if (model_dir / "mtqa.pt").exists():
            print(f"h2_s{seed} на месте, пропуск")
            continue
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained("ai-forever/ruBert-base", use_fast=True)
        torch.manual_seed(seed)
        model = H2BiaffineQA("ai-forever/ruBert-base", 64).to(device)
        examples, _ = bert.qa_examples(tokenizer, train, 256, training=True)

        def collate(items):
            inputs, metadata = zip(*items)
            core = tokenizer.model_input_names
            batch = tokenizer.pad(
                [{k: v for k, v in it.items() if k in core} for it in inputs], return_tensors="pt"
            )
            msgs = [list(it["message_ids"]) for it in inputs]
            w = max(len(m) for m in msgs)
            batch["message_ids"] = torch.tensor([m + [-1] * (w - len(m)) for m in msgs])
            return batch, (metadata, [md[-1] for md in metadata])

        def h2_predict(chats_):
            """Инференс H2: батчи по диалогу (иначе контекст реплик смешает чаты)."""
            examples_, contexts_ = bert.qa_examples(tokenizer, chats_, 256)
            sampler_ = list(bert.dialog_batch_sampler(examples_, 8, seed))
            buffered_ = []
            with torch.inference_mode():
                for batch_, (metadata_, offsets_) in DataLoader(
                    examples_, batch_sampler=sampler_, collate_fn=collate
                ):
                    out_ = model(**batch_.to(device), offsets=offsets_)
                    buffered_.append((out_, metadata_))
            return bert.biaffine_guesses(iter(buffered_), contexts_, 20)

        sampler = list(bert.dialog_batch_sampler(examples, 8, seed))
        batches = DataLoader(examples, batch_sampler=sampler, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        total = len(batches) * 2
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / (total // 10)) * (1 - s / total)
        )
        epoch_states = []
        for epoch in range(2):
            model.train()
            for inputs, (metadata, offsets) in batches:
                inputs = inputs.to(device)
                with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                    output = model(**inputs, offsets=offsets)
                    loss = bert.biaffine_loss(output, metadata, 20)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            epoch_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            print(f"  h2_s{seed} epoch {epoch + 1} done", flush=True)
        best_f1, best_state = -1.0, None
        for state in epoch_states:
            model.load_state_dict(state)
            dev_guess = h2_predict(dev)
            cal_guess = h2_predict(cal)
            th = common.calibrate(cal, cal_guess)
            f1, _ = macro_f1(dev, dev_guess, th)
            if f1 > best_f1:
                best_f1, best_state = f1, state
        model.load_state_dict(best_state)
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "h2",
                "state_dict": best_state,
                "checkpoint": "ai-forever/ruBert-base",
                "dim": 64,
                "fold_dev_f1": best_f1,
            },
            model_dir / "mtqa.pt",
        )
        results.append({"seed": seed, "dev_f1": round(best_f1, 4), "elapsed_sec": round(time.time() - t0)})
        print(f"  h2_s{seed}: dev F1={best_f1:.4f} ({time.time() - t0:.0f} с)", flush=True)
    with (out / "h2_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return 0


def cmd_select(cfg):
    """Отбор по §10: средняя прибавка ≥0.005, побед ≥2/3, падение multi ≤0.01."""
    out = BASE_DIR / "selection"
    out.mkdir(parents=True, exist_ok=True)
    train, dev, cal = get_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decision = json.loads((BASE_DIR / "A1" / "decision.json").read_text(encoding="utf-8"))
    r0_dev = {int(k): v for k, v in decision["r0_dev_by_seed"].items()}
    rank_results = json.loads((BASE_DIR / "rank" / "rank_results.json").read_text(encoding="utf-8"))
    candidates = []
    # головы R
    for kind in ("R1", "R4", "P2"):
        diffs, wins, multi_drops = [], 0, []
        for seed in BASE_SEEDS:
            r = next(x for x in rank_results if x["kind"] == kind and x["seed"] == seed)
            diffs.append(r["dev_f1"] - r0_dev[seed])
            wins += r["dev_f1"] > r0_dev[seed]
            # multi-window F1 головы против B2
            saved = torch.load(BASE_DIR / "rank" / f"head_{kind}_s{seed}.pt", weights_only=False)
            dev_ds = CacheDataset(BASE_DIR / "A1" / f"dev_s{seed}", saved["margin_stats"])
            head = v3core.RankerHead(
                kind,
                in_dim=dev_ds.features.shape[-1],
                hidden=cfg["ranker"]["hidden"],
                heads=cfg["ranker"]["heads"],
                ffn=cfg["ranker"]["ffn"],
                dropout=cfg["ranker"]["dropout"],
                pointer_hidden=cfg["ranker"]["pointer_hidden"],
            ).to(device)
            head.load_state_dict(saved["state_dict"])
            guesses = head_guesses(head, dev_ds, device)
            windows = [m["n_windows"] for m in dev_ds.meta]

            def f1_of(idxs):
                sub = [dev[i] for i in idxs]
                return macro_f1(sub, [guesses[i] for i in idxs], saved["thresholds"])[0]

            multi_id = [i for i in range(len(dev)) if windows[i] > 1]
            f1_multi_head = f1_of(multi_id)
            # B2 multi на тех же чатах: R0-предсказания
            _, meta_dev, _ = load_cache(BASE_DIR / "A1" / f"dev_s{seed}")
            cands = [[{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_dev]
            r0 = r0_guesses(cands)
            f1_multi_b2 = macro_f1(
                [dev[i] for i in multi_id], [r0[i] for i in multi_id], saved["thresholds"]
            )[0]
            multi_drops.append(f1_multi_b2 - f1_multi_head)
        mean_gain = float(np.mean(diffs))
        passed = (
            mean_gain >= cfg["decision"]["min_dev_gain"]
            and wins >= cfg["decision"]["min_wins"]
            and float(np.mean(multi_drops)) <= cfg["decision"]["max_multi_window_drop"]
        )
        candidates.append(
            {
                "id": kind,
                "mean_gain": round(mean_gain, 4),
                "wins": wins,
                "multi_drop": round(float(np.mean(multi_drops)), 4),
                "passed": bool(passed),
                "diffs": [round(d, 4) for d in diffs],
            }
        )
        print(
            f"{kind}: прибавка {mean_gain:+.4f}, побед {wins}/3, multi-падение "
            f"{np.mean(multi_drops):+.4f} → {'ПРОШЁЛ' if passed else 'нет'}"
        )
    # H2
    h2_path = BASE_DIR / "h2" / "h2_results.json"
    if h2_path.exists():
        for r in json.loads(h2_path.read_text(encoding="utf-8")):
            seed = r["seed"]
            diffs = [r["dev_f1"] - r0_dev[seed]]
        diffs = [r["dev_f1"] - r0_dev[r["seed"]] for r in json.loads(h2_path.read_text(encoding="utf-8"))]
        mean_gain = float(np.mean(diffs))
        wins = sum(r["dev_f1"] > r0_dev[r["seed"]] for r in json.loads(h2_path.read_text(encoding="utf-8")))
        passed = mean_gain >= cfg["decision"]["min_dev_gain"] and wins >= cfg["decision"]["min_wins"]
        candidates.append(
            {
                "id": "H2",
                "mean_gain": round(mean_gain, 4),
                "wins": wins,
                "multi_drop": None,
                "passed": bool(passed),
                "diffs": [round(d, 4) for d in diffs],
            }
        )
        print(f"H2: прибавка {mean_gain:+.4f}, побед {wins}/3 → {'ПРОШЁЛ' if passed else 'нет'}")
    passed_any = [c for c in candidates if c["passed"]]
    if passed_any:
        winner = max(passed_any, key=lambda c: c["mean_gain"])
        decision_out = {
            "keep": winner["id"],
            "candidates": candidates,
            "demo_seed": int(np.median(BASE_SEEDS)),
        }
    else:
        decision_out = {"keep": "B2", "candidates": candidates, "demo_seed": None}
    (out / "selection.json").write_text(
        json.dumps(decision_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Решение: {decision_out['keep']} (сохранён selection.json)")
    return 0


def cmd_report(cfg, split="val"):
    """Финальный отчёт: одно сравнение на val после фиксации selection.json."""
    sel_path = BASE_DIR / "selection" / "selection.json"
    assert sel_path.exists(), "сначала select"
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    keep = sel["keep"]
    report = {
        "selection": sel,
        "budget": cfg["budget"],
        "pairs": {},
        "note": "val — историческая валидация; открыта после фиксации selection.json",
    }
    val = read_chats(Path("val.csv"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if keep != "B2":
        # val-кеш для выбранной головы (3 seed) + B2 val-предсказания
        from transformers import AutoTokenizer

        val_rows = []
        for seed in BASE_SEEDS:
            run = f"runs/B2-s{seed}"
            model = load_b2(run, device)
            tok = AutoTokenizer.from_pretrained(f"{run}/model", use_fast=True)
            val_cache = BASE_DIR / "A1" / f"val_s{seed}"
            if not (val_cache / "arrays.npz").exists():
                cands, windows = export_candidates(model, tok, val, args_like(), device, tag=f"val-s{seed}")
                save_cache(val_cache, val, cands, windows, f"B2-s{seed}")
            b2_guess, _ = score_qa_split_for(cfg, model, tok, val, device)
            _, meta_cal, _ = load_cache(BASE_DIR / "A1" / f"cal_s{seed}")
            cal_cands = [
                [{"text": c["text"], "margin": c["margin"]} for c in m["candidates"]] for m in meta_cal
            ]
            cal_chats = get_splits()[2]
            th = common.calibrate(cal_chats, r0_guesses(cal_cands))
            f1_b2, by_b2 = macro_f1(val, b2_guess, th)
            saved = torch.load(BASE_DIR / "rank" / f"head_{keep}_s{seed}.pt", weights_only=False)
            val_ds = CacheDataset(val_cache, saved["margin_stats"])
            head = v3core.RankerHead(
                keep,
                in_dim=val_ds.features.shape[-1],
                hidden=cfg["ranker"]["hidden"],
                heads=cfg["ranker"]["heads"],
                ffn=cfg["ranker"]["ffn"],
                dropout=cfg["ranker"]["dropout"],
                pointer_hidden=cfg["ranker"]["pointer_hidden"],
            ).to(device)
            head.load_state_dict(saved["state_dict"])
            guesses = head_guesses(head, val_ds, device)
            f1_new, by_new = macro_f1(val, guesses, saved["thresholds"])
            val_rows.append(
                {
                    "seed": seed,
                    "b2_f1": round(f1_b2, 4),
                    "new_f1": round(f1_new, 4),
                    "diff": round(f1_new - f1_b2, 4),
                }
            )
            report["pairs"][seed] = {"b2": by_b2, "new": by_new}
        report["val_table"] = val_rows
        diffs = [r["diff"] for r in val_rows]
        report["val_mean_diff"] = round(float(np.mean(diffs)), 4)
        report["val_std_diff"] = round(float(np.std(diffs)), 4)
    (BASE_DIR / "REPORT_V3.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report.get("val_table", report["selection"]), ensure_ascii=False, indent=2, default=str))
    return 0


def score_qa_split_for(cfg, model, tok, chats, device):
    from price_qa.bert import score_qa_split

    return score_qa_split(model, tok, chats, args_like(), device, is_biaffine=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["audit", "smoke", "diagnose", "oof", "rank", "hierarchy", "select", "report"]
    )
    parser.add_argument("--config", default="configs/v3.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cmds = {
        "audit": cmd_audit,
        "smoke": cmd_smoke,
        "diagnose": cmd_diagnose,
        "oof": cmd_oof,
        "rank": cmd_rank,
        "hierarchy": cmd_hierarchy,
        "select": cmd_select,
        "report": cmd_report,
    }
    if args.command in cmds:
        sys.exit(cmds[args.command](cfg))
    print(f"команда {args.command} реализована в следующем обновлении скрипта")
    sys.exit(2)


if __name__ == "__main__":
    main()
