"""Controlled pairs for the dialogue experiments. No validation data."""

import random

from price_qa.common import NONE, Chat


def dialogue_run_name(exp, seed):
    # Keep the checkpoint ID, but never reuse runs trained with the old auxiliary loss.
    name = "biaffine-turn-transformer-memory" if exp == "D5" else exp
    return f"{name}-s{seed}"


def counterfactuals(seed, n=240):
    rng = random.Random(seed)
    chats = []
    for i in range(n):
        v = rng.choice(["Goods", "Transport", "Realty", "Services"])
        a, b = map(str, rng.sample(range(50, 990, 5), 2))
        greeting = rng.choice(["Добрый день! ", "Привет, ", "", "Здравствуйте. "])

        def add(lines, target):
            chats.append(
                Chat(
                    f"cf-{len(chats)}",
                    v,
                    [dict(side=bool(j % 2), text=s) for j, s in enumerate(lines)],
                    target,
                )
            )

        if i % 4 == 0:
            add([greeting + f"отдадите за {a} руб?"], a + " руб")
            add([greeting + f"скиньте {a} руб пожалуйста"], NONE)
        elif i % 4 == 1:
            add([greeting + f"за {a} готов забрать"], a)
            add([greeting + f"за {a} не готов забрать"], NONE)
        else:
            first = [
                greeting + rng.choice([f"могу дать {a}", f"за {a} возьму"]),
                rng.choice(["Добрый день", "Подумаю", "Здравствуйте"]),
            ]
            if i % 4 == 2:
                add(first + [f"Еще могу предложить {b}"], str(max(int(a), int(b))))
                add(first + [rng.choice([f"У соседей такой стоит {b}", f"за {b} брать не буду"])], a)
            else:
                add(first + [f"опечатка, хотел написать {b}"], b)
                add(first + [f"а доставка {b} стоит?"], a)
    return chats
