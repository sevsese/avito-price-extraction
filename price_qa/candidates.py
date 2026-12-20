"""Генератор кандидатов: извлекает из реплик покупателя все денежные суммы
со всеми поверхностными вариантами написания и их числовыми значениями.
Общий вход для CatBoost и cross-encoder; покрыт этестами в test_candidates.py."""

import math
import re
from dataclasses import dataclass

SPACE = "[ \u00a0\u202f]"
# GAP also swallows a leading dot so that scales/currencies match after punctuation:
# "105.тыс", "1.500.000.Р".
GAP = "[ ./\u00a0\u202f]*"
NUMBER = r"\d{1,4}(?:[ .,: \u00a0\u202f'’]\d{3})+(?!\d)|\d+(?:[.,]\d+)?"
MILLION = r"миллион(?:ов|а)?|мильон|милион|миль|млн|мл|м\.?[ \u00a0]*л|лям(?:а|ов)?|мил|м"
THOUSAND = r"тысяч(?:ами|ей|и|у|а)?|тысч|тис|тсч|тым|тиш|тыс|тыщ(?:и|а)?|косар(?:ь|я|ей)|т\.?[ \u00a0]*р(?:уб)?|тр|[ктk]"
SCALE = rf"{MILLION}|{THOUSAND}|сот(?:ни|ен|ня)|десятк(?:а|ов|у|е)?"
THOUSAND_WORD = r"тысяч(?:ами|ей|и|у|а)?|тысч|тис|тсч|тым|тыс|тыщ(?:и|а)?|косар(?:ь|я|ей)"
CURRENCY = r"руб(?:лей|ля|ль|ле)?|рэ|р|₽|€|доллар(?:ов|а)?|\$|у\.?е\.?"
WORDS = dict(
    zip(
        "ноль один одна два две три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(),
        [0, 1, 1, 2, *range(2, 20)],
    ),
    **dict(
        zip(
            "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
            range(20, 100, 10),
        )
    ),
    **dict(
        zip(
            "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
            range(100, 1000, 100),
        )
    ),
    полтора=1.5,
    пару=2,
    сотку=100,
    сотка=100,
    десятку=10,
    полтинник=50,
    трехсот=300,
    трёхсот=300,
    двестиписят=250,
)
WORD = "|".join(WORDS)
WORD_MONEY = rf"{WORD}|{MILLION}|{THOUSAND_WORD}|сот(?:ни|ен|ня)|полмиллиона"
# Digits may be glued to a preceding letter ("за3000"); only a preceding digit would
# mean we are inside a longer number.
NUMBERS = re.compile(rf"(?<!\d)(?:{NUMBER})(?=\D|$)", re.I)
WORD_RUN = re.compile(rf"(?<!\w)(?:{WORD_MONEY})(?!\w)(?:{SPACE}+(?:{WORD_MONEY})(?!\w))*", re.I)
SCALE_SUFFIX = re.compile(rf"{GAP}(?:{SCALE})(?![а-яёa-z])\.?", re.I)
CURRENCY_SUFFIX = re.compile(rf"{GAP}(?:{CURRENCY})(?![а-яёa-z])\.?", re.I)
PERIOD_SUFFIX = re.compile(
    rf"{GAP}(?:/\s*мес(?:яц\w*)?|в{SPACE}*мес(?:яц\w*)?|/\s*час|в{SPACE}*сутки"
    rf"|за{SPACE}*квадрат|за{SPACE}*куб|за{SPACE}+1{SPACE}*кв\.?{SPACE}*м"
    rf"|\+\s*(?:ку|коммуналк\w*)|ежемесячн\w*|максимум|коммуналк\w*)",
    re.I,
)
TRAILING = re.compile(rf"{SPACE}*(\d+(?:[.,]\d+)?){GAP}({SCALE})?(?!\w)\.?", re.I)
NAL_SUFFIX = re.compile(rf"{SPACE}*нал(?:ичн\w*)?", re.I)
RANGE = re.compile(
    rf"(?<!\d)(?P<a>\d+(?:[.,]\d+)?){SPACE}*[-–—]{SPACE}*(?P<b>\d+(?:[.,]\d+)?)"
    rf"(?P<tail>{GAP}(?:{SCALE}(?![а-яёa-z])|{CURRENCY}(?![а-яёa-z]))\.?)?",
    re.I,
)
MASKED = re.compile(r"<[A-Z_]+(?:-#[0-9]+)?>|\\u[0-9a-fA-F]{4}")
TOKEN = re.compile(r"[а-яёa-z]+", re.I)
MILLION_WORD = re.compile(MILLION, re.I)
THOUSAND_WORD = re.compile(THOUSAND, re.I)
CUES = [
    r"забер|возьм|купл|беру",
    r"отдад|уступ|продад|отдашь",
    r"предлож|даю|дам|заплачу|готов",
    r"максим|бюджет|рассчиты|потолок|дороже",
    r"достав|пересыл|почт|самовывоз",
    r"скидк|торг|дешев",
    r"видел|другие|новый|магазин|стоит",
    r"месяц|сутки|день|час",
    r"цена|цену|стоимост",
    r"комис|залог|предоплат|задат",
    r"\bза\b",
    r"\bдо\b",
    r"\bпо\b",
    r"\bот\b",
]
CUES = [re.compile(pattern, re.I) for pattern in CUES]


@dataclass
class Candidate:
    turn: int
    start: int
    end: int
    answer: str
    value: float
    scaled: bool
    currency: bool
    period: bool = False
    is_range: bool = False


def scale_value(text):
    text = text.strip().lower().rstrip(".")
    if text.startswith(("мил", "мл", "мль", "лям", "м.")) or text == "м":
        return 1_000_000
    if text.startswith("десятк"):
        return 10
    if text.startswith("сот"):
        return 100
    return 1_000


def numeric_value(text):
    if re.fullmatch(r"\d{1,4}(?:\.\d{3})+", text):
        return float(text.replace(".", ""))
    cleaned = re.sub(r"[\s'’:]", "", text)
    if cleaned.count(".") + cleaned.count(",") > 1:
        return float(cleaned.replace(".", "").replace(",", ""))
    return float(cleaned.replace(",", "."))


def spans(text):
    clean = MASKED.sub(lambda match: " " * len(match[0]), text)
    seen = set()

    def emit(start, end, value, scaled=False, currency=False, period=False, is_range=False):
        # "3млн." is emitted both with and without the trailing dot: the dataset
        # contains both conventions as gold answers.
        for stop in dict.fromkeys((end, end - int(text[end - 1] == "."))):
            key = (start, stop)
            if key not in seen:
                seen.add(key)
                yield start, stop, value, scaled, currency, period, is_range

    def emit_variants(start, variants):
        # Каждый вариант: (конец спана, значение, шкала, валюта, достраивать_ли_период).
        for stop, value, scaled, currency, extend_period in variants:
            yield from emit(start, stop, value, scaled=scaled, currency=currency)
            if not extend_period:
                continue
            period = PERIOD_SUFFIX.match(clean, stop)
            if period:
                yield from emit(start, period.end(), value, scaled=scaled, currency=currency, period=True)

    def suffix_variants(end, value):
        """Все варианты одной суммы: само число, с валютой, с шкалой, шкала+валюта,
        композиты («1 млн 50», «2 нал»). Порядок в списке не важен."""
        variants = [(end, value, False, False, True)]
        currency = CURRENCY_SUFFIX.match(clean, end)
        if currency:
            variants.append((currency.end(), value, False, True, True))
        scale = SCALE_SUFFIX.match(clean, end)
        if scale:
            scaled_value = value * scale_value(scale[0])
            variants.append((scale.end(), scaled_value, True, False, True))
            tail_currency = CURRENCY_SUFFIX.match(clean, scale.end())
            if tail_currency:
                variants.append((tail_currency.end(), scaled_value, True, True, True))
            trailing = TRAILING.match(clean, scale.end())
            if trailing and trailing.start() == scale.end():
                # Composite amount: "1 млн 50" = 1_000_000 + 50*1000, "2миль500т" = 2_500_000.
                # A bare trailing number inherits the thousand unit from the main scale.
                extra = numeric_value(trailing[1]) * (scale_value(trailing[2]) if trailing[2] else 1_000)
                total = scaled_value + extra
                variants.append((trailing.end(), total, True, False, True))
                composed_currency = CURRENCY_SUFFIX.match(clean, trailing.end())
                if composed_currency:
                    variants.append((composed_currency.end(), total, True, True, False))
        nal = NAL_SUFFIX.match(clean, end)
        if nal:
            variants.append((nal.end(), value * 1_000_000 if value < 1000 else value, True, False, False))
        return variants

    for number in NUMBERS.finditer(clean):
        start, end = number.span()
        yield from emit_variants(start, suffix_variants(end, numeric_value(number[0])))
        # A dotted number can also be a price followed by punctuation or a smaller unit.
        separator = re.search(r"[.,]", number[0])
        if separator:
            cut = start + separator.start()
            yield from emit(start, cut, numeric_value(clean[start:cut]))

    for run in WORD_RUN.finditer(clean):
        words = list(TOKEN.finditer(run[0].lower()))
        subtotal, total = 0, 0
        for word in words:
            token = word[0]
            if token in WORDS:
                subtotal += WORDS[token]
            else:
                total += 500_000 if token == "полмиллиона" else (subtotal or 1) * scale_value(token)
                subtotal = 0
            yield from emit_variants(run.start(), suffix_variants(run.start() + word.end(), total + subtotal))
        if words and words[0][0] not in WORDS and words[-1][0] not in WORDS:
            # Inverted composite starting with a bare scale word: "тысяч 10" = 10_000,
            # "миллион 700" = 1_700_000. Runs that begin with a number word
            # ("две тысячи 500") follow additive composition and are left to the
            # per-word suffixes above.
            trailing = TRAILING.match(clean, run.end())
            if trailing:
                extra = numeric_value(trailing[1]) * (scale_value(trailing[2]) if trailing[2] else 1_000)
                if MILLION_WORD.fullmatch(words[-1][0]):
                    yield from emit(run.start(), trailing.end(), 1_000_000 + extra, scaled=True)
                elif THOUSAND_WORD.fullmatch(words[-1][0]):
                    yield from emit(run.start(), trailing.end(), extra, scaled=True)

    for match in RANGE.finditer(clean):
        tail = match["tail"]
        scale = SCALE_SUFFIX.match(clean, match.end("b")) if tail else None
        value = numeric_value(match["b"]) * (scale_value(scale[0]) if scale else 1)
        yield from emit(match.start(), match.end(), value, scaled=bool(scale), is_range=True)


def extract(chat):
    return [
        Candidate(turn, start, end, message["text"][start:end], value, scaled, currency, period, is_range)
        for turn, message in enumerate(chat.messages)
        if not message["side"]
        for start, end, value, scaled, currency, period, is_range in spans(message["text"])
    ]


def marked_text(chat, cand):
    text = chat.messages[cand.turn]["text"]
    return (
        text[max(0, cand.start - 190) : cand.start]
        + " [ "
        + cand.answer
        + " ] "
        + text[cand.end : cand.end + 190]
    )


def features(chat, candidates):
    values = sorted({cand.value for cand in candidates}, reverse=True)
    ranks = {value: rank for rank, value in enumerate(values)}
    for cand in candidates:
        text = chat.messages[cand.turn]["text"]
        left, right = text[max(0, cand.start - 75) : cand.start], text[cand.end : cand.end + 75]
        left_words, right_words = TOKEN.findall(left.lower()), TOKEN.findall(right.lower())
        row = {
            "vertical": chat.vertical,
            "prev_word": left_words[-1] if left_words else "",
            "next_word": right_words[0] if right_words else "",
            "log_value": math.log1p(cand.value),
            "log_max": math.log1p(values[0]),
            "rank": ranks[cand.value],
            "scaled": cand.scaled,
            "currency": cand.currency,
            "period": cand.period,
            "is_range": cand.is_range,
            "digit_count": sum(c.isdigit() for c in cand.answer),
            "answer_length": len(cand.answer),
            "candidate_count": len(candidates),
            "turn": cand.turn,
            "turn_count": len(chat.messages),
            "message_length": len(text),
            "start": cand.start,
            "end_distance": len(text) - cand.end,
            "ends_dot": cand.answer.endswith("."),
            "ends_midword": cand.end < len(text) and text[cand.end].isalnum(),
            "question": "?" in text,
        }
        for i, cue in enumerate(CUES):
            row[f"left_{i}"] = bool(cue.search(left))
            row[f"right_{i}"] = bool(cue.search(right))
        yield row
