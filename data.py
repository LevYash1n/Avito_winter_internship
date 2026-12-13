"""Parse Avito CSV rows and locate numeric spans in buyer turns."""
import csv
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


VERTICALS = ("Goods", "Transport", "Realty", "Services")


PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


GROUP_SEPARATORS = " \u00a0\u202f'’"


NUMBER = re.compile(
    rf"(?<!\d)(?:(?P<grouped>\d+(?:[{GROUP_SEPARATORS}]\d{{3}})+(?!\d)(?:[.,]\d+)?)"
    r"|(?P<grouped_dots>\d{1,3}(?:\.\d{3})+(?!\d)(?:,\d+)?)"
    r"|\d+(?:[.,]\d+)?)"
)


RANGE_SEPARATOR = re.compile(r"\s*(?:[-–—]|до)\s*", re.IGNORECASE)


def number_value(match):
    text = match.group()
    if match.group("grouped_dots") is not None:
        text = text.replace(".", "")
    else:
        text = text.translate(str.maketrans("", "", GROUP_SEPARATORS))
    return Fraction(text.replace(",", "."))


def target_number(target):
    matches = list(NUMBER.finditer(target))
    if len(matches) == 1:
        return number_value(matches[0])
    if len(matches) == 2:
        first, second = matches
        if RANGE_SEPARATOR.fullmatch(target[first.end():second.start()]):
            return max(number_value(first), number_value(second))
    return None


@dataclass
class Candidate:
    value: Fraction
    raw: str
    text: str
    before: str
    after: str
    turn: int
    char_start: int
    messages: tuple[str, ...]
    sides: tuple[bool, ...]
    vertical: str
    clean: bool = False


@dataclass
class Dialog:
    chat_id: str
    vertical: str
    positive: bool
    target: Fraction | None
    candidates: list[Candidate]


ESCAPE = re.compile(r"\\u[0-9A-Fa-f]{4}")


def mask_unicode_codes(text):
    return ESCAPE.sub(lambda match: " " * len(match[0]), text)


def load_rows(path: Path, *, clean=False) -> list[Dialog]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, strict=True):
            messages = json.loads(row["payload"])
            texts = tuple(m["text"] for m in messages)
            sides = tuple(m["side"] for m in messages)
            candidates = []
            for turn, message in enumerate(messages):
                if message["side"] is not False:
                    continue
                text = message["text"]
                if clean:
                    text = mask_unicode_codes(text)
                text = PLACEHOLDER.sub("", text)
                for match in NUMBER.finditer(text):
                    lo, hi = max(0, match.start() - 70), min(len(text), match.end() + 70)
                    candidates.append(Candidate(
                        number_value(match), match.group(), text,
                        text[lo:match.start()], text[match.end():hi], turn,
                        match.start(), texts, sides, row["vertical"], clean,
                    ))
            positive = row.get("target", "NONE") != "NONE"
            rows.append(Dialog(row["chat_id"], row["vertical"], positive,
                               target_number(row["target"]) if positive else None, candidates))
    return rows


def read_targets(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["chat_id"]: row["target"] for row in csv.DictReader(file)}
