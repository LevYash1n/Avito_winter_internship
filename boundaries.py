"""Fit the two models that select verbatim spans from a dialogue."""
import re
from dataclasses import replace

import numpy as np
from scipy.special import log_softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from data import ESCAPE, NUMBER, PLACEHOLDER, mask_unicode_codes
from model import RankingData

NONE = "NONE"


SPACE = r"[^\S\r\n]"


SCALE = r"(?:тысяча|тысячи|тысяч|тыс|миллионов|миллиона|миллион|млн|мил|лям(?:а|ов)?|[кkт])"


CURRENCY = r"(?:₽|рублей|рубля|рубль|руб|рубл|р)"


SUFFIX = re.compile(
    rf"{SPACE}*(?:т\.?{SPACE}*р|{SCALE}(?:\.?{SPACE}*{CURRENCY})?|{CURRENCY})(?!\w)",
    re.IGNORECASE,
)


def original_number(candidate):
    """Locate the original number before placeholder removal."""
    original = candidate.messages[candidate.turn]
    start = candidate.char_start
    for placeholder in PLACEHOLDER.finditer(original):
        if placeholder.start() > start:
            break
        start += placeholder.end() - placeholder.start()
    number = NUMBER.match(original, start)
    if candidate.clean and (number is None or number[0] != candidate.raw):
        # A code adjacent to a number may change the original regex match.
        number = NUMBER.match(mask_unicode_codes(original), start)
    if number is None or (candidate.clean and original[number.start():number.end()] != candidate.raw):
        raise ValueError(f"Cannot map number to buyer message at position {start}")
    return original, number


def price_fragment(candidate):
    """Map the candidate back to the untouched buyer message before slicing."""
    original, number = original_number(candidate)
    suffix = SUFFIX.match(original, number.end())
    return original[number.start():suffix.end() if suffix else number.end()]


MAX_SUFFIX = 36


TOKEN = re.compile(r"[а-яёa-z]+|\d+|[^\s]", re.I)


BUDGET_WORD = re.compile(r"\b(?:максимум|потолок)\b", re.I)


def normalize_suffix(text):
    return re.sub(r"[^\S\r\n]+", " ", text.casefold())


def is_end_boundary(text, end):
    return end == len(text) or not (text[end - 1].isalnum() and text[end].isalnum())


def anchored_train_examples(rows, targets):
    for row in rows:
        gold = targets[row.chat_id]
        if gold == "NONE":
            continue
        matching = []
        for candidate in row.candidates:
            text, number = original_number(candidate)
            if not gold.startswith(number.group()) or not text.startswith(gold, number.start()):
                continue
            tail = gold[len(number.group()):]
            if (len(tail) <= MAX_SUFFIX and not re.search(r"[\d\r\n]", tail)
                    and is_end_boundary(text, number.start() + len(gold))):
                matching.append((candidate, tail))
        if len(matching) == 1:
            anchor, tail = matching[0]
            yield anchor, gold, tail


def fragments(candidate, suffixes):
    text, number = original_number(candidate)
    remaining = text[number.end():number.end() + MAX_SUFFIX]
    alternatives = {number.group(), price_fragment(candidate)}
    for length, char in enumerate(remaining, 1):
        if char in "\r\n":
            break
        if char.isspace():
            continue
        tail = remaining[:length]
        if normalize_suffix(tail) in suffixes and is_end_boundary(text, number.end() + length):
            alternatives.add(number.group() + tail)
    # Keep the original result first for deterministic ties.
    baseline = price_fragment(candidate)
    return sorted(alternatives, key=lambda span: (span != baseline, len(span), span))


def features(candidate, fragment):
    text, number = original_number(candidate)
    boundary = number.start() + len(fragment)
    tail = normalize_suffix(fragment[len(number.group()):])
    remainder = normalize_suffix(text[boundary:boundary + 50])
    before = TOKEN.findall(text[max(0, number.start() - 50):number.start()].casefold())
    after = TOKEN.findall(remainder)
    baseline = price_fragment(candidate)
    result = {
        "tail": tail,
        "baseline_tail": normalize_suffix(baseline[len(number.group()):]),
        "vertical": candidate.vertical,
        "vertical_tail": candidate.vertical + "|" + tail,
        "is_baseline": int(fragment == baseline),
        "tail_length": len(tail),
        "following_space": int(remainder.startswith(" ")),
        "end_of_message": int(not remainder.strip()),
        "last_char": fragment[-1],
        "first_after": after[0] if after else "",
        "tail_first_after": tail + "|" + (after[0] if after else ""),
        "tail_next_char": tail + "|" + remainder[:1],
        "number_shape": re.sub(r"\d", "#", number.group()),
    }
    for i, word in enumerate(reversed(before[-3:]), 1):
        result[f"before_{i}"] = word
    for i, word in enumerate(after[:3], 1):
        result[f"after_{i}"] = word
    return result


def train_boundary_ranker(train, targets):
    examples = list(anchored_train_examples(train, targets))
    suffixes = {normalize_suffix(tail) for _, _, tail in examples}
    feature_rows, labels = [], []
    ambiguous = 0
    for candidate, gold, _ in examples:
        choices = fragments(candidate, suffixes)
        if gold not in choices or len(choices) == 1:
            continue
        ambiguous += 1
        feature_rows.extend(features(candidate, item) for item in choices)
        labels.extend(int(item == gold) for item in choices)
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(feature_rows)
    ranker = LogisticRegression(C=1.0, max_iter=1000)
    ranker.fit(matrix, labels)
    stats = {"anchored_train": len(examples), "train_with_alternatives": ambiguous,
             "training_fragments": len(labels), "learned_suffixes": len(suffixes)}
    return vectorizer, ranker, suffixes, stats


def rank_boundaries(candidate, alternatives, vectorizer, ranker):
    if len(alternatives) == 1:
        return alternatives[0], alternatives[0]
    scores = ranker.decision_function(vectorizer.transform(
        [features(candidate, fragment) for fragment in alternatives]
    ))
    unfiltered = alternatives[scores.argmax()]
    # The task excludes words that describe the buyer's budget limit.
    _, number = original_number(candidate)
    allowed = [
        i for i, fragment in enumerate(alternatives)
        if not BUDGET_WORD.search(fragment[len(number.group()):])
    ]
    return alternatives[max(allowed, key=lambda i: scores[i])], unfiltered


COMPOUND = re.compile(
    r"(?<!\w)(?:(?:\d{1,2}\s*)?(?:миллион(?:а|ов)?|лям(?:а|ов)?)|\d{1,2}\s*(?:млн|мил[ьл]?|м))"
    r"\.?[^\S\r\n]*\d{2,3}(?:[.,]000)?(?:[^\S\r\n]*(?:тысяч\w*|тыс\.?|т\.?)"
    r"(?:\s*(?:рублей|руб|р))?|\s*р)?(?!\w)", re.I)


PREFIX = re.compile(r"(?<!\w)(?:тысяч|тыс\.?)\s+\d{1,3}(?!\w)", re.I)


PERIOD = re.compile(r"(?:\s*/\s*(?:месяц|мес)|\s+в\s+месяц|\s*\+\s*(?:ку|коммуналка|счетчики))(?!\w)", re.I)


def clean_indices(rows):
    indices = []
    for row in rows:
        keep = []
        for i, candidate in enumerate(row.candidates):
            text, number = original_number(candidate)
            if not any(m.start() < number.end() and number.start() < m.end() for m in ESCAPE.finditer(text)):
                keep.append(i)
        indices.append(keep)
    return indices


def clean_rows(rows, indices):
    return [
        replace(row, candidates=[
            replace(row.candidates[i], messages=tuple(
                mask_unicode_codes(msg) for msg in row.candidates[i].messages
            )) for i in keep
        ]) for row, keep in zip(rows, indices, strict=True)
    ]


def existing_range(candidate, spans):
    text, anchor = original_number(candidate)
    bounds = {(anchor.start(), anchor.start()+len(s)): "legacy" for s in spans
              if text.startswith(s, anchor.start())}
    for pattern, kind in ((COMPOUND, "compound"), (PREFIX, "prefix")):
        for match in pattern.finditer(text):
            if match.start() <= anchor.start() and anchor.end() <= match.end():
                bounds[match.span()] = kind
    if candidate.vertical == "Realty":
        for start, end in list(bounds):
            if start != anchor.start():
                continue
            match = PERIOD.match(text, end)
            if match:
                # Keep the conditions as separate options for the boundary model.
                bounds[start, match.end()] = "period"
    return [
        (text[start:end], kind, start, end)
        for (start, end), kind in sorted(bounds.items())
        if not BUDGET_WORD.search(text[anchor.end():end])
    ]


def boundary_features(candidate, option, preferred):
    fragment, kind, start, end = option
    text, number = original_number(candidate)
    left = text[start:number.start()].casefold()
    right = text[number.end():end].casefold()
    next_text = text[end:end+40].casefold()
    prev_text = text[max(0,start-40):start].casefold()
    return {
        "kind": kind, "vertical": candidate.vertical, "vertical_kind": candidate.vertical + "_" + kind,
        "left": left, "right": re.sub(r"\d+", "#", right),
        "next": next_text.strip().split()[0] if next_text.strip() else "",
        "prev": prev_text.strip().split()[-1] if prev_text.strip() else "",
        "preferred": float(fragment == preferred), "last_char": fragment[-1],
        "ends_at_message": float(not next_text.strip()), "length": len(fragment),
        "starts_before_number": float(start < number.start()),
        "numbers_in_tail": float(bool(re.search(r"\d", right))),
    }


class Boundaries:
    def __init__(self, fit, gold):
        self.legacy = train_boundary_ranker(fit, gold)
        examples, labels = [], []
        for row in fit:
            target = gold[row.chat_id]
            if target == NONE:
                continue
            for candidate in row.candidates:
                preferred, options = self.options(candidate)
                if len(options) > 1 and any(x[0] == target for x in options):
                    examples.extend(boundary_features(candidate, x, preferred) for x in options)
                    labels.extend(x[0] == target for x in options)
        self.vectorizer = DictVectorizer()
        self.model = LogisticRegression(C=1, max_iter=500)
        self.model.fit(self.vectorizer.fit_transform(examples), labels)

    def options(self, candidate):
        vectorizer, ranker, suffixes, _ = self.legacy
        spans = fragments(candidate, suffixes)
        preferred = rank_boundaries(candidate, spans, vectorizer, ranker)[0]
        return preferred, existing_range(candidate, spans + [candidate.raw, price_fragment(candidate)])

    def prepare(self, rows, gold, clean, vectors):
        indices = clean_indices(rows) if clean else [list(range(len(row.candidates))) for row in rows]
        model_rows = clean_rows(rows, indices) if clean else rows
        offsets = np.cumsum([0, *(len(row.candidates) for row in rows)])
        legacy, all_options, weights = [], [], []
        for row, keep in zip(rows, indices, strict=True):
            candidates = [row.candidates[i] for i in keep]
            choices = [self.options(c) for c in candidates]
            legacy.append([preferred for preferred, _ in choices])
            flat = [
                boundary_features(c, opt, preferred)
                for c, (preferred, opts) in zip(candidates, choices, strict=True) for opt in opts
            ]
            logits = self.model.decision_function(self.vectorizer.transform(flat)) if flat else []
            pos = 0
            items = []
            for _, opts in choices:
                end = pos+len(opts)
                log_probs = log_softmax(logits[pos:end])
                items.append([(opt[0], float(score)) for opt, score in zip(opts, log_probs, strict=True)])
                pos = end
            all_options.append(items)
            weights.append(np.asarray([
                np.logaddexp.reduce([prob for text, prob in opts if text == gold[row.chat_id]], initial=-np.inf)
                for opts in items
            ], dtype=np.float32))
        sliced = (np.concatenate([
            vectors[offsets[i] + np.asarray(keep, dtype=np.int64)] for i, keep in enumerate(indices)
        ]) if vectors is not None else np.empty((sum(map(len, legacy)), 0)))
        data = RankingData(model_rows, legacy, [gold[row.chat_id] for row in rows], sliced)
        data.boundary_gold_weights = weights
        return data, all_options
