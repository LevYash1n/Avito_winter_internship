"""Generate answer.csv and optionally score the same pipeline on val.csv."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

import model
from boundaries import Boundaries, train_boundary_ranker, fragments, rank_boundaries
from data import VERTICALS, load_rows, read_targets

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights"


def load_boundary_models(train_path):
    rows = load_rows(train_path)
    labels = defaultdict(set)
    with train_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            labels[row["chat_id"]].add(row["target"])
    # Experiment 14 kept one row per chat, excluding conflicting targets.
    agreed = {cid: next(iter(targets)) for cid, targets in labels.items() if len(targets) == 1}
    keep = sorted({row.chat_id: i for i, row in enumerate(rows) if row.chat_id in agreed}.values())
    with threadpool_limits(limits=6, user_api="blas"):
        legacy = train_boundary_ranker(rows, read_targets(train_path))
        extended = Boundaries([rows[i] for i in keep], agreed)
    return legacy, extended


def prepare(rows, gold, embeddings, boundary_model):
    vectorizer, ranker, suffixes, _ = boundary_model
    rendered = [
        [rank_boundaries(c, fragments(c, suffixes), vectorizer, ranker)[0]
         for c in row.candidates]
        for row in rows
    ]
    if sum(map(len, rendered)) != len(embeddings):
        raise ValueError("Embeddings and candidates are out of sync")
    return model.RankingData(rows, rendered, [gold[row.chat_id] for row in rows], embeddings)


def embeddings(encoder, tokenizer, rows, label):
    dialogues, count = model.tokenize_dialogues(rows, tokenizer)
    windows = model.context_windows(dialogues, 1, 1, tokenizer)
    device = next(encoder.parameters()).device
    precision = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    with precision:
        return model.extract(encoder, tokenizer, windows, count, label, 64 if device.type == "cuda" else 16)


def rising(row, spans, scores, base):
    if base == "NONE" or row.vertical not in ("Goods", "Transport") or len(spans) < 2:
        return base
    a, b = np.argsort(-np.asarray(scores), kind="stable")[:2]
    first, second = row.candidates[a], row.candidates[b]
    if scores[b] >= 0 and first.turn < second.turn and first.value < second.value <= first.value * 1.35:
        return spans[b]
    return base


def predict(rows, gold, encoder, head, tokenizer, legacy, extended, label):
    clean, options = extended.prepare(rows, gold, clean=True, vectors=None)
    if any(len(a.candidates) != len(b.candidates) for a, b in zip(rows, clean.rows, strict=True)):
        raise ValueError("Prediction rows must be loaded with clean=True")
    vectors = embeddings(encoder, tokenizer, clean.rows, label)
    data = prepare(rows, gold, vectors, legacy)
    base, margins = model.predict_listwise(head, data)
    cuts = np.cumsum([len(x) for x in data.fragments])[:-1]
    scores_by_dialogue = np.split(margins, cuts)
    raised = [
        rising(row, spans, scores, original)
        for row, spans, scores, original in zip(rows, data.fragments, scores_by_dialogue, base, strict=True)
    ]
    expanded = []
    for scores, variants in zip(scores_by_dialogue, options, strict=True):
        best, text = max(
            ((float(score) + p, option)
             for score, candidates in zip(scores, variants, strict=True) for option, p in candidates),
            default=(-np.inf, "NONE"), key=lambda item: item[0],
        )
        expanded.append(text if best >= 0 else "NONE")
    combined = [p if p != original else q for original, p, q in zip(base, raised, expanded, strict=True)]
    return {"direct": base, "exp11": raised, "exp14": expanded, "combined": combined}


def scores(rows, gold, predictions):
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for row, prediction in zip(rows, predictions, strict=True):
        target = gold[row.chat_id]
        p = counts[row.vertical]
        p[0] += prediction != "NONE"
        p[1] += target != "NONE"
        p[2] += prediction == target != "NONE"
    verticals = {v: 2 * c / (p + t) if p + t else 0.0 for v, (p, t, c) in counts.items()}
    return {"macro_f1": sum(verticals.values()) / len(verticals), "verticals": verticals}


def write_predictions(source, output, ids, prices, *, check_spans=True):
    expected = list(zip(ids, prices, strict=True))
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chat_id")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for (chat_id, price), row in zip(expected, csv.DictReader(stream, strict=True), strict=True):
            if chat_id != row["chat_id"] or not price or price != price.strip():
                raise ValueError(f"Invalid ID or prediction for {chat_id}")
            if check_spans and price != "NONE" and not any(
                msg["side"] is False and price in msg["text"] for msg in json.loads(row["payload"])
            ):
                raise ValueError(f"Prediction is not copied verbatim from buyer text for {chat_id}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(expected)
    with temporary.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["chat_id", "target_price"] or list(map(tuple, reader)) != expected:
            raise ValueError("CSV round trip failed")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--evaluate", action="store_true", help="Also print exact macro-F1 on val.csv")
    args = parser.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(6)
    paths = {name: args.data_dir / f"{name}.csv" for name in ("train", "val", "test")}
    for name in (("train", "val", "test") if args.evaluate else ("train", "test")):
        if not paths[name].is_file():
            parser.error(f"Missing {paths[name]}")
    weights = args.weights.resolve()
    checkpoint = args.checkpoint or weights / "epoch_7_inference.pt"
    if (weights / "pytorch_model.bin").stat().st_size < 1_000_000:
        parser.error("FP16 weights are a Git LFS pointer. Run git lfs pull.")
    tokenizer = AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    encoder, head = model.restore(weights, checkpoint, device)
    legacy, extended = load_boundary_models(paths["train"])
    if args.evaluate:
        val, gold = load_rows(paths["val"], clean=True), read_targets(paths["val"])
        variants = predict(val, gold, encoder, head, tokenizer, legacy, extended, "val")
        print(json.dumps({key: scores(val, gold, value) for key, value in variants.items()}, indent=2))
    test = load_rows(paths["test"], clean=True)
    ids = [row.chat_id for row in test]
    result = predict(test, dict.fromkeys(ids, "NONE"), encoder, head, tokenizer, legacy, extended, "test")
    if args.output.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("Output must differ from the input CSV files")
    write_predictions(paths["test"], args.output, ids, result["combined"])
    print(f"Saved {len(ids)} predictions to {args.output}")


if __name__ == "__main__":
    main()
