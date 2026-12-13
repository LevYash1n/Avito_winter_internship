"""Reproduce the listwise head and experiment 10 LoRA training."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

import model
from boundaries import train_boundary_ranker
from data import load_rows, read_targets
from run import embeddings, prepare, scores
from training_core import batches_for_epoch, prepare_windows, train_batch

BASE_MODEL = "ai-forever/ruRoberta-large"
BASE_REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def cpu_state(module):
    return {name: param.detach().cpu() for name, param in module.state_dict().items()}


def evaluate(encoder, head, tokenizer, rows, gold, legacy, label):
    encoder.eval()
    head.eval()
    data = prepare(rows, gold, embeddings(encoder, tokenizer, rows, label), legacy)
    predictions, _ = model.predict_listwise(head, data)
    return scores(rows, gold, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("trained"))
    parser.add_argument("--mode", choices=("head", "lora"), default="lora")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--head-checkpoint", type=Path, help="Reuse a frozen head from --mode head")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1010)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    if min(args.epochs, args.batch_size, args.token_budget) < 1:
        parser.error("Epochs and batch limits must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = (args.data_dir / f"{name}.csv" for name in ("train", "val"))
    train, val = load_rows(train_path), load_rows(val_path)
    train_gold, val_gold = read_targets(train_path), read_targets(val_path)
    with threadpool_limits(limits=6, user_api="blas"):
        legacy = train_boundary_ranker(train, train_gold)
    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    local = Path(args.base_model).is_dir()
    revision = None if local else args.revision
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=True, local_files_only=local, revision=revision,
    )
    encoder = model.load_encoder(args.base_model, device, local=local, revision=revision).requires_grad_(False)
    if args.head_checkpoint:
        head = model.DialogueRanker(encoder.config.hidden_size, contextual_none=True).to(device)
        head.load_state_dict(torch.load(args.head_checkpoint, map_location="cpu", weights_only=True)["head"])
    else:
        encoder = encoder.to(device).eval()
        train_vectors = embeddings(encoder, tokenizer, train, "frozen train")
        initial = prepare(train, train_gold, train_vectors, legacy)
        head, details = model.train_listwise(initial, contextual_none=True)
        print("Head training:", json.dumps(details), flush=True)
        if args.mode == "head":
            save(args.output_dir / "frozen_head.pt", {"head": cpu_state(head)})
            print(json.dumps(evaluate(encoder, head, tokenizer, val, val_gold, legacy, "val"), indent=2))
            return
        encoder.cpu()
        del initial, train_vectors
    if args.mode == "head":
        parser.error("--head-checkpoint is used when continuing to LoRA")

    rank, alpha = 8, 16
    encoder = model.add_lora(encoder, rank, alpha).to(device)
    adapter_params = {name: p for name, p in encoder.named_parameters() if p.requires_grad}
    params = [*adapter_params.values(), *head.parameters()]
    optimizer = torch.optim.AdamW([
        {"params": adapter_params.values(), "lr": args.learning_rate},
        {"params": head.parameters(), "lr": args.head_learning_rate},
    ], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    count = sum(len(row.candidates) for row in train)
    data = prepare(train, train_gold, np.empty((count, 0), dtype=np.float32), legacy)
    _, windows, offsets = prepare_windows(data, tokenizer)
    selected = model.usable_rows(data)
    history = []
    for epoch in range(1, args.epochs + 1):
        if epoch == 3:
            # The historical run resumed from epoch 2 with this reseed.
            torch.manual_seed(args.seed + 2)
        encoder.train()
        head.train()
        batches = batches_for_epoch(selected, windows, args.batch_size, random.Random(args.seed + epoch))
        total, updates = 0.0, 0
        for step, indices in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss, nll = train_batch(encoder, head, data, windows, offsets, indices,
                                    tokenizer.pad_token_id, args.token_budget)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += scaler.get_scale() >= old_scale
            total += float(nll) * len(indices)
            if step == 1 or step % 50 == 0 or step == len(batches):
                print(f"epoch {epoch}, step {step}/{len(batches)}, updates={updates}", flush=True)
        if not updates:
            raise RuntimeError("GradScaler skipped every optimizer step")
        save(args.output_dir / f"epoch_{epoch}.pt", {
            "adapters": {name: p.detach().cpu() for name, p in adapter_params.items()},
            "head": cpu_state(head),
            "epoch": epoch,
            "config": {"rank": rank, "alpha": alpha},
        })
        result = evaluate(encoder, head, tokenizer, val, val_gold, legacy, f"val epoch {epoch}")
        history.append({"epoch": epoch, "train_nll": total / len(selected), **result})
        (args.output_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
