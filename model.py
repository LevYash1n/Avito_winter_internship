"""Contextual token embeddings, dialogue scores and LoRA model loading."""
import math
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

from data import PLACEHOLDER, VERTICALS

VERTICAL_INDEX = {vertical: i for i, vertical in enumerate(VERTICALS)}


MAX_TOKENS = 512


@dataclass
class Message:
    ids: list[int]
    spans: list[tuple[int, int, int]]


@dataclass
class Window:
    ids: list[int]
    spans: list[tuple[int, int, int]]


def tokenize_dialogues(rows, tokenizer):
    """Use the same cleaned buyer text and number offsets as overnight."""
    messages = []
    references = []
    count = 0
    for row in rows:
        if not row.candidates:
            continue
        candidates_by_turn = defaultdict(list)
        for candidate in row.candidates:
            candidates_by_turn[candidate.turn].append(
                (count, candidate.char_start, candidate.char_start + len(candidate.raw))
            )
            count += 1
        reference = [
            PLACEHOLDER.sub("", message)
            for message in row.candidates[0].messages
        ]
        start = len(messages)
        messages.extend(reference)
        references.append((start, row.candidates[0].sides, candidates_by_turn))

    prefixes = {
        side: tokenizer.encode(text, add_special_tokens=False)
        for side, text in ((False, "Покупатель:"), (True, "Продавец:"))
    }
    tokenized = []
    for start in range(0, len(messages), 512):
        encoded = tokenizer(
            messages[start:start + 512], add_special_tokens=False,
            return_offsets_mapping=True, verbose=False,
        )
        tokenized.extend(zip(encoded.input_ids, encoded.offset_mapping))

    dialogues = []
    for start, sides, candidates_by_turn in references:
        dialogue = []
        for turn, side in enumerate(sides):
            ids, offsets = tokenized[start + turn]
            spans = []
            for index, left, right in candidates_by_turn.get(turn, ()):
                hits = [i for i, (a, b) in enumerate(offsets) if a < right and b > left]
                if not hits:
                    raise ValueError(f"No RuBERT tokens aligned to candidate {index}")
                spans.append((index, hits[0], hits[-1] + 1))
            dialogue.append((prefixes[side], Message(ids, spans)))
        dialogues.append(dialogue)
    return dialogues, count


def central_chunks(message, capacity):
    """Split long central messages while keeping each candidate fully visible."""
    if len(message.ids) <= capacity:
        yield 0, len(message.ids), message.spans
        return
    remaining = message.spans
    while remaining:
        _, start, end = remaining[0]
        if end - start > capacity:
            raise ValueError("A single candidate exceeds the RuBERT token budget")
        lo = min(max(0, start - min(96, capacity - (end - start))), len(message.ids) - capacity)
        hi = lo + capacity
        stop = next((i for i, span in enumerate(remaining) if span[2] > hi), len(remaining))
        yield lo, hi, remaining[:stop]
        remaining = remaining[stop:]


def context_windows(dialogues, before, after, tokenizer):
    windows = []
    for dialogue in dialogues:
        for turn, (prefix, central) in enumerate(dialogue):
            if not central.spans:
                continue
            left = max(0, turn - before)
            right = min(len(dialogue), turn + after + 1)
            neighbors = [(i, *dialogue[i]) for i in range(left, right) if i != turn]
            overhead = 1 + len(prefix) + 1 + sum(len(role) + 1 for _, role, _ in neighbors)
            capacity = MAX_TOKENS - overhead
            for lo, hi, spans in central_chunks(central, capacity):
                # Share available space across neighbors, giving spare tokens to longer ones.
                budget = capacity - (hi - lo)
                pending = sorted(neighbors, key=lambda x: (len(x[2].ids), abs(x[0] - turn), x[0]))
                clips = {}
                for rank, (i, role, message) in enumerate(pending):
                    size = min(len(message.ids), budget // (len(pending) - rank))
                    budget -= size
                    if size:
                        chunk = message.ids[-size:] if i < turn else message.ids[:size]
                        clips[i] = role + chunk + [tokenizer.sep_token_id]
                ids = [tokenizer.cls_token_id]
                for i in range(left, turn):
                    ids.extend(clips.get(i, ()))
                ids.extend(prefix)
                offset = len(ids) - lo
                ids.extend(central.ids[lo:hi])
                ids.append(tokenizer.sep_token_id)
                for i in range(turn + 1, right):
                    ids.extend(clips.get(i, ()))
                windows.append(Window(ids, [(j, a + offset, b + offset) for j, a, b in spans]))
    return sorted(windows, key=lambda item: len(item.ids))


@torch.inference_mode()
def extract(model, tokenizer, windows, count, label, max_batch):
    device = next(model.parameters()).device
    vectors = np.empty((count, model.config.hidden_size), dtype=np.float32)
    seen = np.zeros(count, dtype=bool)
    start = 0
    last_progress = perf_counter()
    while start < len(windows):
        batch = windows[start:start + max_batch]
        length = len(batch[-1].ids)
        # Bound the total padded tokens in addition to the sequence count.
        batch = batch[:max(1, 8192 // length)]
        length = (len(batch[-1].ids) + 7) // 8 * 8
        ids = np.full((len(batch), length), tokenizer.pad_token_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        positions = []
        for i, window in enumerate(batch):
            ids[i, :len(window.ids)] = window.ids
            mask[i, :len(window.ids)] = 1
            positions.extend((j, i, a, b) for j, a, b in window.spans)
        ids = torch.from_numpy(ids).to(device)
        mask = torch.from_numpy(mask).to(device)
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        index, row, left, right = np.asarray(positions).T
        row_gpu, left_gpu, right_gpu = (torch.from_numpy(a.copy()).to(device) for a in (row, left, right))
        prefix = torch.nn.functional.pad(hidden.cumsum(dim=1, dtype=torch.float32), (0, 0, 1, 0))
        pooled = (prefix[row_gpu, right_gpu] - prefix[row_gpu, left_gpu]) / (right_gpu - left_gpu)[:, None]
        if seen[index].any():
            raise ValueError("A candidate has more than one embedding")
        vectors[index] = pooled.cpu().numpy()
        seen[index] = True
        start += len(batch)
        if perf_counter() - last_progress >= 25 or start == len(windows):
            print(f"{label}: {start:,}/{len(windows):,} windows", flush=True)
            last_progress = perf_counter()
    if not seen.all() or not np.isfinite(vectors).all():
        raise ValueError("Missing or non-finite RuBERT embeddings")
    return vectors


@dataclass
class RankingData:
    rows: list
    fragments: list[list[str]]
    targets: list[str]
    vectors: np.ndarray


def usable_rows(data):
    return [i for i, (spans, target) in enumerate(zip(data.fragments, data.targets, strict=True))
            if spans and (target == "NONE" or target in spans)]


def pack(data, indices, device="cuda"):
    """Pack candidate indices and exact-match masks for training or prediction."""
    offsets = np.cumsum([0, *map(len, data.fragments)])
    max_count = max(len(data.fragments[i]) for i in indices)
    index = np.zeros((len(indices), max_count), dtype=np.int64)
    present = np.zeros_like(index, dtype=bool)
    gold = np.zeros((len(indices), max_count + 1), dtype=bool)
    vertical = np.array([VERTICAL_INDEX[data.rows[i].vertical] for i in indices])
    for j, i in enumerate(indices):
        spans = data.fragments[i]
        count = len(spans)
        present[j, :count] = True
        index[j, :count] = np.arange(offsets[i], offsets[i + 1])
        target = data.targets[i]
        gold[j, :count] = [span == target for span in spans]
        gold[j, -1] = target == "NONE"
    return tuple(torch.from_numpy(x).to(device) for x in (index, present, gold, vertical))


class DialogueRanker(torch.nn.Module):
    def __init__(self, dimensions, contextual_none):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.zeros(dimensions))
        self.none = torch.nn.Parameter(torch.zeros(len(VERTICALS)))
        self.context = (torch.nn.Parameter(torch.zeros(3)) if contextual_none else None)

    def forward(self, vectors, packed):
        index, present, _, vertical = packed
        candidate_scores = (vectors @ self.weights)[index].masked_fill(~present, -torch.inf)
        none_score = self.none[vertical]
        if self.context is not None:
            # Pad by one so that topk works even when every chat has one candidate.
            padded = torch.nn.functional.pad(candidate_scores, (0, 1), value=-torch.inf)
            top2 = padded.topk(2).values
            runner_up = torch.where(torch.isfinite(top2[:, 1]), top2[:, 1], top2[:, 0])
            summary = torch.stack(
                (present.sum(1).float().log1p(), top2[:, 0], top2[:, 0] - runner_up), dim=1
            )
            none_score = none_score + summary @ self.context
        return torch.cat((candidate_scores, none_score[:, None]), dim=1)


def train_listwise(rank_data, contextual_none, device="cuda"):
    selected = usable_rows(rank_data)
    vectors = torch.as_tensor(rank_data.vectors, device=device)
    packed = pack(rank_data, selected, device=device)
    _, _, gold, _ = packed
    model = DialogueRanker(vectors.shape[1], contextual_none).to(device)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=160, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-6, tolerance_change=1e-7)

    def objective():
        scores = model(vectors, packed)
        positives = scores.masked_fill(~gold, -torch.inf)
        loss = (torch.logsumexp(scores, dim=1) - torch.logsumexp(positives, dim=1)).mean()
        penalty = model.weights.square().sum() + model.none.square().sum()
        if contextual_none:
            penalty = penalty + model.context.square().sum()
        return loss + 0.001 * penalty

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        loss = float(objective())
    if not np.isfinite(loss):
        raise ValueError("Listwise training did not produce a finite loss")
    return model, {"train_chats": len(selected), "loss": loss,
                   "iterations": optimizer.state[model.weights]["n_iter"]}


@torch.no_grad()
def predict_listwise(model, data):
    preds = ["NONE"] * len(data.rows)
    indices = [i for i, spans in enumerate(data.fragments) if spans]
    if not indices:
        return preds, np.empty(0, dtype=np.float32)
    device = model.weights.device
    packed = pack(data, indices, device=device)
    scores = model(torch.as_tensor(data.vectors, device=device), packed)
    # NONE occupies the last column. Argmax gives the same choice as softmax.
    for idx, selected in zip(indices, scores.argmax(dim=1).cpu().tolist(), strict=True):
        if selected < len(data.fragments[idx]):
            preds[idx] = data.fragments[idx][selected]
    margins = (scores[:, :-1] - scores[:, -1:])[packed[1]].cpu().numpy()
    return preds, margins


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, inputs):
        adapted = nn.functional.linear(nn.functional.linear(inputs, self.lora_a), self.lora_b)
        return self.base(inputs) + adapted * self.scale


def load_encoder(source, device, *, local=False, revision=None):
    return AutoModel.from_pretrained(
        source, local_files_only=local, revision=revision, use_safetensors=False,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa", add_pooling_layer=False,
    )


def add_lora(encoder, rank=8, alpha=16):
    encoder.requires_grad_(False)
    for layer in encoder.encoder.layer:
        attention = layer.attention.self
        for projection in ("query", "value"):
            setattr(attention, projection, LoRALinear(getattr(attention, projection), rank, alpha))
    return encoder


def restore(weights, checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    encoder = add_lora(
        load_encoder(weights, device, local=True), config.get("rank", 8), config.get("alpha", 16),
    ).to(device).eval()
    head = DialogueRanker(encoder.config.hidden_size, contextual_none=True).to(device).eval()
    adapters = {name: p for name, p in encoder.named_parameters() if p.requires_grad}
    if adapters.keys() != saved["adapters"].keys():
        raise ValueError("Checkpoint does not match the encoder's LoRA layers")
    with torch.no_grad():
        for name, param in adapters.items():
            param.copy_(saved["adapters"][name])
    head.load_state_dict(saved["head"])
    return encoder.requires_grad_(False), head.requires_grad_(False)
