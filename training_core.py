"""Training batches and listwise loss used by experiment 10."""
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import model as ranking


def prepare_windows(data, tokenizer):
    dialogues, count = ranking.tokenize_dialogues(data.rows, tokenizer)
    windows = ranking.context_windows(dialogues, 1, 1, tokenizer)
    counts = [len(spans) for spans in data.fragments]
    offsets = np.cumsum([0, *counts])
    if offsets[-1] != count:
        raise ValueError("Candidate windows and price fragments are out of sync")
    owner = np.repeat(np.arange(len(counts)), counts)
    by_chat = [[] for _ in counts]
    for window in windows:
        by_chat[owner[window.spans[0][0]]].append(window)
    return windows, by_chat, offsets


def batches_for_epoch(selected, by_chat, batch_size, rng):
    shuffled = list(selected)
    rng.shuffle(shuffled)
    batches = []
    bucket_size = batch_size * 32
    for start in range(0, len(shuffled), bucket_size):
        bucket = shuffled[start:start + bucket_size]
        bucket.sort(key=lambda i: max(len(w.ids) for w in by_chat[i]))
        batches.extend(bucket[j:j + batch_size] for j in range(0, len(bucket), batch_size))
    rng.shuffle(batches)
    return batches


def window_tensors(windows, pad_id):
    width = (len(windows[-1][0].ids) + 7) // 8 * 8
    ids = np.full((len(windows), width), pad_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    spans = []
    for row, (window, shift) in enumerate(windows):
        size = len(window.ids)
        ids[row, :size] = window.ids
        mask[row, :size] = 1
        spans.extend((index + shift, row, left, right) for index, left, right in window.spans)
    order, rows, left, right = np.asarray(spans).T
    tensors = tuple(torch.as_tensor(array.copy(), device="cuda") for array in (ids, mask, rows, left, right))
    return order, tensors


def train_batch(encoder, head, data, by_chat, offsets, indices, pad_id, token_budget):
    start = 0
    windows = []
    for i in indices:
        windows.extend((window, start - offsets[i]) for window in by_chat[i])
        start += len(data.fragments[i])
    windows.sort(key=lambda item: len(item[0].ids))

    def encode(ids, mask, rows, left, right):
        with torch.autocast("cuda", dtype=torch.float16):
            hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        sums = nn.functional.pad(hidden.cumsum(dim=1, dtype=torch.float32), (0, 0, 1, 0))
        return (sums[rows, right] - sums[rows, left]) / (right - left)[:, None]

    vectors = []
    orders = []
    start = 0
    while start < len(windows):
        stop = start + 1
        while stop < len(windows):
            width = (len(windows[stop][0].ids) + 7) // 8 * 8
            if (stop - start + 1) * width > token_budget or stop - start >= 32:
                break
            stop += 1
        order, tensors = window_tensors(windows[start:stop], pad_id)
        vectors.append(checkpoint(encode, *tensors, use_reentrant=False))
        orders.append(order)
        start = stop
    positions = torch.as_tensor(np.argsort(np.concatenate(orders)), device="cuda")
    pooled = torch.cat(vectors).index_select(0, positions)
    batch = ranking.RankingData(
        [data.rows[i] for i in indices], [data.fragments[i] for i in indices],
        [data.targets[i] for i in indices], None,
    )
    packed = ranking.pack(batch, range(len(indices)))
    scores = head(pooled, packed)
    correct_scores = scores.masked_fill(~packed[2], -torch.inf)
    nll = (torch.logsumexp(scores, dim=1) - torch.logsumexp(correct_scores, dim=1)).mean()
    penalty = sum(parameter.square().sum() for parameter in head.parameters())
    return nll + 0.001 * penalty, nll.detach()
