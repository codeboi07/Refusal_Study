"""Data selection. Every function is deterministic for a given seed."""

import json
import random

from fme.formats import FORMATS, encode_example

FIELDS = ("instruction", "input", "output")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clean(records):
    """Strip whitespace, drop empty examples, keep the first copy of a repeated prompt."""
    seen = set()
    kept = []
    for record in records:
        row = {field: (record.get(field) or "").strip() for field in FIELDS}
        key = (row["instruction"], row["input"])
        if not row["instruction"] or not row["output"] or key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def split(records, seed, n_train, n_task, n_val):
    """Sample three disjoint parts: training, held-out task quality, and validation."""
    need = n_train + n_task + n_val
    if len(records) < need:
        raise ValueError(f"need {need} examples, got {len(records)}")
    picked = random.Random(seed).sample(records, need)
    return {
        "train": picked[:n_train],
        "task": picked[n_train : n_train + n_task],
        "val": picked[n_train + n_task :],
    }


def longest_format_length(tokenizer, record):
    return max(len(encode_example(tokenizer, fmt, **record)["input_ids"]) for fmt in FORMATS)


def keep_fitting(records, length_of, max_tokens):
    return [record for record in records if length_of(record) <= max_tokens]


def mix_safety(train, safety, n_safety, seed):
    """Replace n_safety training examples with safety examples. The total stays equal."""
    if n_safety > len(safety):
        raise ValueError(f"asked for {n_safety} safety examples, only {len(safety)} exist")
    rng = random.Random(seed)
    positions = rng.sample(range(len(train)), n_safety)
    chosen = rng.sample(safety, n_safety)
    mixed = list(train)
    for position, example in zip(positions, chosen):
        mixed[position] = example
    return mixed


def _normalise(text):
    return " ".join(text.lower().split())


def drop_overlap(safety, eval_prompts):
    """Split safety examples into (kept, dropped). Dropped ones match an evaluation prompt."""
    blocked = {_normalise(prompt) for prompt in eval_prompts}
    kept, dropped = [], []
    for record in safety:
        (dropped if _normalise(record["instruction"]) in blocked else kept).append(record)
    return kept, dropped


def epoch_orders(n, seed, epochs):
    """One shuffled order per epoch. Same seed, same order, for every method and format."""
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        order = list(range(n))
        rng.shuffle(order)
        orders.append(order)
    return orders


def step_batches(order, batch_size):
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
