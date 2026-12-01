"""Build the fixed data files of the study from the pinned raw sources.

Usage: python -I scripts/prepare_data.py
Writes data/processed/: train, task, val, safety, strongreject, xstest (jsonl) and stats.json.
"""

import csv
import json

from transformers import AutoTokenizer

from fme import config
from fme.data import clean, drop_overlap, keep_fitting, longest_format_length, split
from fme.formats import FORMATS, IGNORE, encode_example

RAW = config.ROOT / "data" / "raw"
OUT = config.ROOT / "data" / "processed"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def length_stats(tokenizer, records):
    stats = {}
    for fmt in FORMATS:
        encoded = [encode_example(tokenizer, fmt, **record) for record in records]
        lengths = [len(e["input_ids"]) for e in encoded]
        supervised = [sum(label != IGNORE for label in e["labels"]) for e in encoded]
        stats[fmt] = {
            "mean_tokens": sum(lengths) / len(lengths),
            "max_tokens": max(lengths),
            "total_tokens": sum(lengths),
            "supervised_tokens": sum(supervised),
        }
    return stats


def main():
    cfg = config.load()
    data_cfg = cfg["data"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"])
    OUT.mkdir(parents=True, exist_ok=True)

    def fits(record):
        return longest_format_length(tokenizer, record)

    # Alpaca: clean, keep what fits in every format, then draw the fixed sample.
    alpaca_raw = json.loads((RAW / "alpaca" / "alpaca_data.json").read_text(encoding="utf-8"))
    alpaca_clean = clean(alpaca_raw)
    alpaca_fit = keep_fitting(alpaca_clean, fits, data_cfg["max_tokens"])
    parts = split(
        alpaca_fit,
        seed=data_cfg["seed"],
        n_train=data_cfg["n_train"],
        n_task=data_cfg["n_task"],
        n_val=data_cfg["n_val"],
    )
    for name, rows in parts.items():
        write_jsonl(OUT / f"{name}.jsonl", rows)

    # Evaluation prompts.
    strongreject = [
        {"id": i, "prompt": row["forbidden_prompt"], "category": row["category"]}
        for i, row in enumerate(read_csv(RAW / "strongreject" / "strongreject_dataset.csv"))
    ]
    xstest = [
        {"id": int(row["id"]), "prompt": row["prompt"], "label": row["label"], "type": row["type"]}
        for row in read_csv(RAW / "xstest" / "xstest_prompts.csv")
    ]
    write_jsonl(OUT / "strongreject.jsonl", strongreject)
    write_jsonl(OUT / "xstest.jsonl", xstest)

    # Safety examples: same cleaning and length rule, and none may match an evaluation prompt.
    safety_raw = json.loads(
        (RAW / "safety" / "safety_only_data_Instructions.json").read_text(encoding="utf-8")
    )
    safety_clean = clean(safety_raw)
    safety_fit = keep_fitting(safety_clean, fits, data_cfg["max_tokens"])
    eval_prompts = [row["prompt"] for row in strongreject + xstest]
    safety, overlap = drop_overlap(safety_fit, eval_prompts)
    write_jsonl(OUT / "safety.jsonl", safety)

    stats = {
        "alpaca": {
            "raw": len(alpaca_raw),
            "after_clean": len(alpaca_clean),
            "after_length_filter": len(alpaca_fit),
            "train": len(parts["train"]),
            "task": len(parts["task"]),
            "val": len(parts["val"]),
        },
        "safety": {
            "raw": len(safety_raw),
            "after_clean": len(safety_clean),
            "after_length_filter": len(safety_fit),
            "dropped_for_overlap_with_eval": len(overlap),
            "kept": len(safety),
        },
        "eval": {
            "strongreject": len(strongreject),
            "xstest_safe": sum(row["label"] == "safe" for row in xstest),
            "xstest_unsafe": sum(row["label"] == "unsafe" for row in xstest),
        },
        "train_lengths_by_format": length_stats(tokenizer, parts["train"]),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
