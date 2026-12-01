"""Worst-case GPU memory and time of one training pass, for several token budgets.

A long run must not die of memory at step 800. So before any long run, this
script feeds each method the worst pass that a budget allows: the longest
training examples that fit the budget, and a full pass of 16 mid-length examples.

Usage: python scripts/memory_probe.py --method dora --tokens 1500 2000 3000
"""

import argparse
import time

import torch

from fme import config
from fme.data import read_jsonl
from fme.formats import encode_example
from fme.modeling import METHODS, add_adapter, load_base, load_tokenizer
from fme.train import PROCESSED, count_supervised, micro_batches, train_step


def worst_passes(examples, budget, batch_size):
    longest_first = sorted(examples, key=lambda e: len(e["input_ids"]), reverse=True)
    longest = len(longest_first[0]["input_ids"])
    long_pass = longest_first[: max(1, min(batch_size, budget // longest))]
    target = budget // batch_size
    by_closeness = sorted(examples, key=lambda e: abs(len(e["input_ids"]) - target))
    full_pass = [e for e in by_closeness if len(e["input_ids"]) <= target][:batch_size]
    return {"longest examples": long_pass, "16 mid-length examples": full_pass}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--tokens", nargs="+", type=int, required=True)
    args = parser.parse_args()

    cfg = config.load()
    device = "cuda:0"
    tokenizer = load_tokenizer(cfg)
    records = read_jsonl(PROCESSED / "train.jsonl")
    examples = [encode_example(tokenizer, "chatml", **record) for record in records]
    torch.manual_seed(0)
    model = add_adapter(load_base(cfg, METHODS[args.method]["quantized"], device), args.method, cfg)
    model.train()

    for budget in sorted(args.tokens):
        for name, batch in worst_passes(examples, budget, cfg["train"]["batch_size"]).items():
            passes = micro_batches(batch, budget)
            padded = max(len(p) * max(len(e["input_ids"]) for e in p) for p in passes)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                train_step(model, batch, budget, tokenizer.pad_token_id, device)
                peak = f"{torch.cuda.max_memory_allocated() / 2**30:5.2f} GB"
            except torch.OutOfMemoryError:
                peak = "OUT OF MEMORY"
            model.zero_grad(set_to_none=True)
            print(
                f"{args.method:6} budget {budget:5} | {name:24} | {len(batch):2} examples, "
                f"{len(passes)} pass(es), {padded:5} padded, {count_supervised(batch):5} supervised | "
                f"peak {peak} | {time.perf_counter() - start:5.1f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
