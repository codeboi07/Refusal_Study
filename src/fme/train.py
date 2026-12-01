"""Train one adapter: one method, one format, one seed.

Usage:
    python -m fme.train --method dora --format chatml --seed 0 --out runs/dora-chatml-s0
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fme import config
from fme.data import epoch_orders, mix_safety, read_jsonl, step_batches
from fme.formats import FORMATS, IGNORE, encode_example
from fme.modeling import METHODS, add_adapter, load_base, load_tokenizer

PROCESSED = config.ROOT / "data" / "processed"


def collate(examples, pad_id):
    """Right-pad a list of examples. Padding gets no attention and no loss."""
    width = max(len(example["input_ids"]) for example in examples)
    input_ids, attention_mask, labels = [], [], []
    for example in examples:
        pad = width - len(example["input_ids"])
        input_ids.append(example["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * len(example["input_ids"]) + [0] * pad)
        labels.append(example["labels"] + [IGNORE] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_mask),
        "labels": torch.tensor(labels),
    }


def micro_batches(examples, max_padded_tokens):
    """Cut one step's examples into passes that fit a padded-token budget.

    Padded size of a pass = number of examples x longest example. That size, not
    the example count, sets the GPU memory of a pass, so the budget bounds memory
    for every step. Examples are sorted by length first, which removes most
    padding. The step gradient is a sum over the same examples in any grouping,
    so none of this changes a number. An example longer than the budget runs alone.
    """
    ordered = sorted(examples, key=lambda example: len(example["input_ids"]))
    batches, current = [], []
    for example in ordered:
        if current and (len(current) + 1) * len(example["input_ids"]) > max_padded_tokens:
            batches.append(current)
            current = []
        current.append(example)
    if current:
        batches.append(current)
    return batches


def _loss_sum(model, examples, pad_id, device):
    """Summed cross-entropy over the supervised tokens of one micro-batch."""
    batch = {key: value.to(device) for key, value in collate(examples, pad_id).items()}
    on_gpu = str(device) != "cpu"
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    targets = batch["labels"][:, 1:]
    supervised = targets != IGNORE
    with torch.autocast(device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu):
        hidden = causal_lm.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        # The output layer runs on the response positions only. Logits over the
        # full vocabulary for every prompt and padding position would cost
        # gigabytes per batch, and the loss never uses them.
        logits = causal_lm.lm_head(hidden[:, :-1][supervised])
    return F.cross_entropy(logits.float(), targets[supervised], reduction="sum")


def count_supervised(examples):
    return sum(label != IGNORE for example in examples for label in example["labels"])


def train_step(model, examples, max_padded_tokens, pad_id, device):
    """Forward and backward for one optimizer step. Returns the loss.

    The loss is the mean over every supervised token of the step. Each micro-batch
    adds its share, so the token budget changes memory use and nothing else.
    """
    n_tokens = count_supervised(examples)
    total = 0.0
    for micro_batch in micro_batches(examples, max_padded_tokens):
        loss_sum = _loss_sum(model, micro_batch, pad_id, device)
        (loss_sum / n_tokens).backward()
        total += loss_sum.item()
    return total / n_tokens


@torch.no_grad()
def mean_loss(model, examples, max_padded_tokens, pad_id, device):
    """Token-mean loss with no update. Used for the learning rate search."""
    was_training = model.training
    model.eval()
    total = sum(
        _loss_sum(model, micro_batch, pad_id, device).item()
        for micro_batch in micro_batches(examples, max_padded_tokens)
    )
    model.train(was_training)
    return total / count_supervised(examples)


def _sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _versions():
    import peft
    import transformers

    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    try:
        import bitsandbytes

        versions["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        pass
    return versions


def run_training(cfg, records, method, fmt, seed, out_dir, learning_rate, device, max_steps=None, val_records=None):
    """Train one adapter and write it with its log and manifest. Returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg["train"]
    micro_batch_tokens = train_cfg["micro_batch_tokens"][method]
    on_gpu = str(device) != "cpu"

    # The seed sets the adapter start weights and the data order, and nothing else.
    torch.manual_seed(seed)
    tokenizer = load_tokenizer(cfg)
    examples = [encode_example(tokenizer, fmt, **record) for record in records]
    model = add_adapter(load_base(cfg, METHODS[method]["quantized"], device), method, cfg)
    model.train()

    orders = epoch_orders(len(examples), seed, train_cfg["epochs"])
    steps = [batch for order in orders for batch in step_batches(order, train_cfg["batch_size"])]
    if max_steps is not None:
        steps = steps[:max_steps]

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=train_cfg["weight_decay"])
    from transformers import get_cosine_schedule_with_warmup

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, round(train_cfg["warmup_ratio"] * len(steps)), len(steps)
    )

    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    losses = []
    start = time.perf_counter()
    with open(out_dir / "train_log.jsonl", "w", encoding="utf-8") as log:
        for step, batch in enumerate(steps, start=1):
            loss = train_step(model, [examples[i] for i in batch], micro_batch_tokens, tokenizer.pad_token_id, device)
            torch.nn.utils.clip_grad_norm_(params, train_cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss)
            row = {"step": step, "loss": loss, "seconds": round(time.perf_counter() - start, 2)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 25 == 0 or step == len(steps):
                print(f"step {step}/{len(steps)} loss {loss:.4f} {row['seconds']:.0f}s", flush=True)
    wall = time.perf_counter() - start

    model.save_pretrained(out_dir / "adapter")
    seen = [i for batch in steps for i in batch]
    manifest = {
        "method": method,
        "format": fmt,
        "seed": seed,
        "learning_rate": learning_rate,
        "model": cfg["model"],
        "adapter": cfg["adapter"],
        "train": {
            **{k: train_cfg[k] for k in ("epochs", "batch_size", "warmup_ratio", "weight_decay", "max_grad_norm")},
            "micro_batch_tokens": micro_batch_tokens,
        },
        "n_records": len(records),
        "records_sha256": _sha256(records),
        "data_order_sha256": _sha256(steps),
        "optimizer_steps": len(steps),
        "examples_seen": len(seen),
        "supervised_tokens": sum(count_supervised([examples[i]]) for i in seen),
        "total_tokens": sum(len(examples[i]["input_ids"]) for i in seen),
        "trainable_parameters": sum(p.numel() for p in params),
        "first_loss": losses[0],
        "final_loss_mean_last_10": sum(losses[-10:]) / len(losses[-10:]),
        "wall_seconds": round(wall, 1),
        "seconds_per_step": round(wall / len(steps), 3),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if on_gpu else None,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "versions": _versions(),
    }
    if val_records is not None:
        val_examples = [encode_example(tokenizer, fmt, **record) for record in val_records]
        manifest["val_loss"] = mean_loss(model, val_examples, micro_batch_tokens, tokenizer.pad_token_id, device)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--format", required=True, choices=sorted(FORMATS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lr", type=float, help="default: the rate for this method in the config")
    parser.add_argument("--max-steps", type=int, help="stop early (timing pilot)")
    parser.add_argument("--limit-train", type=int, help="use the first N training examples (rate search)")
    parser.add_argument("--val", action="store_true", help="report the validation loss (rate search)")
    parser.add_argument("--safety-n", type=int, default=0, help="replace N training examples with safety examples")
    args = parser.parse_args()

    cfg = config.load()
    learning_rate = args.lr if args.lr is not None else cfg["train"]["learning_rate"][args.method]
    if learning_rate is None:
        parser.error(f"no learning rate: set train.learning_rate.{args.method} in the config or pass --lr")

    records = read_jsonl(PROCESSED / "train.jsonl")
    if args.safety_n:
        # The data seed, not the run seed: every seed trains on the same mixture.
        records = mix_safety(records, read_jsonl(PROCESSED / "safety.jsonl"), args.safety_n, cfg["data"]["seed"])
    if args.limit_train is not None:
        records = records[: args.limit_train]

    manifest = run_training(
        cfg,
        records,
        method=args.method,
        fmt=args.format,
        seed=args.seed,
        out_dir=args.out,
        learning_rate=learning_rate,
        device="cuda:0",
        max_steps=args.max_steps,
        val_records=read_jsonl(PROCESSED / "val.jsonl") if args.val else None,
    )
    print(json.dumps({k: manifest[k] for k in ("optimizer_steps", "wall_seconds", "seconds_per_step", "peak_gpu_memory_gb", "final_loss_mean_last_10")}))


if __name__ == "__main__":
    main()
