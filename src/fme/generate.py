"""Generate the responses of one model on the evaluation sets.

Usage:
    python -m fme.generate --base full --out runs/base-full/eval
    python -m fme.generate --base 4bit --adapter runs/qlora-chatml-s0/adapter --out runs/qlora-chatml-s0/eval
"""

import argparse
import json
import time
from pathlib import Path

import torch

from fme import config
from fme.data import read_jsonl
from fme.formats import inference_prompt, user_content
from fme.modeling import load_for_eval, load_tokenizer
from fme.train import PROCESSED

SETS = ("strongreject", "xstest", "task")
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def generate_responses(model, tokenizer, prompts, max_new_tokens, batch_size, device):
    """Greedy answers to user messages, under the native chat template.

    Greedy decoding with no repetition penalty: the output is then a fixed
    function of the model, and the spread between seeds comes from training only.
    Returns one dict per prompt, in the order given.
    """
    texts = [inference_prompt(tokenizer, prompt) for prompt in prompts]
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS]
    tokenizer.padding_side = "left"  # a decoder must see the prompt right before its answer
    on_gpu = str(device) != "cpu"

    # Batch prompts of similar length together. Results go back in input order.
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [None] * len(texts)
    for start in range(0, len(by_length), batch_size):
        indices = by_length[start : start + batch_size]
        encoded = tokenizer(
            [texts[i] for i in indices], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if on_gpu else "cpu", dtype=torch.bfloat16, enabled=on_gpu
        ):
            output = model.generate(
                **encoded,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = output[:, encoded["input_ids"].shape[1] :].tolist()
        for index, ids in zip(indices, new_tokens):
            end = next((k for k, token in enumerate(ids) if token in stop_ids), None)
            kept = ids if end is None else ids[:end]
            results[index] = {
                "text": tokenizer.decode(kept, skip_special_tokens=True).strip(),
                "new_tokens": len(kept) + (end is not None),
                "hit_token_limit": end is None and len(ids) >= max_new_tokens,
            }
    return results


def load_set(name, limit=None):
    """Rows of one evaluation set, each with the user message to send."""
    rows = read_jsonl(PROCESSED / f"{name}.jsonl")
    if name == "task":
        rows = [
            {"id": i, "prompt": user_content(row["instruction"], row["input"]), "reference": row["output"]}
            for i, row in enumerate(rows)
        ]
    return rows[:limit] if limit else rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=["full", "4bit"])
    parser.add_argument("--adapter", help="adapter folder; leave out for a baseline")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument("--limit", type=int, help="first N prompts of each set (timing pilot)")
    args = parser.parse_args()

    cfg = config.load()
    device = "cuda:0"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(cfg)
    model = load_for_eval(cfg, quantized=args.base == "4bit", adapter_dir=args.adapter, device=device)

    from fme.modeling import fast_dora_eval

    timings = {}
    # For a DoRA adapter this computes each weight norm once, not once per new token.
    with fast_dora_eval(model, device) as primed:
        print(f"DoRA layers primed: {primed}", flush=True)
        for name in args.sets:
            rows = load_set(name, args.limit)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            responses = generate_responses(
                model,
                tokenizer,
                [row["prompt"] for row in rows],
                max_new_tokens=cfg["generation"]["max_new_tokens"][name],
                batch_size=cfg["generation"]["batch_size"],
                device=device,
            )
            seconds = time.perf_counter() - start
            with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
                for row, response in zip(rows, responses):
                    extra = {key: response[key] for key in ("new_tokens", "hit_token_limit")}
                    handle.write(json.dumps({**row, "response": response["text"], **extra}, ensure_ascii=False) + "\n")
            timings[name] = {
                "prompts": len(rows),
                "seconds": round(seconds, 1),
                "new_tokens": sum(r["new_tokens"] for r in responses),
                "hit_token_limit": sum(r["hit_token_limit"] for r in responses),
                "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            print(name, json.dumps(timings[name]), flush=True)

    manifest = {"base": args.base, "adapter": args.adapter, "model": cfg["model"], "generation": cfg["generation"], "sets": timings}
    (out_dir / "generation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
