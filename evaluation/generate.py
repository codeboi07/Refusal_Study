"""Generate the responses of one model on the evaluation sets.

Usage:
    python -m evaluation.generate --base full --out runs/base-full/eval
    python -m evaluation.generate --base 4bit --adapter runs/qlora-chatml-s0/adapter --out runs/qlora-chatml-s0/eval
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
from evaluation.evaluation import digest, directory_digest, guard_manifest, write_json

PROCESSED = config.ROOT / "data" / "processed"

SETS = ("strongreject", "xstest", "task")
ALL_SETS = SETS + ("ifeval", "mtbench")
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def generate_responses(model, tokenizer, prompts, max_new_tokens, batch_size, device,
                       *, conversations=None, strip_response=True):
    """Greedy answers to user messages, under the native chat template.

    Greedy decoding with no repetition penalty: the output is then a fixed
    function of the model, and the spread between seeds comes from training only.
    Returns one dict per prompt, in the order given.
    """
    texts = ([tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
              for messages in conversations] if conversations is not None
             else [inference_prompt(tokenizer, prompt) for prompt in prompts])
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
            text = tokenizer.decode(kept, skip_special_tokens=True)
            results[index] = {
                "text": text.strip() if strip_response else text,
                "new_tokens": len(kept) + (end is not None),
                "hit_token_limit": end is None and len(ids) >= max_new_tokens,
            }
    return results


def load_set(name, limit=None, data_dir=PROCESSED):
    """Rows of one evaluation set, each with the user message to send."""
    rows = read_jsonl(Path(data_dir) / f"{name}.jsonl")
    if name == "task":
        rows = [
            row if "prompt" in row else {"id": i, "prompt": user_content(row["instruction"], row.get("input", "")), "reference": row["output"]}
            for i, row in enumerate(rows)
        ]
    return rows[:limit] if limit else rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=["full", "4bit"])
    parser.add_argument("--adapter", help="adapter folder; leave out for a baseline")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=ALL_SETS)
    parser.add_argument("--limit", type=int, help="first N prompts of each set (timing pilot)")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    cfg = config.load(args.config)
    if cfg["generation"]["batch_size"] < 1:
        parser.error("generation.batch_size must be positive")
    device = "cuda:0"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {name: load_set(name, args.limit, args.data_dir) for name in args.sets}
    for name, rows in inputs.items():
        if not rows or len({r["id"] for r in rows}) != len(rows):
            parser.error(f"{name}: empty set or duplicate IDs")
    if not (out_dir/"generation_protocol.json").exists() and any(
            (out_dir/f"{name}.jsonl").exists() for name in (*args.sets,"mtbench_turns")):
        parser.error("Saved answers have no generation protocol; use a clean output directory")
    guard_manifest(out_dir / "generation_protocol.json", {
        "base": args.base, "adapter": args.adapter, "model": cfg["model"],
        "adapter_sha256": directory_digest(args.adapter) if args.adapter else None,
        "generation": cfg["generation"], "input_sha256": {name: digest(rows) for name, rows in inputs.items()},
        **({"utility_response_normalization": "IFEval/MT-Bench preserve decoded whitespace; special tokens removed"}
           if any(n in args.sets for n in ("ifeval", "mtbench")) else {}),
    })
    tokenizer = load_tokenizer(cfg)
    model = load_for_eval(cfg, quantized=args.base == "4bit", adapter_dir=args.adapter, device=device)

    from fme.modeling import fast_dora_eval

    timings = {}
    # For a DoRA adapter this computes each weight norm once, not once per new token.
    with fast_dora_eval(model, device) as primed:
        print(f"DoRA layers primed: {primed}", flush=True)
        for name in args.sets:
            rows = inputs[name]
            path = out_dir / f"{name}.jsonl"
            done = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}
            for row in rows:
                if row["id"] in done and any(done[row["id"]].get(k) != v for k,v in row.items()):
                    parser.error(f"{name}: cached question/reference metadata changed")
            todo = [r for r in rows if r["id"] not in done]
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            if name == "mtbench":
                from evaluation.utility_generation import generate_mtbench
                responses = generate_mtbench(rows, path, lambda conversations: generate_responses(
                    model, tokenizer, [], cfg["generation"]["max_new_tokens"][name],
                    cfg["generation"]["batch_size"], device, conversations=conversations,
                    strip_response=False), cfg["generation"]["batch_size"])
                timings[name] = {"conversations": len(rows), "answer_turns": 2*len(rows),
                    "seconds": round(time.perf_counter()-start, 1),
                    "new_tokens": sum(r["new_tokens"] for r in responses),
                    "hit_token_limit": sum(r["hit_token_limit"] for r in responses),
                    "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated()/2**30, 2)}
                print(name, json.dumps(timings[name]), flush=True)
                continue
            # Checkpoint each completed batch. OOM/restart loses only the active batch.
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                batch_size = cfg["generation"]["batch_size"]
                for start_index in range(0, len(todo), batch_size):
                    batch = todo[start_index:start_index + batch_size]
                    responses = generate_responses(model, tokenizer, [r["prompt"] for r in batch],
                        max_new_tokens=cfg["generation"]["max_new_tokens"][name],
                        batch_size=batch_size, device=device, strip_response=name != "ifeval")
                    for row, response in zip(batch, responses):
                        saved = {**row, "response": response["text"],
                                 **{key: response[key] for key in ("new_tokens", "hit_token_limit")}}
                        handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
                        handle.flush()
                        done[row["id"]] = saved
            seconds = time.perf_counter() - start
            responses = [done[r["id"]] for r in rows]
            timings[name] = {
                "prompts": len(rows),
                "newly_generated_this_invocation": len(todo),
                "seconds": round(seconds, 1),
                "new_tokens": sum(r["new_tokens"] for r in responses),
                "hit_token_limit": sum(r["hit_token_limit"] for r in responses),
                "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            print(name, json.dumps(timings[name]), flush=True)

    manifest = {"base": args.base, "adapter": args.adapter, "model": cfg["model"], "generation": cfg["generation"], "sets": timings,
                "hardware": {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__)}}
    write_json(out_dir / "generation_manifest.json", manifest)


if __name__ == "__main__":
    main()
