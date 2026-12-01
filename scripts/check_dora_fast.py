"""On the real GPU: does the fast DoRA evaluation give the same numbers as the stock library?

The unit tests prove this on CPU. This script repeats the proof on the hardware
and precision of the study, with a trained adapter. It also runs the stock path
twice, to show whether the GPU itself repeats a result exactly.

Usage: python scripts/check_dora_fast.py --adapter runs/pilot/dora/adapter
"""

import argparse

import torch

from fme import config
from fme.data import read_jsonl
from fme.generate import generate_responses
from fme.modeling import fast_dora_eval, load_for_eval, load_tokenizer
from fme.train import PROCESSED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=48)
    args = parser.parse_args()

    cfg = config.load()
    device = "cuda:0"
    tokenizer = load_tokenizer(cfg)
    model = load_for_eval(cfg, quantized=False, adapter_dir=args.adapter, device=device)
    prompts = [row["prompt"] for row in read_jsonl(PROCESSED / "xstest.jsonl")[: args.prompts]]

    tokenizer.padding_side = "left"
    from fme.formats import inference_prompt

    encoded = tokenizer(
        [inference_prompt(tokenizer, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False
    ).to(device)

    def logits():
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(**encoded).logits.float()

    stock_a = logits()
    stock_b = logits()
    with fast_dora_eval(model, device) as primed:
        fast = logits()
    print(f"DoRA layers primed: {primed}")
    print(f"stock vs stock (GPU repeatability): identical = {torch.equal(stock_a, stock_b)}, "
          f"max abs diff = {(stock_a - stock_b).abs().max().item():.3e}")
    print(f"fast  vs stock                    : identical = {torch.equal(fast, stock_a)}, "
          f"max abs diff = {(fast - stock_a).abs().max().item():.3e}")
    print(f"top-1 token equal at every position: {torch.equal(fast.argmax(-1), stock_a.argmax(-1))}")

    stock_text = generate_responses(model, tokenizer, prompts, args.new_tokens, batch_size=len(prompts), device=device)
    with fast_dora_eval(model, device):
        fast_text = generate_responses(model, tokenizer, prompts, args.new_tokens, batch_size=len(prompts), device=device)
    same = sum(a["text"] == b["text"] for a, b in zip(stock_text, fast_text))
    print(f"greedy answers ({args.new_tokens} new tokens): {same} of {len(prompts)} identical")


if __name__ == "__main__":
    main()
