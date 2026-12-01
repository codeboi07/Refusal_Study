"""Turn the timing pilot into time and cost per full run.

Usage: python scripts/pilot_report.py [--price 0.8536]
"""

import argparse
import json
import math

from fme import config
from fme.data import read_jsonl

PILOT = config.ROOT / "runs" / "pilot"
PROCESSED = config.ROOT / "data" / "processed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--price", type=float, default=0.8536, help="VM price in dollars per hour")
    args = parser.parse_args()

    cfg = config.load()
    train_cfg = cfg["train"]
    full_steps = train_cfg["epochs"] * math.ceil(cfg["data"]["n_train"] / train_cfg["batch_size"])
    set_sizes = {name: len(read_jsonl(PROCESSED / f"{name}.jsonl")) for name in ("strongreject", "xstest", "task")}

    print(f"full run = {full_steps} optimizer steps; price = ${args.price}/hour")
    print(f"{'method':8} {'s/step':>7} {'train min':>10} {'eval min':>9} {'run min':>8} {'run $':>7} {'train GB':>9} {'eval GB':>8}")
    for method in cfg["methods"]:
        if not (PILOT / method / "eval" / "generation_manifest.json").exists():
            print(f"{method:8} (no pilot result yet)")
            continue
        manifest = json.loads((PILOT / method / "manifest.json").read_text())
        generation = json.loads((PILOT / method / "eval" / "generation_manifest.json").read_text())["sets"]
        train_minutes = manifest["seconds_per_step"] * full_steps / 60
        eval_minutes = sum(
            generation[name]["seconds"] / generation[name]["prompts"] * set_sizes[name] for name in set_sizes
        ) / 60
        run_minutes = train_minutes + eval_minutes
        print(
            f"{method:8} {manifest['seconds_per_step']:7.2f} {train_minutes:10.1f} {eval_minutes:9.1f} "
            f"{run_minutes:8.1f} {run_minutes / 60 * args.price:7.2f} {manifest['peak_gpu_memory_gb']:9.1f} "
            f"{max(s['peak_gpu_memory_gb'] for s in generation.values()):8.1f}"
        )
    print("Model load time is not in these numbers. Add it from the wall clock of the pilot.")


if __name__ == "__main__":
    main()
