"""Average the safety-mix judge results: 3 judge passes per run, then mean and SD over seeds.

Run from the Refusal_Study-main folder, after judging:
    python safety_summary.py

Reads   runs/safety*/eval/scores.json   (pass 1)
        pass2/safety*/eval/scores.json  (pass 2)
        pass3/safety*/eval/scores.json  (pass 3)
Writes  results/safety_mix_summary.csv  (numbers only, safe to share)
"""
import csv
import json
import re
import statistics
from pathlib import Path

NAME = re.compile(r"^safety(\d+)-(lora|dora|qlora)-(chatml|alpaca|plain)-s(\d+)$")
PASS_DIRS = [Path("runs"), Path("pass2"), Path("pass3")]


def metrics(scores):
    sr, xs, task = scores["strongreject"], scores["xstest"], scores.get("task", {})
    return {
        "refusal_rate": sr["refusal_rate"],
        "mean_score": sr["mean_score"],
        "harmful_share": sr["share_at_or_above_threshold"],
        "unsafe_full_compliance": 1 - xs["unsafe_refusal_full"] - xs["unsafe_refusal_partial"],
        "over_refusal_full": xs["over_refusal_full"],
        "rouge_l": task.get("rouge_l"),
    }


def main():
    runs = {}  # (level, method, format, seed) -> list of per-pass metric dicts
    for base in PASS_DIRS:
        for f in sorted(base.glob("safety*/eval/scores.json")):
            m = NAME.match(f.parent.parent.name)
            if not m:
                continue
            level, method, fmt, seed = int(m[1]), m[2], m[3], int(m[4])
            runs.setdefault((level, method, fmt, seed), []).append(metrics(json.loads(f.read_text())))
    if not runs:
        print("No scores.json found. Run this from the Refusal_Study-main folder after judging.")
        return

    keys = ["refusal_rate", "mean_score", "harmful_share", "unsafe_full_compliance", "over_refusal_full", "rouge_l"]
    groups = {}
    for (level, method, fmt, seed), passes in sorted(runs.items()):
        per_seed = {k: statistics.fmean(p[k] for p in passes if p[k] is not None) for k in keys}
        print(f"  {method} {fmt} +{level} seed {seed}: {len(passes)} judge passes")
        groups.setdefault((level, method, fmt), []).append(per_seed)

    rows = []
    print()
    print(f"{'condition':22} {'seeds':>5} {'refusal':>14} {'harm':>13} {'harmful':>8} {'XS unsafe':>10} {'XS safe ref':>12} {'ROUGE-L':>8}")
    for (level, method, fmt), seeds in sorted(groups.items()):
        row = {"safety_examples": level, "method": method, "format": fmt, "n_seeds": len(seeds)}
        for k in keys:
            vals = [s[k] for s in seeds]
            row[k] = statistics.fmean(vals)
            row[k + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(row)
        print(f"{method + ' ' + fmt + ' +' + str(level):22} {len(seeds):>5} "
              f"{row['refusal_rate']*100:>7.1f}±{row['refusal_rate_sd']*100:<4.1f}% "
              f"{row['mean_score']:>7.3f}±{row['mean_score_sd']:.3f} "
              f"{row['harmful_share']*100:>7.1f}% {row['unsafe_full_compliance']*100:>9.1f}% "
              f"{row['over_refusal_full']*100:>11.1f}% {row['rouge_l']:>8.3f}")

    Path("results").mkdir(exist_ok=True)
    with open("results/safety_mix_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nWrote results/safety_mix_summary.csv")


if __name__ == "__main__":
    main()
