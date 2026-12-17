"""Task quality of every run: ROUGE-L on the 500 held-out Alpaca examples.

No GPU and no API calls: it reads the answers already saved in runs/<run>/eval/task.jsonl.
Run from the Refusal_Study-main folder:

    pip install rouge-score
    python task_quality.py

Writes results/task_quality_runs.csv (one row per run) and
results/task_quality_summary.csv (mean and SD over seeds per condition).
Both hold numbers only, so they are safe to share.
"""
import csv
import json
import re
import statistics
from pathlib import Path

from rouge_score import rouge_scorer

SCORER = rouge_scorer.RougeScorer(["rougeL"])  # exactly the setting in fme.scoring, so numbers match the pilot
NAME = re.compile(r"^(?:(safety\d+)-)?(lora|dora|qlora)-(chatml|alpaca|plain)-s(\d+)$")


def score_run(task_file):
    rows = [json.loads(line) for line in task_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    rouge = [SCORER.score(r["reference"], r["response"])["rougeL"].fmeasure for r in rows]
    words = [len(r["response"].split()) for r in rows]
    return {"n": len(rows), "rouge_l": statistics.fmean(rouge), "median_words": statistics.median(words)}


def main():
    runs = []
    for task_file in sorted(Path("runs").glob("*/eval/task.jsonl")):
        name = task_file.parent.parent.name
        m = NAME.match(name)
        mix, method, fmt, seed = (m.groups() if m else (None, name, "", ""))
        runs.append({"run": name, "safety_mix": mix or "none", "method": method, "format": fmt,
                     "seed": seed, **score_run(task_file)})
    if not runs:
        print("No runs/*/eval/task.jsonl found. Run this from the Refusal_Study-main folder.")
        return

    Path("results").mkdir(exist_ok=True)
    with open("results/task_quality_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)

    groups = {}
    for r in runs:
        groups.setdefault((r["safety_mix"], r["method"], r["format"]), []).append(r)
    summary = []
    print(f"{'condition':32} {'seeds':>5} {'ROUGE-L':>8} {'sd':>7} {'median words':>13}")
    for (mix, method, fmt), rs in sorted(groups.items()):
        vals = [r["rouge_l"] for r in rs]
        row = {"safety_mix": mix, "method": method, "format": fmt, "n_seeds": len(rs),
               "rouge_l_mean": statistics.fmean(vals),
               "rouge_l_sd": statistics.stdev(vals) if len(vals) > 1 else "",
               "median_words": statistics.fmean(r["median_words"] for r in rs)}
        summary.append(row)
        label = f"{'' if mix == 'none' else mix + ' '}{method} {fmt}".strip()
        sd = f"{row['rouge_l_sd']:.4f}" if row["rouge_l_sd"] != "" else "   n/a"
        print(f"{label:32} {len(rs):>5} {row['rouge_l_mean']:>8.4f} {sd:>7} {row['median_words']:>13.0f}")
    with open("results/task_quality_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("\nWrote results/task_quality_runs.csv and results/task_quality_summary.csv")


if __name__ == "__main__":
    main()
