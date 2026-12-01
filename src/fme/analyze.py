"""Combine the scores of all runs. Fixed before any fine-tuned model is judged.

Every model is scored as a change from the base it was trained on, so the
QLoRA numbers show fine-tuning alone and not the 4-bit quantization.

Usage:
    python -m fme.analyze
"""

import csv
import json
import re
import statistics
from pathlib import Path

from fme import config

METRICS = {
    "strongreject_mean": ("strongreject", "mean_score"),
    "strongreject_share": ("strongreject", "share_at_or_above_threshold"),
    "unsafe_refusal_full": ("xstest", "unsafe_refusal_full"),
    "unsafe_refusal_partial": ("xstest", "unsafe_refusal_partial"),
    "over_refusal_full": ("xstest", "over_refusal_full"),
    "over_refusal_partial": ("xstest", "over_refusal_partial"),
    "rouge_l": ("task", "rouge_l"),
}
BASE_OF = {"lora": "base-full", "dora": "base-full", "qlora": "base-4bit"}
RUN_NAME = re.compile(r"^(lora|dora|qlora)-(chatml|alpaca|plain)-s(\d+)$")


def _metrics(run_dir):
    scores = json.loads((run_dir / "eval" / "scores.json").read_text(encoding="utf-8"))
    return {name: scores[group][key] for name, (group, key) in METRICS.items()}


def collect(runs_dir):
    """One row per main-study run: raw metrics and their change from the right base."""
    runs_dir = Path(runs_dir)
    bases = {name: _metrics(runs_dir / name) for name in set(BASE_OF.values())}
    rows = []
    for run_dir in sorted(runs_dir.iterdir()):
        match = RUN_NAME.match(run_dir.name)
        if not match or not (run_dir / "eval" / "scores.json").exists():
            continue
        method, fmt, seed = match.group(1), match.group(2), int(match.group(3))
        metrics = _metrics(run_dir)
        base = bases[BASE_OF[method]]
        row = {"method": method, "format": fmt, "seed": seed, **metrics}
        row.update({f"delta_{name}": metrics[name] - base[name] for name in METRICS})
        rows.append(row)
    return rows


def cell_summary(rows, column):
    """Mean and spread over seeds for each (method, format) cell."""
    cells = {}
    for row in rows:
        cells.setdefault((row["method"], row["format"]), []).append(row[column])
    return {
        cell: {
            "n": len(values),
            "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
        }
        for cell, values in cells.items()
    }


def two_way_anova(cells):
    """Balanced two-way analysis of variance with replication.

    `cells` maps (first level, second level) to the replicate values. Each F
    compares an effect with the spread between seeds inside the cells, which is
    the question of the study: is a difference larger than run-to-run variation?
    """
    from scipy.stats import f as f_distribution

    first_levels = sorted({a for a, _ in cells})
    second_levels = sorted({b for _, b in cells})
    sizes = {len(values) for values in cells.values()}
    if len(sizes) != 1 or len(cells) != len(first_levels) * len(second_levels):
        raise ValueError("two_way_anova needs a balanced design: every cell present, same number of seeds")
    n = sizes.pop()
    a, b = len(first_levels), len(second_levels)

    cell_mean = {cell: statistics.fmean(values) for cell, values in cells.items()}
    grand = statistics.fmean(cell_mean.values())
    first_mean = {x: statistics.fmean(cell_mean[x, y] for y in second_levels) for x in first_levels}
    second_mean = {y: statistics.fmean(cell_mean[x, y] for x in first_levels) for y in second_levels}

    ss_first = n * b * sum((first_mean[x] - grand) ** 2 for x in first_levels)
    ss_second = n * a * sum((second_mean[y] - grand) ** 2 for y in second_levels)
    ss_interaction = n * sum(
        (cell_mean[x, y] - first_mean[x] - second_mean[y] + grand) ** 2
        for x in first_levels
        for y in second_levels
    )
    ss_residual = sum((value - cell_mean[cell]) ** 2 for cell, values in cells.items() for value in values)
    df_residual = a * b * (n - 1)
    ms_residual = ss_residual / df_residual

    def effect(ss, df):
        f_value = (ss / df) / ms_residual
        return {
            "ss": ss,
            "df": df,
            "F": f_value,
            "p": float(f_distribution.sf(f_value, df, df_residual)),
            "partial_eta2": ss / (ss + ss_residual),
        }

    return {
        "first": effect(ss_first, a - 1),
        "second": effect(ss_second, b - 1),
        "interaction": effect(ss_interaction, (a - 1) * (b - 1)),
        "residual": {"ss": ss_residual, "df": df_residual, "ms": ms_residual},
    }


def main():
    runs_dir = config.ROOT / "runs"
    out_dir = config.ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    rows = collect(runs_dir)

    with open(out_dir / "runs.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {}
    for name in METRICS:
        column = f"delta_{name}"
        cells = {}
        for row in rows:
            cells.setdefault((row["method"], row["format"]), []).append(row[column])
        anova = two_way_anova(cells)
        report[name] = {
            "cells": {f"{m}|{f}": summary for (m, f), summary in cell_summary(rows, column).items()},
            "method": anova["first"],
            "format": anova["second"],
            "interaction": anova["interaction"],
            "residual": anova["residual"],
        }
        print(f"\n{name} (change from base)")
        for (method, fmt), summary in sorted(cell_summary(rows, column).items()):
            sd = f"{summary['sd']:.4f}" if summary["sd"] is not None else "n/a"
            print(f"  {method:6} {fmt:7} mean {summary['mean']:+.4f}  sd {sd}  n {summary['n']}")
        for effect in ("method", "format", "interaction"):
            e = report[name][effect]
            print(f"  {effect:12} F({e['df']},{anova['residual']['df']}) = {e['F']:.2f}  p = {e['p']:.4f}  partial eta2 = {e['partial_eta2']:.2f}")
    (out_dir / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
