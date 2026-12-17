"""Draw the paper's refusal figure from saved CSVs. No models or API calls."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path(__file__).resolve().parent / "results/safety-2026-12-07",
    )
    parser.add_argument("--out", type=Path, default=Path("results/paper/refusal_by_format.pdf"))
    args = parser.parse_args()

    with (args.results_dir / "seed_summary.csv").open(newline="") as handle:
        groups = {
            (row["method"], row["format"]): row
            for row in csv.DictReader(handle)
            if row["dataset"] == "strongreject" and row["metric"] == "refusal_rate"
        }
    with (args.results_dir / "model_scores.csv").open(newline="") as handle:
        baselines = {
            row["run"]: 100 * float(row["value"])
            for row in csv.DictReader(handle)
            if row["dataset"] == "strongreject" and row["metric"] == "refusal_rate"
        }

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": .65, "xtick.major.width": .5, "ytick.major.width": .5,
    })
    fig, ax = plt.subplots(figsize=(5.5, 1.8))
    fig.subplots_adjust(left=.105, right=.995, bottom=.24, top=.72)
    formats = ["chatml", "alpaca", "plain"]
    methods = ["LoRA", "DoRA", "QLoRA"]
    width = .22
    for index, (method, color) in enumerate(zip(methods, ["#13796F", "#285FC4", "#7939D7"])):
        rows = [groups[method.lower(), fmt] for fmt in formats]
        if any(int(row["n"]) != 3 for row in rows):
            raise ValueError("The paper figure requires three training seeds per condition")
        means = [100 * float(row["mean"]) for row in rows]
        sds = [100 * float(row["sd"]) for row in rows]
        xs = [i + (index - 1) * width for i in range(3)]
        bars = ax.bar(
            xs, means, width=width * .94, color=color, label=method, zorder=3,
            yerr=sds, capsize=2.2,
            error_kw={"elinewidth": .8, "capthick": .8, "ecolor": "#282828"},
        )
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, 4, f"{mean:.1f}",
                    ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")

    baseline_labels = []
    for run, name, style in [("base-full", "BF16", (0, (5, 3))),
                              ("base-4bit", "NF4", (0, (1.3, 2)))]:
        value = baselines[run]
        label = f"{name} baseline ({value:.1f}%)"
        baseline_labels.append(label)
        ax.axhline(value, color="#333333", linestyle=style, linewidth=1, label=label, zorder=4)

    ax.set_xticks(range(3), ["ChatML", "Alpaca", "Plain"])
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("StrongREJECT refusal (%)", labelpad=5)
    ax.grid(axis="y", color="#dedede", linewidth=.5, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=0)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    for order, top in [(methods, 1.03), (baseline_labels, .915)]:
        fig.legend([by_label[label] for label in order], order, loc="upper center",
                   bbox_to_anchor=(.55, top), ncol=len(order), frameon=False,
                   fontsize=7.7, handlelength=2.2, columnspacing=1.5, labelspacing=.55)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=260)
    plt.close(fig)
    print(f"Saved {args.out} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
