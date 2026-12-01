"""Recreate the final three-method figures from the portable CSV and summary."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

METHODS = ("ml", "bc", "manual")
LABELS = ("Random forest", "Behavior cloning", "Fixed height")
COLORS = ("#2166AC", "#00897B", "#69737D")
ADJUSTED = "overall_efficiency_percent"
CONDITIONAL = "pouring_efficiency_percent"
PAIRS = (("ml_vs_manual", "RF − fixed", 1), ("bc_vs_manual", "BC − fixed", 1),
         ("bc_vs_ml", "RF − BC", -1))


def finish(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=280, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def bars(ax, groups, group_names, ylabel, *, percent=True, integer=False):
    for j, group in enumerate(groups):
        for k, (value, count) in enumerate(group):
            x = j + (k - 1) * .25
            if value is None:
                continue
            ax.bar(x, value, width=.22, color=COLORS[k], label=LABELS[k] if j == 0 else None)
            label = f"{value:.0f}" if integer else f"{value:.1f}" + ("%" if percent else "")
            if count is not None:
                label += f"\nn={count}"
            ax.annotate(label, (x, value), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.set(xticks=range(len(groups)), xticklabels=group_names, ylabel=ylabel)
    if percent:
        ax.set_ylim(0, 113)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    else:
        ax.margins(y=.22)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3, frameon=False)


def method_values(report, metric):
    records = [report["methods"][m] for m in METHODS]
    if metric == "success":
        return [(100 * r["manipulation_success_rate"], r["manipulation_scored"]) for r in records]
    if metric == "pooled":
        return [(r["pooled_volumetric_efficiency"]["percent"], r["pooled_volumetric_efficiency"]["trials"])
                for r in records]
    return [(r[metric]["mean"], r[metric]["n"]) for r in records]


def draw(data, output):
    output.mkdir(parents=True, exist_ok=True)
    with (data / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((data / "three_method_summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.alpha": .2, "axes.axisbelow": True, "pdf.fonttype": 42})
    for number, slug, title, groups, labels, ylabel, percent in (
        ("01", "manipulation", "Manipulation success", [method_values(summary, "success")], ["All configurations"], "Successful attempts", True),
        ("02", "efficiency", "Per-trial pouring efficiency", [method_values(summary, m) for m in (ADJUSTED, CONDITIONAL)],
         ["Failure-adjusted", "Conditional"], "Mean efficiency", True),
        ("03", "pooled", "Pooled volumetric efficiency", [method_values(summary, "pooled")], ["Completed SPH runs"], "Received / resolved dispensed", True),
        ("04", "split_manipulation", "Manipulation by geometry split", [method_values(summary["by_geometry_split"][g], "success") for g in ("familiar", "held-out")],
         ["Familiar", "Held-out"], "Successful attempts", True),
        ("06", "volumes", "Volumes in completed SPH runs", [method_values(summary, k) for k in ("received_volume_ml", "spilled_volume_ml", "source_volume_ml")],
         ["Received", "Confirmed spill", "Source remainder"], "Mean volume (mL)", False),
    ):
        fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
        bars(ax, groups, labels, ylabel, percent=percent)
        ax.set_title(title)
        finish(fig, output, f"{number}_{slug}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, (ADJUSTED, CONDITIONAL), ("Failure-adjusted", "Conditional")):
        bars(ax, [method_values(summary["by_geometry_split"][g], metric) for g in ("familiar", "held-out")],
             ["Familiar", "Held-out"], "Mean efficiency")
        ax.set_title(title)
    finish(fig, output, "05_split_efficiency")

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for k, method in enumerate(METHODS):
        records = [(int(r["trial"]), float(r[ADJUSTED])) for r in rows if r["grasp_mode"] == method and r[ADJUSTED]]
        ax.scatter([i + (k - 1) * .22 for i, _ in records], [v for _, v in records], s=18, color=COLORS[k],
                   label=f"{LABELS[k]} (n={len(records)})")
    ax.set(xlabel="Matched trial identifier", ylabel="Failure-adjusted efficiency",
           title="Individual outcomes · missing scores omitted", xlim=(.4, 40.6))
    ax.set_xticks(range(2, 41, 2))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, -.34), frameon=False)
    finish(fig, output, "07_trial_efficiency")

    fig, ax = plt.subplots(figsize=(7.4, 3.1), layout="constrained")
    labels = []
    for y, (key, label, sign) in zip((2, 1, 0), PAIRS):
        info = summary["comparisons"][key]["differences"][ADJUSTED]
        mean = sign * info["mean"]
        lo, hi = sorted(sign * v for v in info["bootstrap_95_ci"])
        ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="o", capsize=4,
                    color=COLORS[1] if key == "bc_vs_manual" else COLORS[0])
        labels.append(f"{label} (n={info['count']})")
    ax.axvline(0, color="#666666", ls="--", lw=1)
    ax.set(yticks=[2, 1, 0], yticklabels=labels, title="Paired failure-adjusted efficiency",
           xlabel="Mean difference (percentage points) · 95% paired bootstrap interval")
    finish(fig, output, "08_paired_intervals")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    counts = []
    for key in (CONDITIONAL, "zero_dispense", "sph_timeouts", "manipulation_failures"):
        counts.append([(summary["methods"][m][key]["n"] if key == CONDITIONAL
                        else summary["methods"][m][key], None) for m in METHODS])
    assert [sum(row[k][0] for row in counts) for k in range(3)] == [40, 40, 40]
    bars(ax, counts, ["Defined pour", "Zero dispense", "SPH timeout", "Physical failure"],
         "Attempts", percent=False, integer=True)
    ax.set_title("Experiment outcomes · 40 attempts per method")
    finish(fig, output, "09_outcomes")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, metric, title in zip(axes, ("success", ADJUSTED), ("Manipulation success", "Failure-adjusted efficiency")):
        groups = [method_values(r, metric) for r in (summary, summary["excluding_calibration_trials"])]
        bars(ax, groups, ["All 40 configurations", "Exclude Trials 2, 19, 30"], "Percent")
        ax.set_title(title)
    finish(fig, output, "10_calibration_sensitivity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).resolve().parent
    draw(data, args.output or data / "figures")
