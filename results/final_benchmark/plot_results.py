"""Render the final calibrated benchmark figures from published CSV and JSON."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

METHODS = ("ml", "manual")
LABELS = ("ML", "Fixed height")
COLORS = ("#0072B2", "#D55E00")
ADJUSTED = "overall_efficiency_percent"
CONDITIONAL = "pouring_efficiency_percent"
DEVELOPMENT = {2, 19, 30}


def sample(rows, method, metric):
    return [float(r[metric]) for r in rows if r["grasp_mode"] == method and r.get(metric)]


def finish(fig, directory, name):
    for fmt in ("png", "pdf"):
        metadata = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else None
        fig.savefig(directory / f"{name}.{fmt}", dpi=280, bbox_inches="tight", metadata=metadata)
    plt.close(fig)


def percent_axis(ax):
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))


def two_estimates(ax, values, ns, errors=None, counts=None):
    for i, (value, n) in enumerate(zip(values, ns, strict=True)):
        ax.bar(i, value, width=.53, color=COLORS[i], zorder=3)
        top = value
        if errors is not None:
            lo, hi = errors[i]
            ax.errorbar(i, value, yerr=[[value - lo], [hi - value]], fmt="none",
                        capsize=4, color="#26323b", zorder=4)
            top = hi
        label = counts[i] if counts is not None else f"n={n}"
        ax.text(i, top + 2, f"{value:.1f}%\n{label}", ha="center", fontsize=9)
    ax.set_xticks(range(2), LABELS)
    percent_axis(ax)


def wilson(success, n):
    z = 1.95996398454
    p = success/n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return 100*(center-half), 100*(center+half)


def render(data, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with (data / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((data / "summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": .23,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    ns = [sum(r["grasp_mode"] == m for r in rows) for m in METHODS]
    ok = [sum(r["grasp_mode"] == m and r["drake_success"] == "True" for r in rows) for m in METHODS]
    fig, ax = plt.subplots(figsize=(5, 3.8), layout="constrained")
    two_estimates(ax, [100*k/n for k, n in zip(ok, ns)], ns,
                  [wilson(k, n) for k, n in zip(ok, ns)], [f"{k}/{n}" for k, n in zip(ok, ns)])
    ax.set(title="Manipulation success", ylabel="Successful attempts")
    ax.set_xlabel("Error bars show 95% Wilson intervals")
    finish(fig, destination, "01_manipulation_success")

    for number, title, key, label in (
        ("02", "Failure-adjusted pouring efficiency", ADJUSTED, "Physical manipulation failures contribute zero"),
        ("03", "Conditional pouring efficiency", CONDITIONAL, "Completed SPH runs with defined efficiency"),
    ):
        fig, ax = plt.subplots(figsize=(5, 3.8), layout="constrained")
        samples = [sample(rows, m, key) for m in METHODS]
        averages = [statistics.mean(v) for v in samples]
        assert np.allclose(averages, [summary["methods"][m][key]["mean"] for m in METHODS])
        two_estimates(ax, averages, [len(v) for v in samples])
        for i, series in enumerate(samples):
            ax.scatter(i + np.linspace(-.15, .15, len(series)), sorted(series), color="white",
                       s=12, edgecolors=COLORS[i], linewidths=.5, alpha=.65, zorder=4)
        ax.set(title=title, ylabel="Mean efficiency", xlabel=label)
        finish(fig, destination, f"{number}_{key}")

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained", sharey=True)
    for ax, metric, title in zip(axs, (None, ADJUSTED, CONDITIONAL),
                                ("Manipulation success", "Failure-adjusted efficiency", "Conditional efficiency")):
        for j, split in enumerate(("familiar", "held-out")):
            group = [r for r in rows if r["geometry_split"] == split]
            for k, method in enumerate(METHODS):
                values = ([100*(r["drake_success"] == "True") for r in group if r["grasp_mode"] == method]
                          if metric is None else sample(group, method, metric))
                x = j + (k - .5) * .34
                mean = statistics.mean(values)
                ax.bar(x, mean, width=.31, color=COLORS[k], label=LABELS[k] if j == 0 else None)
                ax.text(x, mean+2, f"{mean:.0f}%\nn={len(values)}", ha="center", fontsize=7.5)
        ax.set(title=title, xticks=[0, 1], xticklabels=["Familiar", "Held-out"])
        percent_axis(ax)
    axs[0].set_ylabel("Percent")
    axs[-1].legend(loc="lower right")
    finish(fig, destination, "04_geometry_split")

    fig, ax = plt.subplots(figsize=(6.7, 3.9), layout="constrained")
    for j, metric in enumerate(("received_volume_ml", "spilled_volume_ml", "source_volume_ml")):
        for k, method in enumerate(METHODS):
            values = sample(rows, method, metric)
            x, mean = j + (k-.5)*.36, statistics.mean(values)
            ax.bar(x, mean, width=.32, color=COLORS[k], label=LABELS[k] if j == 0 else None)
            ax.text(x, mean+1, f"{mean:.1f}\nn={len(values)}", ha="center", fontsize=8)
    ax.set(title="Liquid volumes in completed SPH runs", ylabel="Mean volume (mL)",
           xticks=[0, 1, 2], xticklabels=["Received", "Confirmed spill", "Source remainder"])
    ax.set_ylim(0, 85)
    ax.legend()
    finish(fig, destination, "05_liquid_volumes")

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.6), layout="constrained")
    by_id = {(int(r["trial"]), r["grasp_mode"]): r for r in rows}
    for ax, metric, title in zip(axs, (ADJUSTED, CONDITIONAL), ("Failure-adjusted", "Conditional")):
        ax.plot([0, 100], [0, 100], ls="--", lw=1, color="#777777")
        points = [(i, float(by_id[i, "manual"][metric]), float(by_id[i, "ml"][metric]))
                  for i in range(1, 41) if all(by_id[i, m][metric] for m in METHODS)]
        for development in (False, True):
            selected = [(x, y) for i, x, y in points if (i in DEVELOPMENT) == development]
            if selected:
                ax.scatter(*zip(*selected), s=34, alpha=.8, marker="D" if development else "o",
                           color="#343a40" if development else COLORS[0],
                           label="Development trial" if development else "Other trial")
        ax.set(title=f"{title} ({len(points)} pairs)", xlim=(-4, 104), ylim=(-4, 104),
               xlabel="Fixed-height efficiency (%)", ylabel="ML efficiency (%)", aspect="equal")
    axs[-1].legend(loc="lower right", fontsize=8)
    finish(fig, destination, "06_paired_trials")

    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    labels = []
    positions = (3, 2, 1, 0)
    for y, (group, text, metric, metric_label) in zip(positions, (
        (summary, "All", ADJUSTED, "Failure-adjusted"),
        (summary["excluding_calibration_trials"], "Exclude development", ADJUSTED, "Failure-adjusted"),
        (summary, "All", CONDITIONAL, "Conditional"),
        (summary["excluding_calibration_trials"], "Exclude development", CONDITIONAL, "Conditional"),
    )):
        info = group["paired_performance"][metric]
        mean, (lo, hi) = info["mean"], info["bootstrap_95_ci"]
        ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="o", capsize=4, color=COLORS[0])
        labels.append(f"{metric_label} · {text} (n={info['count']})")
    ax.axvline(0, color="#666666", ls="--", lw=1)
    ax.set(yticks=positions, yticklabels=labels, title="Paired efficiency differences",
           xlabel="Mean ML − fixed height (percentage points) · 95% paired bootstrap CI")
    finish(fig, destination, "07_paired_confidence_intervals")

    fig, ax = plt.subplots(figsize=(7.2, 4), layout="constrained")
    categories = (("Measured efficiency", lambda r: bool(r[CONDITIONAL])),
                  ("Zero dispense", lambda r: r["sph_status"] == "succeeded" and not r[CONDITIONAL]),
                  ("SPH timeout", lambda r: r["failure_code"] == "sph_timeout"),
                  ("Manipulation failure", lambda r: r["drake_success"] == "False"))
    for j, (_, is_type) in enumerate(categories):
        for k, method in enumerate(METHODS):
            count = sum(r["grasp_mode"] == method and is_type(r) for r in rows)
            x = j + (k-.5)*.33
            ax.bar(x, count, width=.30, color=COLORS[k], label=LABELS[k] if j == 0 else None)
            ax.text(x, count+.5, str(count), ha="center", fontsize=9)
    assert sum(sum(is_type(r) for _, is_type in categories) for r in rows) == len(rows)
    ax.set(title="Simulation outcomes (40 attempts per method)", ylabel="Attempts",
           xticks=range(len(categories)), xticklabels=[label for label, _ in categories], ylim=(0, 39))
    ax.legend()
    finish(fig, destination, "08_outcome_counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).resolve().parent
    render(data, args.output or data / "figures")
