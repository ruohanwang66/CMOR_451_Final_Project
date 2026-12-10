"""Plot sweep summaries: one panel per metric, one line per policy, 95% CI bands.

Usage:
    python -m analysis.plots results/arrival --x arrival_rate_per_hour
    python -m analysis.plots results/grid --x annual_volatility --where urgency_scale=1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write files only; never open a window.

import matplotlib.pyplot as plt
import pandas as pd


# Fixed categorical order: a policy keeps its color across every figure.
SERIES_COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

PLOT_METRICS = (
    "savings_bps",
    "objective_improvement_bps",
    "crossing_rate",
    "mean_delay_seconds",
)

LABELS = {
    "execution_cost_bps": "Execution cost (bps)",
    "risk_penalty_bps": "Urgency penalty (bps)",
    "objective_bps": "Objective (bps)",
    "savings_bps": "Savings vs immediate (bps)",
    "objective_improvement_bps": "Objective improvement vs immediate (bps)",
    "crossing_rate": "Crossing rate",
    "mean_delay_seconds": "Mean delay (s)",
}


def policy_colors(policies):
    """Map policies to colors by their order of first appearance, never by rank."""

    policies = list(dict.fromkeys(policies))

    if len(policies) > len(SERIES_COLORS):
        raise ValueError(
            f"{len(policies)} policies exceed {len(SERIES_COLORS)} colors; "
            "plot fewer policies or split into several figures"
        )

    return dict(zip(policies, SERIES_COLORS))


def plot_sweep(summary, x, metrics=PLOT_METRICS, trader_type="all", where=None, path=None):
    """Small multiples of metric vs factor `x`; returns the figure.

    summary: the long table from summarize_sweep() or summary.csv.
    where: {factor: value} to hold other swept factors fixed.
    """

    rows = summary[summary["trader_type"] == trader_type]

    for name, value in (where or {}).items():
        rows = rows[rows[name] == value]

    if rows.empty:
        raise ValueError("No summary rows match trader_type/where")

    # Every other id column must be constant, or lines would mix scenarios.
    fixed = {"scenario_id", "policy", "trader_type", "metric", x}
    stats = {"n", "mean", "sd", "ci_low", "ci_high", "half_width"}
    varying = [
        c for c in rows.columns
        if c not in fixed | stats and rows[c].nunique() > 1
    ]

    if varying:
        raise ValueError(f"Hold these factors fixed with where=...: {varying}")

    colors = policy_colors(rows["policy"])
    metrics = [m for m in metrics if m in set(rows["metric"])]

    style_axes()
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False,
    )

    for ax, metric in zip(axes[0], metrics):
        data = rows[rows["metric"] == metric]

        for policy, color in colors.items():
            line = data[data["policy"] == policy].sort_values(x)

            ax.fill_between(line[x], line["ci_low"], line["ci_high"], color=color, alpha=0.15, lw=0)
            ax.plot(line[x], line["mean"], color=color, lw=2, marker="o", ms=5, label=policy)

        ax.set_title(LABELS.get(metric, metric), loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel(x, color=MUTED)

        if data["mean"].min() < 0 < data["mean"].max():
            ax.axhline(0, color=MUTED, lw=0.8)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)

    subtitle = f"trader type: {trader_type}"
    if where:
        subtitle += "  |  " + ", ".join(f"{k}={v}" for k, v in where.items())

    fig.text(0.01, 0.01, subtitle + "  |  bands: 95% CI across days", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))

    if path is not None:
        fig.savefig(path, dpi=150)

    return fig


def style_axes():
    plt.rcParams.update({
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.labelcolor": TEXT,
    })


# Command line
# ------------

def parse_where(items):
    where = {}

    for item in items or ():
        name, value = item.split("=", 1)
        try:
            where[name] = float(value)
        except ValueError:
            where[name] = value

    return where


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="Folder written by analysis.run_sweep")
    parser.add_argument("--x", required=True, help="Factor on the horizontal axis")
    parser.add_argument("--metric", action="append", help="Metric to plot (repeatable)")
    parser.add_argument("--trader-type", default="all", choices=("all", "short", "medium", "long"))
    parser.add_argument("--where", action="append", help="Hold a factor fixed: name=value")
    args = parser.parse_args(argv)

    folder = Path(args.folder)
    summary = pd.read_csv(folder / "summary.csv")
    where = parse_where(args.where)

    suffix = "".join(f"_{k}={v:g}" if isinstance(v, float) else f"_{k}={v}" for k, v in where.items())
    path = folder / f"plot_{args.x}_{args.trader_type}{suffix}.png"

    plot_sweep(summary, args.x, args.metric or PLOT_METRICS, args.trader_type, where, path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
