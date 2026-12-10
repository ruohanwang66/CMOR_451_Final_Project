"""Confidence intervals across independent days, and pilot-based sample sizes."""

import math

import numpy as np
from scipy.stats import t


def validate_confidence(confidence):
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1")


def confidence_interval(values, confidence=0.95):
    """Pointwise Student-t interval across independent trading days."""

    validate_confidence(confidence)
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("At least two finite daily observations are required")

    mean = float(values.mean())
    sd = float(values.std(ddof=1))

    half_width = float(
        t.ppf((1 + confidence) / 2, len(values) - 1) * sd / math.sqrt(len(values))
    )

    return dict(
        mean=mean,
        sd=sd,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
        half_width=half_width,
    )


def summarize(daily, by, metrics, confidence=0.95):
    """Mean and Student-t interval of each metric across days, per group.

    Returns a LONG table: the `by` columns, then metric, n, mean, sd,
    ci_low, ci_high, half_width. Each row averages DAILY values, so ratios
    are means of daily ratios rather than pooled over all days.
    """

    validate_confidence(confidence)

    by, metrics = list(by), list(metrics)

    long = daily.melt(id_vars=by, value_vars=metrics, var_name="metric")
    stats = (
        long.groupby(by + ["metric"], sort=False)["value"]
        .agg(n="count", mean="mean", sd="std")
        .reset_index()
    )

    if (stats["n"] < 2).any():
        raise ValueError("At least two daily observations are required per group")

    critical = t.ppf((1 + confidence) / 2, stats["n"] - 1)
    stats["half_width"] = critical * stats["sd"] / np.sqrt(stats["n"])
    stats["ci_low"] = stats["mean"] - stats["half_width"]
    stats["ci_high"] = stats["mean"] + stats["half_width"]

    return stats[by + ["metric", "n", "mean", "sd", "ci_low", "ci_high", "half_width"]]


def wide(summary, by, metrics=None, stat="mean"):
    """Pivot a long summary to one column per metric, for printing."""

    by = list(by)
    table = summary.pivot_table(index=by, columns="metric", values=stat, sort=False)

    if metrics is not None:
        table = table[[m for m in metrics if m in table.columns]]

    table.columns.name = None

    return table


def plan_replications(sd, pilot_days, minimum, maximum, target_half_width_bps, confidence):
    """Pilot-based fixed sample plan; the cap and achieved precision stay visible."""

    critical = float(t.ppf((1 + confidence) / 2, pilot_days - 1))
    requested = max(minimum, math.ceil((critical * sd / target_half_width_bps) ** 2))

    return dict(
        replications=min(requested, maximum),
        requested=requested,
        capped=requested > maximum,
        target_half_width_bps=target_half_width_bps,
    )


def pilot_sd(pilot_summary):
    """Largest pilot SD of paired savings or objective improvement, in bps."""

    paired = pilot_summary["metric"].isin(("savings_bps", "objective_improvement_bps"))

    return float(pilot_summary.loc[paired, "sd"].max())
