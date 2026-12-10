"""Turn a run_experiment() results folder into tables, figures, and report.md.

Usage:
    python -m analysis.report results/experiment

Writes results/experiment/report/: report.md, one CSV per table, and PNG figures.
All intervals are pointwise 95% Student-t intervals across independent days
(the study's confidence level), with no multiple-comparison adjustment.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from analysis.plots import MUTED, SERIES_COLORS, TEXT, style_axes
from crossing import load_results


TRADER_TYPES = ("short", "medium", "long")

ROLE_ORDER = ("selected", "best_uniform", "fixed_reference")
ROLE_LABELS = {
    "selected": "Selected policy",
    "best_uniform": "Best uniform policy",
    "fixed_reference": "Fixed reference (30, 120, 300)",
}
ROLE_COLORS = dict(zip(ROLE_ORDER, SERIES_COLORS))

EFFECT_METRICS = (
    "savings_bps",
    "objective_improvement_bps",
    "crossing_rate",
    "mean_delay_seconds",
    "execution_cost_bps",
    "risk_penalty_bps",
)

METRIC_LABELS = {
    "savings_bps": "Savings vs immediate (bps)",
    "objective_improvement_bps": "Objective improvement (bps)",
    "crossing_rate": "Crossing rate",
    "mean_delay_seconds": "Mean delay (s)",
    "execution_cost_bps": "Execution cost (bps)",
    "risk_penalty_bps": "Urgency penalty (bps)",
    "objective_bps": "Objective (bps)",
}


# Small statistics and formatting helpers
# ---------------------------------------

def interval(values, confidence):
    """Mean and Student-t half-width of independent daily values."""

    values = np.asarray(values, dtype=float)
    n = len(values)
    sd = values.std(ddof=1) if n > 1 else np.nan
    half_width = t.ppf((1 + confidence) / 2, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan

    return dict(n=n, mean=values.mean(), sd=sd, half_width=half_width,
                ci_low=values.mean() - half_width, ci_high=values.mean() + half_width)


def pm(mean, half_width, digits=3):
    return f"{mean:.{digits}f} ± {half_width:.{digits}f}"


def holds_label(holds):
    return "(" + ", ".join(f"{h:g}" for h in holds) + ")"


# Columns that hold input levels or labels: printed exactly (0.15, 120), never rounded.
PLAIN_COLUMNS = {"level", "Value", "scenario_id"}


def markdown(frame, digits=3):
    """A DataFrame as a GitHub markdown table, without extra dependencies."""

    def cell(value, plain):
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return ""
            return f"{value:g}" if plain else f"{value:.{digits}f}"
        return str(value)

    columns = [str(c) for c in frame.columns]
    plain = [c in PLAIN_COLUMNS for c in columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]

    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v, p) for v, p in zip(row, plain)) + " |")

    return "\n".join(lines)


# Load and annotate the study
# ---------------------------

class Study:
    def __init__(self, folder):
        tables = load_results(folder)

        self.design = tables["design"]
        self.scenarios = tables["scenarios"]
        self.selection = tables["selection_summary"]
        self.validation = tables["validation_summary"]
        self.daily = tables["validation_daily"]

        self.factors = list(self.design["levels"])
        self.confidence = self.design["confidence"]
        self.target = self.design["target_half_width_bps"]
        self.holds = {p["name"]: tuple(p["holding_seconds"]) for p in self.design["policies"]}

        # Each scenario's policy names for the three roles (a policy may fill several).
        self.roles = self.scenarios.set_index("scenario_id").rename(columns={
            "selected_policy": "selected",
            "uniform_policy": "best_uniform",
            "fixed_policy": "fixed_reference",
        })[list(ROLE_ORDER)]

        # Replications present in every scenario: lets factor contrasts stay paired.
        self.common_days = int(self.scenarios["validation_replications"].min())

    def role_daily(self, role, trader_type="all", common=True):
        """Validation daily rows of the policy filling `role` in each scenario."""

        names = self.roles[role].rename("policy").reset_index()
        rows = self.daily.merge(names, on=["scenario_id", "policy"])
        rows = rows[rows["trader_type"] == trader_type]

        if common:
            rows = rows[rows["replication"] < self.common_days]

        return rows

    def scenario_label(self, frame):
        return frame[["scenario_id"] + self.factors]


# Sections
# --------

def design_section(study):
    s = study.scenarios
    paired = study.validation[
        study.validation["metric"].isin(("savings_bps", "objective_improvement_bps"))
        & (study.validation["policy"] != "immediate_external")
    ]

    widths = paired.groupby("metric")["half_width"].describe()[["min", "50%", "max"]]
    widths["share_meeting_target"] = paired.groupby("metric")["precision_met"].apply(
        lambda x: x.astype(float).mean()
    )

    facts = pd.DataFrame([
        ("Scenarios", len(s)),
        ("Candidate policies", len(study.design["policies"])),
        ("Pilot days per scenario", study.design["pilot_days"]),
        ("Selection days (min / median / max)",
         f"{s.selection_replications.min()} / {s.selection_replications.median():g} / {s.selection_replications.max()}"),
        ("Selection days requested by pilot (min / median / max)",
         f"{s.selection_requested.min()} / {s.selection_requested.median():g} / {s.selection_requested.max()}"),
        ("Scenarios whose selection budget hit the cap", f"{int(s.selection_capped.sum())} of {len(s)}"),
        ("Validation days (min / median / max)",
         f"{s.validation_replications.min()} / {s.validation_replications.median():g} / {s.validation_replications.max()}"),
        ("Scenarios whose validation budget hit the cap", f"{int(s.validation_capped.sum())} of {len(s)}"),
        ("Target half-width (bps)", study.target),
        ("Confidence level", study.confidence),
        ("Master seed", study.design["seed"]),
        ("Runtime (s)", study.design.get("runtime_seconds", "")),
    ], columns=["Item", "Value"])

    widths = widths.reset_index().rename(columns={"50%": "median"})

    return facts, widths


def selection_section(study):
    s = study.scenarios.copy()

    for role in ("selected", "best_uniform"):
        column = "selected_policy" if role == "selected" else "uniform_policy"
        s[f"{role}_holds"] = s[column].map(lambda n: holds_label(study.holds[n]))

    choices = s[study.factors + ["selected_policy", "selected_holds", "uniform_policy",
                                 "selection_replications", "validation_replications"]]

    counts = (
        s.groupby(["selected_policy", "selected_holds"]).size()
        .rename("scenarios").reset_index().sort_values("scenarios", ascending=False)
    )

    # How the chosen holds respond to each factor (mean selected hold, seconds).
    holds = pd.DataFrame(s["selected_policy"].map(study.holds).tolist(),
                         columns=[f"{t}_hold" for t in TRADER_TYPES])
    holds = pd.concat([s[study.factors], holds], axis=1)

    hold_by_factor = pd.concat(
        [
            holds.groupby(factor)[[f"{t}_hold" for t in TRADER_TYPES]].mean()
            .reset_index().rename(columns={factor: "level"}).assign(factor=factor)
            for factor in study.factors
        ],
        ignore_index=True,
    )[["factor", "level"] + [f"{t}_hold" for t in TRADER_TYPES]]

    return choices, counts, hold_by_factor


def ranking_section(study, top=5):
    """Top policies by mean daily objective in the selection phase."""

    objective = study.selection[study.selection["metric"] == "objective_bps"].copy()
    objective["rank"] = objective.groupby("scenario_id")["mean"].rank(method="first")
    objective = objective[objective["rank"] <= top].sort_values(["scenario_id", "rank"])

    best = objective[objective["rank"] == 1].set_index("scenario_id")["mean"]
    objective["gap_to_best_bps"] = objective["mean"] - objective["scenario_id"].map(best)
    objective["holds"] = objective["policy"].map(lambda n: holds_label(study.holds[n]))

    ranking = objective[["scenario_id"] + study.factors + [
        "rank", "policy", "holds", "mean", "half_width", "gap_to_best_bps",
    ]].rename(columns={"mean": "objective_bps", "half_width": "objective_bps_half_width"})

    appearances = (
        ranking[ranking["rank"] <= 3].groupby(["policy", "holds"]).size()
        .rename("scenarios_in_top_3").reset_index()
        .sort_values("scenarios_in_top_3", ascending=False)
    )

    runner_up = ranking[ranking["rank"] == 2].set_index("scenario_id")["gap_to_best_bps"]

    return ranking, appearances, runner_up


def validation_section(study):
    """Validation means ± half-widths for every role, plus paired role contrasts."""

    rows = []

    for role in ROLE_ORDER:
        names = study.roles[role].rename("policy").reset_index()
        summary = study.validation.merge(names, on=["scenario_id", "policy"])

        for metric in ("savings_bps", "objective_improvement_bps", "crossing_rate", "mean_delay_seconds"):
            part = summary[summary["metric"] == metric]
            rows.append(part.assign(role=role)[
                ["scenario_id", "role", "policy", "metric", "n", "mean", "half_width"]
            ])

    long = pd.concat(rows, ignore_index=True)

    # Paired contrasts on identical validation days: positive favors the selected policy.
    contrasts = []
    all_rows = study.daily[study.daily["trader_type"] == "all"]

    for scenario_id, policies in study.roles.iterrows():
        days = all_rows[all_rows["scenario_id"] == scenario_id].pivot(
            index="replication", columns="policy", values="objective_bps",
        )

        for other in ("best_uniform", "fixed_reference"):
            difference = days[policies[other]] - days[policies["selected"]]
            estimate = interval(difference, study.confidence)

            contrasts.append(dict(
                scenario_id=scenario_id,
                comparison=f"{other} minus selected",
                same_policy=policies[other] == policies["selected"],
                **estimate,
            ))

    contrasts = pd.DataFrame(contrasts)
    contrasts["selected_significantly_better"] = contrasts["ci_low"] > 0
    contrasts["selected_significantly_worse"] = contrasts["ci_high"] < 0

    # One wide row per scenario, for the report.
    wide = study.scenarios[["scenario_id"] + study.factors].copy()

    for role in ROLE_ORDER:
        part = long[(long["role"] == role) & (long["metric"] == "objective_improvement_bps")]
        part = part.set_index("scenario_id")
        wide[f"{role} obj. impr."] = [
            pm(part.at[i, "mean"], part.at[i, "half_width"]) for i in wide["scenario_id"]
        ]

    for comparison, column in (
        ("best_uniform minus selected", "selected gain vs uniform"),
        ("fixed_reference minus selected", "selected gain vs fixed"),
    ):
        part = contrasts[contrasts["comparison"] == comparison].set_index("scenario_id")
        wide[column] = [
            "same policy" if part.at[i, "same_policy"]
            else pm(part.at[i, "mean"], part.at[i, "half_width"])
            for i in wide["scenario_id"]
        ]

    return long, contrasts, wide


def factor_effects(study, role):
    """Marginal level means and adjacent-level paired contrasts of each factor.

    Averages over the other factors on each common validation day, so every
    level sees the same days; intervals are across those days.
    """

    rows = study.role_daily(role)
    levels, contrasts = [], []

    for factor in study.factors:
        per_day = rows.groupby([factor, "replication"])[list(EFFECT_METRICS)].mean()
        values = sorted(rows[factor].unique())

        for metric in EFFECT_METRICS:
            series = per_day[metric].unstack(factor)

            for level in values:
                levels.append(dict(factor=factor, level=level, metric=metric,
                                   **interval(series[level], study.confidence)))

            for low, high in zip(values, values[1:]):
                contrasts.append(dict(
                    factor=factor, metric=metric, contrast=f"{high:g} vs {low:g}",
                    **interval(series[high] - series[low], study.confidence),
                ))

    return pd.DataFrame(levels), pd.DataFrame(contrasts)


def interaction_tables(study, role):
    """Two-way tables of scenario validation means, averaged over other factors."""

    names = study.roles[role].rename("policy").reset_index()
    summary = study.validation.merge(names, on=["scenario_id", "policy"])

    pairs = (
        ("arrival_rate_per_hour", "buy_probability", "savings_bps"),
        ("arrival_rate_per_hour", "buy_probability", "crossing_rate"),
        ("annual_volatility", "urgency_scale", "objective_improvement_bps"),
        ("arrival_rate_per_hour", "urgency_scale", "objective_improvement_bps"),
        ("arrival_rate_per_hour", "annual_volatility", "mean_delay_seconds"),
    )

    tables = []

    for rows, columns, metric in pairs:
        if rows not in study.factors or columns not in study.factors:
            continue

        part = summary[summary["metric"] == metric]
        table = part.pivot_table(index=rows, columns=columns, values="mean", aggfunc="mean")
        table.columns = [f"{columns}={c:g}" for c in table.columns]
        tables.append((metric, rows, columns, table.reset_index()))

    return tables


def trader_type_section(study):
    """Per-type outcomes by arrival rate, for the fixed reference and selected policies."""

    out = []

    for role in ("fixed_reference", "selected"):
        for trader_type in TRADER_TYPES:
            rows = study.role_daily(role, trader_type)

            for level, part in [("all levels", rows)] + list(rows.groupby("arrival_rate_per_hour")):
                per_day = part.groupby("replication")[list(EFFECT_METRICS)].mean()

                for metric in ("savings_bps", "objective_improvement_bps", "crossing_rate", "mean_delay_seconds"):
                    out.append(dict(role=role, trader_type=trader_type,
                                    arrival_rate_per_hour=level, metric=metric,
                                    **interval(per_day[metric], study.confidence)))

    return pd.DataFrame(out)


# Figures
# -------

def plot_factor_effects(levels, study, role, path):
    metrics = ("savings_bps", "objective_improvement_bps", "crossing_rate", "mean_delay_seconds")
    style_axes()

    fig, axes = plt.subplots(len(metrics), len(study.factors),
                             figsize=(3.3 * len(study.factors), 2.6 * len(metrics)),
                             sharey="row", squeeze=False)

    color = ROLE_COLORS[role]

    for i, metric in enumerate(metrics):
        for j, factor in enumerate(study.factors):
            ax = axes[i][j]
            part = levels[(levels["factor"] == factor) & (levels["metric"] == metric)]

            ax.fill_between(part["level"], part["ci_low"], part["ci_high"], color=color, alpha=0.18, lw=0)
            ax.plot(part["level"], part["mean"], color=color, lw=2, marker="o", ms=5)

            if i == len(metrics) - 1:
                ax.set_xlabel(factor, color=MUTED)
            if j == 0:
                ax.set_ylabel(METRIC_LABELS[metric], color=MUTED, fontsize=9)

    fig.suptitle(f"Factor effects: {ROLE_LABELS[role]} (validation days, averaged over other factors)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.text(0.01, 0.005, "Bands: 95% CI across common validation days", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scenario_objective(long, study, path):
    """Objective improvement for each role, faceted by urgency x volatility."""

    data = long[long["metric"] == "objective_improvement_bps"].merge(
        study.scenarios[["scenario_id"] + study.factors], on="scenario_id",
    )

    urgency = sorted(data["urgency_scale"].unique())
    volatility = sorted(data["annual_volatility"].unique())
    buy = sorted(data["buy_probability"].unique())
    styles = dict(zip(buy, ("-", "--", ":")))

    style_axes()
    fig, axes = plt.subplots(len(urgency), len(volatility),
                             figsize=(3.6 * len(volatility), 2.7 * len(urgency)),
                             sharex=True, sharey=True, squeeze=False)

    for i, u in enumerate(urgency):
        for j, v in enumerate(volatility):
            ax = axes[i][j]
            panel = data[(data["urgency_scale"] == u) & (data["annual_volatility"] == v)]

            for k, role in enumerate(ROLE_ORDER):
                # Offset roles slightly so a policy filling two roles stays visible.
                dodge = 1 + 0.025 * (k - 1)

                for b in buy:
                    line = panel[(panel["role"] == role) & (panel["buy_probability"] == b)]
                    line = line.sort_values("arrival_rate_per_hour")

                    ax.errorbar(line["arrival_rate_per_hour"] * dodge, line["mean"], yerr=line["half_width"],
                                color=ROLE_COLORS[role], ls=styles[b], lw=1.8, marker="o", ms=4,
                                capsize=2, label=f"{ROLE_LABELS[role]}, buy p={b:g}")

            ax.set_title(f"urgency {u:g}, volatility {v:g}", loc="left", fontsize=9, color=TEXT)

            if i == len(urgency) - 1:
                ax.set_xlabel("arrival_rate_per_hour", color=MUTED)
            if j == 0:
                ax.set_ylabel("Objective impr. (bps)", color=MUTED, fontsize=9)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Error bars: 95% CI across validation days; roles offset horizontally "
             "so coinciding policies stay visible", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trader_types(types, path):
    data = types[(types["role"] == "fixed_reference") & (types["arrival_rate_per_hour"] != "all levels")]
    metrics = ("savings_bps", "crossing_rate", "mean_delay_seconds")

    style_axes()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), squeeze=False)

    for ax, metric in zip(axes[0], metrics):
        for color, trader_type in zip(SERIES_COLORS, TRADER_TYPES):
            line = data[(data["metric"] == metric) & (data["trader_type"] == trader_type)]
            x = line["arrival_rate_per_hour"].astype(float)

            ax.fill_between(x, line["ci_low"], line["ci_high"], color=color, alpha=0.18, lw=0)
            ax.plot(x, line["mean"], color=color, lw=2, marker="o", ms=5, label=trader_type)

        ax.set_title(METRIC_LABELS[metric], loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("arrival_rate_per_hour", color=MUTED)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.text(0.01, 0.01, "Fixed reference (30, 120, 300); averaged over other factors; bands: 95% CI",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Report
# ------

def effects_markdown(levels, contrasts):
    parts = []

    for metric in EFFECT_METRICS:
        lv = levels[levels["metric"] == metric]
        ct = contrasts[contrasts["metric"] == metric]

        table = lv.assign(**{"mean ± hw": [pm(m, h) for m, h in zip(lv["mean"], lv["half_width"])]})
        table = table[["factor", "level", "mean ± hw"]]

        diff = ct.assign(**{
            "paired change ± hw": [pm(m, h) for m, h in zip(ct["mean"], ct["half_width"])],
            "significant": np.where((ct["ci_low"] > 0) | (ct["ci_high"] < 0), "yes", "no"),
        })[["factor", "contrast", "paired change ± hw", "significant"]]

        parts.append(f"**{METRIC_LABELS[metric]}**\n\n" + markdown(table)
                     + "\n\nAdjacent-level contrasts (same days):\n\n" + markdown(diff))

    return "\n\n".join(parts)


def write_report(study, folder):
    out = Path(folder) / "report"
    out.mkdir(parents=True, exist_ok=True)

    PLAIN_COLUMNS.update(study.factors)

    facts, widths = design_section(study)
    choices, counts, hold_by_factor = selection_section(study)
    ranking, appearances, runner_up = ranking_section(study)
    long, contrasts, wide = validation_section(study)
    types = trader_type_section(study)

    effects = {role: factor_effects(study, role) for role in ("fixed_reference", "selected")}
    interactions = {role: interaction_tables(study, role) for role in ("fixed_reference", "selected")}

    # CSV exports: everything the report shows, at full precision.
    exports = dict(
        design_facts=facts, precision=widths, selected_policies=choices,
        selected_policy_counts=counts, selected_holds_by_factor=hold_by_factor,
        selection_top5=ranking, selection_top3_counts=appearances,
        validation_by_role=long, validation_paired_contrasts=contrasts,
        validation_overview=wide, trader_types=types,
    )

    for role, (levels, diffs) in effects.items():
        exports[f"factor_levels_{role}"] = levels
        exports[f"factor_contrasts_{role}"] = diffs

    for name, table in exports.items():
        table.to_csv(out / f"{name}.csv", index=False)

    for role, (levels, _) in effects.items():
        plot_factor_effects(levels, study, role, out / f"fig_factor_effects_{role}.png")

    plot_scenario_objective(long, study, out / "fig_objective_by_scenario.png")
    plot_trader_types(types, out / "fig_trader_types.png")

    # Headline numbers, computed rather than typed.
    fixed_vs = contrasts[(contrasts["comparison"] == "fixed_reference minus selected") & ~contrasts["same_policy"]]
    uniform_vs = contrasts[(contrasts["comparison"] == "best_uniform minus selected") & ~contrasts["same_policy"]]
    fixed_role = long[(long["role"] == "fixed_reference")]
    selected_role = long[(long["role"] == "selected")]

    def role_range(frame, metric):
        values = frame[frame["metric"] == metric]["mean"]
        return f"{values.min():.2f} to {values.max():.2f} (median {values.median():.2f})"

    # Selections at the edge of the candidate grid: the optimum may lie beyond it.
    largest_hold = max(max(h) for h in study.holds.values())
    at_edge = study.scenarios[
        study.scenarios["selected_policy"].map(lambda n: min(study.holds[n]) == largest_hold)
    ]
    edge_urgency = ", ".join(f"{u:g}" for u in sorted(at_edge["urgency_scale"].unique())) or "none"

    headline = [
        f"- Scenarios: {len(study.scenarios)}; common validation days used for factor effects: {study.common_days}.",
        f"- Selected policy, validation objective improvement vs immediate: {role_range(selected_role, 'objective_improvement_bps')} bps.",
        f"- Selected policy, validation savings vs immediate: {role_range(selected_role, 'savings_bps')} bps.",
        f"- Fixed reference, validation savings vs immediate: {role_range(fixed_role, 'savings_bps')} bps; crossing rate {role_range(fixed_role, 'crossing_rate')}.",
        f"- Selected differs from fixed reference in {len(fixed_vs)} scenarios; selected significantly better on fresh days in "
        f"{int(fixed_vs['selected_significantly_better'].sum())}, significantly worse in {int(fixed_vs['selected_significantly_worse'].sum())}.",
        f"- Selected differs from best uniform in {len(uniform_vs)} scenarios; selected significantly better in "
        f"{int(uniform_vs['selected_significantly_better'].sum())}, significantly worse in {int(uniform_vs['selected_significantly_worse'].sum())}.",
        f"- Selection margin (runner-up minus best, mean daily objective): median {runner_up.median():.3f} bps; "
        f"under 0.05 bps in {int((runner_up < 0.05).sum())} scenarios.",
        f"- {len(at_edge)} scenarios selected the largest hold in the candidate set ({largest_hold:g} s) for every "
        f"trader type (urgency_scale levels: {edge_urgency}); there the best policy may lie beyond the grid.",
    ]

    sections = [
        "# Crossing desk study: results report",
        "Generated by `python -m analysis.report` from the saved study tables. "
        "All intervals are pointwise 95% Student-t intervals across independent days, "
        "without multiple-comparison adjustment. They reflect Monte Carlo noise only, "
        "not uncertainty in model assumptions. Positive savings and objective improvements "
        "mean better than immediate external execution on the same days. CSVs in this folder "
        "hold every table at full precision.",

        "## 1. Headline numbers\n\n" + "\n".join(headline),

        "## 2. Design and achieved precision\n\n" + markdown(facts)
        + "\n\nAchieved validation half-widths (bps) for paired differences, non-benchmark policies:\n\n"
        + markdown(widths),

        "## 3. Which policies were selected\n\nSelection-phase ranking by mean daily objective bps "
        "(cost + urgency penalty), ties to smaller total hold.\n\n" + markdown(counts)
        + "\n\nMean selected hold (seconds) at each factor level, averaged over the other factors:\n\n"
        + markdown(hold_by_factor, 1)
        + "\n\nPolicies most often in a scenario's top 3:\n\n" + markdown(appearances.head(12))
        + "\n\nPer-scenario choices:\n\n" + markdown(choices),

        "## 4. Validation on fresh days\n\nObjective improvement vs immediate (bps, mean ± 95% half-width) "
        "for each role, and the selected policy's paired gain over the other roles "
        "(other policy's objective minus selected's, on identical days; positive favors selected).\n\n"
        + markdown(wide)
        + "\n\n![Objective by scenario](fig_objective_by_scenario.png)",

        "## 5. Factor effects: fixed reference policy\n\nThe same (30, 120, 300) policy in every scenario, "
        "so changes come from the inputs alone. Level means average over the other factors on each "
        "common validation day; contrasts are paired across those days.\n\n"
        "![Fixed reference factor effects](fig_factor_effects_fixed_reference.png)\n\n"
        + effects_markdown(*effects["fixed_reference"]),

        "## 6. Factor effects: scenario-selected policy\n\nHere both the inputs and the chosen holds "
        "change between scenarios, so this shows how the best achievable outcome responds.\n\n"
        "![Selected policy factor effects](fig_factor_effects_selected.png)\n\n"
        + effects_markdown(*effects["selected"]),
    ]

    for role, title in (("fixed_reference", "fixed reference"), ("selected", "selected policy")):
        blocks = [
            f"**{METRIC_LABELS[metric]}** by {rows} × {columns}\n\n" + markdown(table)
            for metric, rows, columns, table in interactions[role]
        ]
        sections.append(f"## {7 if role == 'fixed_reference' else 8}. Two-way tables: {title}\n\n"
                        "Means of scenario validation means, averaged over the remaining factors.\n\n"
                        + "\n\n".join(blocks))

    type_table = types[types["arrival_rate_per_hour"].astype(str) == "all levels"].copy()
    type_table["mean ± hw"] = [pm(m, h) for m, h in zip(type_table["mean"], type_table["half_width"])]
    type_table = type_table.pivot_table(index=["role", "trader_type"], columns="metric",
                                        values="mean ± hw", aggfunc="first").reset_index()
    type_table.columns.name = None

    sections.append(
        "## 9. Trader types\n\nPer-type outcomes over all scenarios (each type uses its own "
        "volume and notional). By-arrival-rate values are in `trader_types.csv`.\n\n"
        + markdown(type_table) + "\n\n![Trader types](fig_trader_types.png)"
    )

    sections.append(
        "## 10. Notes for interpretation\n\n"
        "- Selection ranks a finite preset set of 33 policies; it is not a global optimum.\n"
        "- Scenarios share random days by replication number (common random numbers), so "
        "cross-scenario contrasts are paired and tighter than independent comparisons.\n"
        "- The urgency penalty is an assumed preference. It changes the objective and the "
        "selected policy, but not the execution cost of a fixed policy.\n"
        "- Budgets capped at the maximum mean the 0.15 bps target was not always met; "
        "see section 2 for achieved half-widths.\n"
        "- The best uniform policy can be immediate_external (all holds zero), which counts as uniform.\n"
        "- Selection uses one sample; when the runner-up is close, the selected policy can validate "
        "slightly worse than an alternative on fresh days (winner's curse).\n"
        "- Prices are exogenous with zero drift: waiting carries no expected dollar cost, only variance."
    )

    path = out / "report.md"
    path.write_text("\n\n".join(sections) + "\n")

    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="Folder written by analysis.run_experiment")
    args = parser.parse_args(argv)

    print(f"Wrote {write_report(Study(args.folder), args.folder)}")


if __name__ == "__main__":
    main()
