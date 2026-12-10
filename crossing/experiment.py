"""Select and validate a holding-time policy for each scenario.

For every factorial scenario: pilot days plan budgets, selection days rank
the finite policy set, and fresh validation days evaluate the selected rule,
the best uniform rule, and an unchanged reference rule. This is policy
comparison, not a claim of a continuous or global optimum.

For plain "how do outputs change with the config" questions, use sweep().
"""

from dataclasses import asdict
import math

import pandas as pd

from .config import (
    DEFAULT_LEVELS, FIXED_REFERENCE_HOLDS, IMMEDIATE, Config,
    candidate_policies, validate_policies,
)
from .metrics import DAY_METRICS, PAIRED_METRICS
from .stats import pilot_sd, plan_replications, summarize, validate_confidence
from .sweep import evaluate_days, make_executor, scenario_grid


PILOT, SELECTION, VALIDATION = 0, 1, 2  # Phases get separate random days.


def run_experiment(
    base_config=None,
    levels=None,
    policies=None,
    pilot_days=10,
    selection_minimum=40,
    validation_minimum=60,
    maximum_days=200,
    target_half_width_bps=0.15,
    confidence=0.95,
    seed=20261201,
    workers=None,
    progress=True,
):
    """Compare preset policies across scenarios; return a dict of DataFrames.

    Tables: scenarios, selection_summary, validation_summary, validation_daily.
    Summaries are long (one row per metric); daily rows include trader types.
    """

    counts = (pilot_days, selection_minimum, validation_minimum, maximum_days)

    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in counts):
        raise ValueError("Day counts must be integers >= 2")

    if maximum_days < max(selection_minimum, validation_minimum):
        raise ValueError("maximum_days must cover both minimum budgets")

    if not math.isfinite(target_half_width_bps) or target_half_width_bps <= 0:
        raise ValueError("target_half_width_bps must be positive")

    validate_confidence(confidence)

    base_config = Config() if base_config is None else base_config
    levels = DEFAULT_LEVELS if levels is None else levels
    policies = validate_policies(candidate_policies() if policies is None else policies)

    fixed = next(
        (
            p for p in policies
            if p.crossing_enabled and tuple(p.holding_seconds) == FIXED_REFERENCE_HOLDS
        ),
        None,
    )

    if IMMEDIATE not in policies or fixed is None:
        raise ValueError(
            "Include immediate_external and a reference policy with holds (30, 120, 300)"
        )

    holds = {p.name: p.holding_seconds for p in policies}
    uniform_names = {p.name for p in policies if p.is_uniform}

    budget = dict(
        pilot_days=pilot_days,
        maximum=maximum_days,
        target_half_width_bps=target_half_width_bps,
        confidence=confidence,
    )

    tables = dict(scenarios=[], selection_summary=[], validation_summary=[], validation_daily=[])
    scenarios = scenario_grid(levels, base_config)

    with make_executor(workers) as executor:
        def evaluate(config, chosen, days, phase):
            return evaluate_days(config, chosen, days, seed, phase, executor)

        for scenario_id, factors, config in scenarios:
            if progress:
                print(f"Scenario {scenario_id + 1}/{len(scenarios)}: {factors}", flush=True)

            # 1. Pilot: estimate paired variability to plan the selection budget.
            pilot = policy_summary(evaluate(config, policies, pilot_days, PILOT), confidence)
            selection_plan = plan_replications(
                pilot_sd(pilot), minimum=selection_minimum, **budget
            )

            # 2. Selection: rank all candidates on new days.
            selection = policy_summary(
                evaluate(config, policies, selection_plan["replications"], SELECTION),
                confidence,
            )

            # Ranking all three holding times together respects shared matching supply.
            objective = selection.query("metric == 'objective_bps'").set_index("policy")["mean"]
            rank = lambda name: (objective[name], sum(holds[name]), name)

            selected_name = min(objective.index, key=rank)
            uniform_name = min((n for n in objective.index if n in uniform_names), key=rank)

            # 3. Validation: fresh days for the shortlisted policies only.
            names = {IMMEDIATE.name, selected_name, uniform_name, fixed.name}
            shortlist = [p for p in policies if p.name in names]

            validation_plan = plan_replications(
                pilot_sd(pilot[pilot["policy"].isin(names)]),
                minimum=validation_minimum,
                **budget,
            )

            validation_daily = evaluate(
                config, shortlist, validation_plan["replications"], VALIDATION
            )
            validation = policy_summary(validation_daily, confidence)

            # Record the scenario, its choices, and both sample-size plans.
            details = dict(scenario_id=scenario_id, **factors)

            tables["scenarios"].append(
                dict(
                    details,
                    selected_policy=selected_name,
                    uniform_policy=uniform_name,
                    fixed_policy=fixed.name,
                    **{f"selection_{k}": v for k, v in selection_plan.items()},
                    **{f"validation_{k}": v for k, v in validation_plan.items()},
                )
            )

            for name, summary in (
                ("selection_summary", selection),
                ("validation_summary", validation),
            ):
                summary = summary.assign(
                    selected_on_training=summary["policy"] == selected_name,
                    fixed_reference=summary["policy"] == fixed.name,
                    precision_met=precision_flags(summary, target_half_width_bps),
                )
                tables[name].append(with_details(summary, details))

            tables["validation_daily"].append(with_details(validation_daily, details))

    output = dict(
        scenarios=pd.DataFrame(tables.pop("scenarios")),
        **{name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()},
    )

    output["design"] = dict(
        seed=seed,
        confidence=confidence,
        base_config=asdict(base_config),
        levels={k: list(v) for k, v in levels.items()},
        policies=[asdict(p) for p in policies],

        pilot_days=pilot_days,
        selection_minimum=selection_minimum,
        validation_minimum=validation_minimum,
        maximum_days=maximum_days,
        target_half_width_bps=target_half_width_bps,
    )

    return output


# Helpers
# -------

def policy_summary(daily, confidence):
    """Summaries of the aggregate ("all") rows, one row per policy and metric."""

    rows = daily[daily["trader_type"] == "all"]

    return summarize(rows, ["policy"], DAY_METRICS + PAIRED_METRICS, confidence)


def precision_flags(summary, target_half_width_bps):
    """Achieved precision for paired bps differences; missing for other metrics."""

    paired = summary["metric"].isin(("savings_bps", "objective_improvement_bps"))

    return (summary["half_width"] <= target_half_width_bps).where(paired)


def with_details(frame, details):
    frame = frame.copy()

    for position, (name, value) in enumerate(details.items()):
        frame.insert(position, name, [value] * len(frame))

    return frame
