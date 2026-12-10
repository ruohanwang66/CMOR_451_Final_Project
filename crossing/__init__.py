"""Central crossing desk simulation.

Quick start:
    from crossing import Config, run_simulation, sweep, summarize_sweep

    one_day = run_simulation(holding_seconds=(30, 120, 300), seed=42)
    daily = sweep({"arrival_rate_per_hour": [120, 240, 480]}, days=50)
    table = summarize_sweep(daily)

Modules, in dependency order:
    config      Config, Policy, preset policies, validation
    market      random day generation (the only randomness)
    desk        discrete-event execution of one policy on one day
    metrics     fill pricing and daily summaries
    stats       confidence intervals and sample-size planning
    sweep       many scenarios x days x policies, in parallel
    experiment  pilot -> selection -> validation study
    results     save/load tables

Nothing runs, prints, or writes files when the package is imported.
"""

from .config import (
    DEFAULT_LEVELS, GROUPS, IMMEDIATE, TRADER_TYPES, Config, Policy,
    candidate_policies, policy_by_name, specific_policy, sweep_policies, uniform_policy,
)
from .desk import DayResult, simulate_day
from .experiment import run_experiment
from .market import TradingDay, day_seed, generate_day
from .metrics import DAY_METRICS, KEY_METRICS, PAIRED_METRICS
from .results import load_results, save_results
from .stats import confidence_interval, summarize, wide
from .sweep import evaluate_day, scenario_grid, summarize_sweep, sweep


def run_simulation(
    config=None,
    holding_seconds=(30, 120, 300),
    seed=20261201,
    immediate_external=False,
    keep_fills=True,
):
    """Generate and execute ONE trading day; return a DayResult.

    result.metrics, result.by_type, and result.fills (a DataFrame) hold the output.
    Reusing a seed/config regenerates the same orders and market price path.
    """

    config = Config() if config is None else config
    policy = IMMEDIATE if immediate_external else Policy("chosen_holds", tuple(holding_seconds))

    return simulate_day(generate_day(config, seed), policy, keep_fills=keep_fills)
