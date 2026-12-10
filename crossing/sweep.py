"""Evaluate policies across config scenarios and independent days, in parallel.

The unit of work is one (scenario, replication) day: generate the day once,
then run every policy on it. Days are independent, so they spread across
processes; policies within a day stay paired (common random numbers).
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
import sys
import time

import numpy as np
import pandas as pd

from .config import (
    GROUPS, IMMEDIATE, Config, sweep_policies, validate_config, validate_policies,
)
from .desk import simulate_day
from .market import day_seed, generate_day
from .metrics import DAY_METRICS, KEY_METRICS, PAIRED_METRICS
from .stats import summarize


ID_COLUMNS = ("replication", "day_seed", "policy", "trader_type")


# Main entry point: sweep config factors
# --------------------------------------

def sweep(
    factors=None,
    base_config=None,
    policies=None,
    days=50,
    seed=20261201,
    phase=0,
    workers=None,
    progress=True,
):
    """Run every policy on `days` independent days for each factor combination.

    Example:
        daily = sweep({"arrival_rate_per_hour": [120, 240, 480]}, days=50)
        table = summarize_sweep(daily)

    factors: {Config field: values}; combinations form a full factorial grid.
        Omit for a single scenario at base_config.
    policies: defaults to sweep_policies(); the immediate benchmark is always
        computed for paired savings and added to the output if missing.
    workers: processes to use; None means all cores, 1 runs serially.

    Returns a tidy DataFrame: one row per scenario, day, policy, and
    trader_type ("all", "short", "medium", "long").
    """

    if isinstance(days, bool) or not isinstance(days, int) or days < 2:
        raise ValueError("days must be an integer >= 2")

    policies = validate_policies(sweep_policies() if policies is None else policies)

    if IMMEDIATE not in policies:
        policies = (IMMEDIATE,) + policies

    scenarios = scenario_grid(factors, base_config)
    factor_names = list(factors or {})

    jobs = [
        (scenario_id, config, policies, seed, phase, replication)
        for scenario_id, _, config in scenarios
        for replication in range(days)
    ]

    with make_executor(workers) as executor:
        frames = run_jobs(executor, jobs, progress)

    daily = pd.concat(frames, ignore_index=True)

    # Attach each scenario's factor values as columns.
    lookup = pd.DataFrame(
        [dict(scenario_id=sid, **values) for sid, values, _ in scenarios]
    )

    daily = lookup.merge(daily, on="scenario_id", how="right")

    return daily[["scenario_id"] + factor_names + list(ID_COLUMNS) + list(all_metrics())]


def summarize_sweep(daily, metrics=KEY_METRICS, confidence=0.95):
    """Mean and confidence interval per scenario, policy, and trader type."""

    by = [c for c in daily.columns if c not in ID_COLUMNS[:2] and c not in all_metrics()]

    return summarize(daily, by=by, metrics=metrics, confidence=confidence)


# Scenarios
# ---------

def scenario_grid(factors=None, base_config=None):
    """Cartesian product of factor levels: [(scenario_id, factor values, config)]."""

    base_config = Config() if base_config is None else base_config
    validate_config(base_config)

    factors = dict(factors or {})

    if any(not len(values) for values in factors.values()):
        raise ValueError("Every factor needs at least one level")

    names = tuple(factors)
    scenarios = []

    for scenario_id, values in enumerate(product(*(factors[n] for n in names))):
        values = dict(zip(names, values))
        scenarios.append((scenario_id, values, base_config.with_factors(**values)))

    return scenarios


# Evaluate one day
# ----------------

def evaluate_day(config, policies, seed, phase, replication):
    """Generate one day, run every policy on it, and pair against the benchmark."""

    seed_for_day = day_seed(seed, phase, replication)
    day = generate_day(config, seed_for_day)

    # Generated days are valid by construction; policies were checked upfront.
    baseline = simulate_day(day, IMMEDIATE, validate=False).summary
    blocks = []

    for policy in policies:
        summary = (
            baseline if policy == IMMEDIATE
            else simulate_day(day, policy, validate=False).summary
        )

        # Pair BEFORE estimating variability: positive differences are savings.
        paired = dict(
            savings_dollars=(
                baseline["execution_cost_dollars"] - summary["execution_cost_dollars"]
            ),
            savings_bps=baseline["execution_cost_bps"] - summary["execution_cost_bps"],
            objective_improvement_bps=(
                baseline["objective_bps"] - summary["objective_bps"]
            ),
        )

        blocks.append({**summary, **paired})

    groups = len(GROUPS)

    columns = dict(
        replication=replication,
        day_seed=seed_for_day,
        policy=np.repeat([p.name for p in policies], groups),
        trader_type=np.tile(GROUPS, len(policies)),
    )

    for name in DAY_METRICS + PAIRED_METRICS:
        columns[name] = np.concatenate([block[name] for block in blocks])

    return pd.DataFrame(columns)


def evaluate_days(config, policies, days, seed, phase, executor=None, progress=False):
    """Daily rows for one scenario: evaluate_day over replications 0..days-1."""

    jobs = [(0, config, policies, seed, phase, r) for r in range(days)]
    frames = run_jobs(executor, jobs, progress)

    return pd.concat(frames, ignore_index=True).drop(columns="scenario_id")


# Parallel execution
# ------------------

class SerialExecutor:
    """Stand-in for a process pool when workers=1; easier to debug and profile."""

    def map(self, function, *iterables, chunksize=1):
        return map(function, *iterables)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_executor(workers=None):
    workers = os.cpu_count() if workers is None else workers

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    return SerialExecutor() if workers == 1 else ProcessPoolExecutor(workers)


def run_jobs(executor, jobs, progress=False):
    executor = SerialExecutor() if executor is None else executor
    workers = getattr(executor, "_max_workers", 1)
    chunksize = max(1, len(jobs) // (workers * 8))

    frames, start = [], time.time()

    # Live counter in a terminal; only the final line when output is redirected.
    live = progress and sys.stderr.isatty()
    report_every = max(1, len(jobs) // 20)

    for count, frame in enumerate(executor.map(_run_job, jobs, chunksize=chunksize), 1):
        frames.append(frame)
        done = count == len(jobs)

        if (live and count % report_every == 0) or (progress and done):
            print(
                f"\r  {count}/{len(jobs)} days  {time.time() - start:6.1f}s elapsed",
                end="\n" if done else "",
                file=sys.stderr,
            )

    return frames


def _run_job(job):
    scenario_id, config, policies, seed, phase, replication = job
    frame = evaluate_day(config, policies, seed, phase, replication)
    frame.insert(0, "scenario_id", scenario_id)

    return frame


# Column helpers
# --------------

def all_metrics():
    return DAY_METRICS + PAIRED_METRICS

