"""Checks for the crossing package.

Run with:  python -m tests.test_crossing   (or pytest, if installed)
"""

import math

import numpy as np

from crossing import (
    GROUPS, IMMEDIATE, Config, Policy, confidence_interval, generate_day,
    run_simulation, simulate_day, summarize, sweep,
)


# Golden values from the original single-file simulation.py (seed 42, defaults).
GOLDEN = dict(
    order_count=1626,
    execution_cost_dollars=23876.26909568475,
    objective_bps=1.8443951780134125,
    crossing_rate=0.6352996707218636,
    mean_delay_seconds=25.420751898696402,
)

REFERENCE = Policy("reference", (30, 120, 300))


def close(a, b, tolerance=1e-9):
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


def test_matches_original_implementation():
    metrics = run_simulation(seed=42, keep_fills=False).metrics

    for name, expected in GOLDEN.items():
        assert close(metrics[name], expected), (name, metrics[name], expected)


def test_same_seed_same_day():
    first = run_simulation(seed=7).metrics
    second = run_simulation(seed=7).metrics

    assert first == second


def test_every_share_executes_once():
    day = generate_day(Config(), 3)
    fills = simulate_day(day, REFERENCE, keep_fills=True).fills

    executed = fills.groupby("order_id")["shares"].sum().reindex(range(day.order_count))

    assert np.array_equal(executed.to_numpy(), day.shares)


def test_internal_fills_balance_buys_and_sells():
    day = generate_day(Config(), 4)
    fills = simulate_day(day, REFERENCE, keep_fills=True).fills
    internal = fills[fills["internal"]]

    assert internal.loc[internal["side"] == 1, "shares"].sum() == \
        internal.loc[internal["side"] == -1, "shares"].sum()


def test_immediate_never_crosses():
    result = simulate_day(generate_day(Config(), 5), IMMEDIATE)

    assert result.metrics["crossing_rate"] == 0
    assert result.metrics["mean_delay_seconds"] == 0
    assert result.metrics["risk_penalty_dollars"] == 0


def test_type_dollars_add_up_to_total():
    summary = simulate_day(generate_day(Config(), 6), REFERENCE).summary

    for name in ("execution_cost_dollars", "risk_penalty_dollars", "total_shares"):
        assert close(summary[name][0], summary[name][1:].sum(), 1e-12), name


def test_summarize_matches_confidence_interval():
    daily = sweep(days=5, workers=1, progress=False)
    rows = daily[(daily["policy"] == "uniform_30s") & (daily["trader_type"] == "all")]

    table = summarize(rows, ["policy"], ["savings_bps"])
    direct = confidence_interval(rows["savings_bps"])

    assert close(table["mean"].iloc[0], direct["mean"])
    assert close(table["half_width"].iloc[0], direct["half_width"])


def test_parallel_matches_serial():
    factors = {"arrival_rate_per_hour": [120.0, 480.0]}

    serial = sweep(factors, days=4, workers=1, progress=False)
    parallel = sweep(factors, days=4, workers=2, progress=False)

    assert serial.equals(parallel)
    assert len(serial) == 2 * 4 * 4 * len(GROUPS)  # Scenarios x days x policies x groups.


def test_policies_are_paired_on_identical_days():
    daily = sweep(days=3, workers=1, progress=False)
    shares = daily[daily["trader_type"] == "all"].groupby("replication")["total_shares"]

    assert (shares.nunique() == 1).all()


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_")]

    for name, test in tests:
        test()
        print(f"ok  {name}")

    print(f"{len(tests)} passed")
