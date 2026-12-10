"""Price fills and summarize one day's measurements, using whole arrays.

The desk only logs WHICH order traded, how many shares, when, and whether
internally. Every price, charge, and penalty is computed here afterwards.
"""

import numpy as np
import pandas as pd

from .config import GROUPS, TRADER_TYPES


# Metric names, in output order
# -----------------------------

DAY_METRICS = (
    "order_count",
    "total_shares",
    "arrival_notional_dollars",

    "execution_cost_dollars",
    "spread_cost_dollars",
    "fee_cost_dollars",
    "impact_cost_dollars",
    "price_move_cost_dollars",

    "risk_penalty_dollars",
    "objective_dollars",

    "execution_cost_bps",
    "risk_penalty_bps",
    "objective_bps",

    "crossing_rate",
    "mean_delay_seconds",
)

# Baseline-minus-policy differences on the same day: positive means better.
PAIRED_METRICS = ("savings_dollars", "savings_bps", "objective_improvement_bps")

# The handful worth looking at first when a config changes.
KEY_METRICS = (
    "execution_cost_bps",
    "risk_penalty_bps",
    "objective_bps",
    "savings_bps",
    "objective_improvement_bps",
    "crossing_rate",
    "mean_delay_seconds",
)


# Price fills
# -----------

def price_fills(day, order_index, shares, seconds, internal):
    """Price logged fills and split their cost; returns a dict of arrays."""

    config = day.config

    side = day.side[order_index]
    type_index = day.type_index[order_index]
    arrival_seconds = day.arrival_seconds[order_index]
    arrival_midpoint = day.arrival_midpoints[order_index]

    midpoint = day.midpoint_at(seconds)
    external = ~internal

    # Internal matches pay the midpoint; only external fills incur frictions.
    spread_per_share = np.where(external, midpoint * config.full_spread_bps / 20_000, 0.0)

    impact_per_share = np.where(
        external,
        midpoint * config.impact_bps / 10_000
        * np.sqrt(shares / config.impact_reference_shares),
        0.0,
    )

    fee = np.where(external, shares * config.fee_per_share, 0.0)

    execution_price = midpoint + side * (spread_per_share + impact_per_share)
    delay_seconds = seconds - arrival_seconds

    # Charges already enter the execution price; do not add them twice.
    execution_cost = side * shares * (execution_price - arrival_midpoint) + fee

    # This assumed risk preference enters the objective, never actual savings.
    penalty = (
        shares * arrival_midpoint / 10_000 * (delay_seconds / 60)
        * np.asarray(config.delay_bps_per_minute)[type_index] * config.urgency_scale
        * (config.annual_volatility / config.reference_volatility) ** 2
    )

    return dict(
        order_id=order_index,
        type_index=type_index,
        side=side,
        shares=shares,

        arrival_seconds=arrival_seconds,
        execution_seconds=seconds,
        delay_seconds=delay_seconds,

        arrival_midpoint=arrival_midpoint,
        execution_midpoint=midpoint,
        execution_price=execution_price,
        internal=internal,

        execution_cost=execution_cost,
        spread_cost=shares * spread_per_share,
        fee_cost=fee,
        impact_cost=shares * impact_per_share,
        price_move_cost=side * shares * (midpoint - arrival_midpoint),
        risk_penalty=penalty,
    )


def fills_frame(fills):
    """Fill records as a DataFrame, for inspecting a single day."""

    frame = pd.DataFrame(fills)
    frame.insert(1, "trader_type", np.asarray(TRADER_TYPES)[frame.pop("type_index")])

    return frame


# Summarize one day
# -----------------

def summarize_fills(day, fills):
    """Daily metrics for every group in GROUPS; each value is a length-4 array.

    Each trader type uses its own arrival notional and volume as denominators.
    """

    def by_group(values, groups):
        per_type = np.bincount(groups, weights=values, minlength=3).astype(float)
        return np.concatenate(([per_type.sum()], per_type))

    order_groups, fill_groups = day.type_index, fills["type_index"]

    order_count = by_group(np.ones(day.order_count), order_groups)
    total_shares = by_group(day.shares, order_groups)
    notional = by_group(day.shares * day.arrival_midpoints, order_groups)

    sums = {
        name: by_group(fills[name], fill_groups)
        for name in (
            "execution_cost", "spread_cost", "fee_cost",
            "impact_cost", "price_move_cost", "risk_penalty",
        )
    }

    internal_shares = by_group(np.where(fills["internal"], fills["shares"], 0), fill_groups)
    share_delay = by_group(fills["shares"] * fills["delay_seconds"], fill_groups)

    # Empty groups return zero ratios by convention.
    def ratio(numerator, denominator, scale=1.0):
        return np.divide(
            scale * numerator, denominator,
            out=np.zeros_like(numerator), where=denominator > 0,
        )

    cost, risk = sums["execution_cost"], sums["risk_penalty"]

    return {
        "order_count": order_count,
        "total_shares": total_shares,
        "arrival_notional_dollars": notional,

        "execution_cost_dollars": cost,
        "spread_cost_dollars": sums["spread_cost"],
        "fee_cost_dollars": sums["fee_cost"],
        "impact_cost_dollars": sums["impact_cost"],
        "price_move_cost_dollars": sums["price_move_cost"],

        "risk_penalty_dollars": risk,
        "objective_dollars": cost + risk,

        "execution_cost_bps": ratio(cost, notional, 10_000),
        "risk_penalty_bps": ratio(risk, notional, 10_000),
        "objective_bps": ratio(cost + risk, notional, 10_000),

        # One matched share produces TWO internal order legs.
        "crossing_rate": ratio(internal_shares, total_shares),
        "mean_delay_seconds": ratio(share_delay, total_shares),
    }


def group_table(summary):
    """A day summary as {group: {metric: float}}."""

    return {
        group: {name: float(values[g]) for name, values in summary.items()}
        for g, group in enumerate(GROUPS)
    }
