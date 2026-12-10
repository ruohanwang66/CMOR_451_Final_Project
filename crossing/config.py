"""Scenario inputs: market and order-flow assumptions, and holding-time policies.

Nothing in this module draws random numbers or runs a simulation.
All times are seconds after the market opens.
"""

from dataclasses import dataclass, fields, replace
from itertools import product
import math
from typing import Tuple


# Shared constants
# ----------------

TRADER_TYPES = ("short", "medium", "long")
GROUPS = ("all",) + TRADER_TYPES  # Row labels for aggregate + per-type metrics.

FIXED_REFERENCE_HOLDS = (30, 120, 300)

DEFAULT_LEVELS = {
    "arrival_rate_per_hour": (120.0, 240.0, 480.0),
    "annual_volatility": (0.15, 0.25, 0.40),
    "buy_probability": (0.50, 0.65),
    "urgency_scale": (0.0, 1.0, 2.0),
}


# Configuration and policy records
# --------------------------------

@dataclass(frozen=True)
class Config:
    """Synthetic assumptions; change these inputs to describe a scenario."""

    # Market: prices are dollars per share; volatility is annualized.
    day_seconds: float = 23_400.0
    start_price: float = 100.0
    annual_volatility: float = 0.25
    trading_days_per_year: int = 252
    price_step_seconds: float = 1.0

    # Order flow: arrival rate is the total across all pods, not per pod.
    arrival_rate_per_hour: float = 240.0
    buy_probability: float = 0.50
    mean_order_shares: float = 1_000.0
    size_log_sigma: float = 0.65
    # Assumed shares of order arrivals, not shares of pods or invested capital.
    # Short-horizon pods submit orders much more often than long-horizon pods.
    trader_probabilities: Tuple[float, float, float] = (0.70, 0.25, 0.05)
    pods_per_type: int = 2

    # External charges: 1 basis point (bp) = 0.0001 of notional.
    full_spread_bps: float = 4.0
    fee_per_share: float = 0.003
    impact_bps: float = 1.5
    impact_reference_shares: float = 1_000.0

    # This explicit urgency preference is separate from actual execution cost.
    delay_bps_per_minute: Tuple[float, float, float] = (1.5, 0.3, 0.06)
    urgency_scale: float = 1.0
    reference_volatility: float = 0.25

    def with_factors(self, **factors):
        """Copy with some fields replaced, e.g. config.with_factors(urgency_scale=2)."""

        unknown = set(factors) - {f.name for f in fields(self)}

        if unknown:
            raise ValueError(f"Unknown Config fields: {sorted(unknown)}")

        config = replace(self, **factors)
        validate_config(config)

        return config


@dataclass(frozen=True)
class Policy:
    name: str
    holding_seconds: Tuple[float, float, float]  # Short, medium, long.
    crossing_enabled: bool = True

    @property
    def is_uniform(self):
        return len(set(self.holding_seconds)) == 1


# The paired benchmark: every order executes externally on arrival.
IMMEDIATE = Policy("immediate_external", (0, 0, 0), False)


# Preset policies
# ---------------

def uniform_policy(hold):
    return Policy(f"uniform_{hold:g}s", (hold, hold, hold))


def specific_policy(short, medium, long):
    return Policy(f"specific_s{short:g}_m{medium:g}_l{long:g}", (short, medium, long))


def candidate_policies():
    """A finite, declared comparison set; no formal optimization algorithm."""

    policies = [IMMEDIATE]
    seen = {(0, 0, 0)}

    for hold in (5, 15, 30, 60, 120, 300):
        policies.append(uniform_policy(hold))
        seen.add((hold, hold, hold))

    for holds in product((0, 15, 30), (0, 60, 120), (0, 120, 300)):
        if holds not in seen:
            policies.append(specific_policy(*holds))
            seen.add(holds)

    return tuple(policies)


def sweep_policies():
    """A small default set for config sweeps: benchmark, two uniforms, reference."""

    return (
        IMMEDIATE,
        uniform_policy(30),
        uniform_policy(120),
        specific_policy(*FIXED_REFERENCE_HOLDS),
    )


def policy_by_name(name):
    """Look up a preset by name, or parse 'S,M,L' holding seconds."""

    for policy in candidate_policies():
        if policy.name == name:
            return policy

    try:
        holds = tuple(float(x) for x in name.split(","))
    except ValueError:
        holds = ()

    if len(holds) != 3:
        raise ValueError(f"Unknown policy {name!r}; use a preset name or 'S,M,L' holds")

    return specific_policy(*holds)


# Validation
# ----------

def validate_config(config):
    """Reject invalid units/ranges before generating or executing a day."""

    positive = (
        "day_seconds", "start_price", "price_step_seconds",
        "mean_order_shares", "impact_reference_shares", "reference_volatility",
    )

    nonnegative = (
        "annual_volatility", "arrival_rate_per_hour", "size_log_sigma",
        "full_spread_bps", "fee_per_share", "impact_bps", "urgency_scale",
    )

    for name in positive + nonnegative:
        value = getattr(config, name)

        if not math.isfinite(value) or value < 0 or (name in positive and value == 0):
            raise ValueError(f"Invalid {name}: {value}")

    for name in ("pods_per_type", "trading_days_per_year"):
        value = getattr(config, name)

        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if not math.isfinite(config.buy_probability) or not 0 <= config.buy_probability <= 1:
        raise ValueError("buy_probability must be between 0 and 1")

    for values in (config.trader_probabilities, config.delay_bps_per_minute):
        if len(values) != 3 or any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("Type-specific inputs require three finite nonnegative values")

    if not math.isclose(sum(config.trader_probabilities), 1.0, abs_tol=1e-10):
        raise ValueError("trader_probabilities must sum to 1")


def validate_policy(policy):
    if not policy.name or len(policy.holding_seconds) != 3:
        raise ValueError("A named policy needs three holding times")

    if any(not math.isfinite(x) or x < 0 for x in policy.holding_seconds):
        raise ValueError("Holding times must be finite and nonnegative")

    if not isinstance(policy.crossing_enabled, bool):
        raise ValueError("crossing_enabled must be a boolean")

    if not policy.crossing_enabled and any(policy.holding_seconds):
        raise ValueError("Immediate external execution must have zero holding times")


def validate_policies(policies):
    policies = tuple(policies)

    for policy in policies:
        validate_policy(policy)

    if len({p.name for p in policies}) != len(policies):
        raise ValueError("Policy names must be unique")

    return policies
