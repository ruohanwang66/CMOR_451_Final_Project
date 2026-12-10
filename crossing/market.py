"""Generate one random trading day: order flow plus an exogenous price path.

All randomness in the project lives here. A TradingDay stores its orders as
NumPy columns so the desk and the metrics can work on whole arrays.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from .config import TRADER_TYPES, validate_config


# Data records
# ------------

@dataclass(frozen=True)
class Order:
    """One order, for inspection; the simulation itself uses TradingDay columns."""

    order_id: int
    pod_id: int
    trader_type: str
    side: int  # +1 buys; -1 sells.
    shares: int
    arrival_seconds: float


@dataclass(frozen=True)
class TradingDay:
    config: object

    # One entry per order, sorted by arrival; the position is the order id.
    arrival_seconds: np.ndarray
    type_index: np.ndarray  # 0 short, 1 medium, 2 long.
    pod_id: np.ndarray
    side: np.ndarray
    shares: np.ndarray

    # Midpoint grid from the open through the close.
    price_times: np.ndarray
    midpoints: np.ndarray

    # Derived once, because every fill and every summary needs it.
    arrival_midpoints: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "arrival_midpoints", self.midpoint_at(self.arrival_seconds))

        for name in (
            "arrival_seconds", "type_index", "pod_id", "side", "shares",
            "price_times", "midpoints", "arrival_midpoints",
        ):
            getattr(self, name).flags.writeable = False

    @property
    def order_count(self):
        return len(self.arrival_seconds)

    def midpoint_at(self, seconds):
        """Linear interpolation of the midpoint path; accepts scalars or arrays."""

        return np.interp(seconds, self.price_times, self.midpoints)

    @property
    def orders(self):
        return tuple(
            Order(
                i,
                int(self.pod_id[i]),
                TRADER_TYPES[int(self.type_index[i])],
                int(self.side[i]),
                int(self.shares[i]),
                float(self.arrival_seconds[i]),
            )
            for i in range(self.order_count)
        )


# Seeds
# -----

def day_seed(seed, phase, replication):
    """Seed for one replication day; phases separate pilot/selection/validation.

    Scenario is omitted intentionally: overlapping (phase, replication) pairs
    share random streams across scenarios, i.e. common random numbers.
    """

    return int(
        np.random.SeedSequence([seed, phase, replication])
        .generate_state(1, dtype=np.uint64)[0]
    )


# Generate one trading day
# ------------------------

def generate_day(config, seed):
    """Six rng corresponding to order arrival, type, pod, side, size, and stock prices."""

    validate_config(config)

    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]

    orders = generate_orders(config, *streams[:5])
    times, prices = generate_price_path(config, streams[5])

    return TradingDay(config, *orders, times, prices)


def generate_orders(config, arrival_rng, type_rng, pod_rng, side_rng, size_rng):
    """Generate Poisson arrivals, independent directions, and lognormal sizes."""

    expected_orders = config.arrival_rate_per_hour * config.day_seconds / 3600
    count = int(arrival_rng.poisson(expected_orders))

    # A Poisson count plus sorted uniform times is a homogeneous Poisson process.
    arrivals = np.sort(arrival_rng.uniform(0, config.day_seconds, count))

    # Each type's expected rate is the total arrival rate times its probability.
    types = type_rng.choice(3, size=count, p=config.trader_probabilities)
    pods = types * config.pods_per_type + pod_rng.integers(config.pods_per_type, size=count)
    sides = np.where(side_rng.random(count) < config.buy_probability, 1, -1)

    # Parameterize the lognormal by its arithmetic mean, before share rounding.
    log_mean = math.log(config.mean_order_shares) - config.size_log_sigma ** 2 / 2
    raw_sizes = size_rng.lognormal(log_mean, config.size_log_sigma, count)

    if np.any(~np.isfinite(raw_sizes)) or np.any(raw_sizes >= np.iinfo(np.int64).max):
        raise ValueError("Generated order sizes overflow; reduce the size parameters")

    sizes = np.maximum(1, np.rint(raw_sizes).astype(np.int64))

    return arrivals, types.astype(np.int64), pods.astype(np.int64), sides, sizes


def generate_price_path(config, rng):
    """Generate an exogenous zero-drift geometric Brownian midpoint path."""

    times = np.append(
        np.arange(0, config.day_seconds, config.price_step_seconds),
        config.day_seconds,
    )

    dt = np.diff(times)

    variance_per_second = (
        config.annual_volatility ** 2
        / (config.trading_days_per_year * config.day_seconds)
    )

    shocks = rng.standard_normal(len(dt))

    # The -variance/2 term makes expected PRICE growth zero, not log-price growth.
    changes = -0.5 * variance_per_second * dt + np.sqrt(variance_per_second * dt) * shocks
    prices = config.start_price * np.exp(np.append(0.0, np.cumsum(changes)))

    if np.any(~np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Generated prices are not finite and positive")

    return times, prices


# Validate a supplied day
# -----------------------

def validate_day(day):
    """Protect simulate_day() when a caller supplies a hand-constructed day."""

    validate_config(day.config)

    times, prices = day.price_times, day.midpoints

    if times.ndim != 1 or prices.ndim != 1 or len(times) != len(prices) or len(times) < 2:
        raise ValueError("Price times and midpoints must be equal-length vectors")

    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Price times must be finite and strictly increasing")

    if times[0] != 0 or times[-1] != day.config.day_seconds:
        raise ValueError("The price grid must span the open through the close")

    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Midpoints must be finite and positive")

    columns = (day.arrival_seconds, day.type_index, day.pod_id, day.side, day.shares)

    if any(c.ndim != 1 or len(c) != day.order_count for c in columns):
        raise ValueError("Order columns must be equal-length vectors")

    arrivals = day.arrival_seconds

    if (
        not np.all(np.isfinite(arrivals))
        or np.any(arrivals < 0)
        or np.any(arrivals > day.config.day_seconds)
    ):
        raise ValueError("Orders must arrive between the open and close")

    if np.any(np.diff(arrivals) < 0):
        raise ValueError("Orders must be sorted by arrival time")

    if not np.all(np.isin(day.type_index, (0, 1, 2))) or not np.all(np.isin(day.side, (-1, 1))):
        raise ValueError("Each order needs a valid trader type and side")

    if not np.issubdtype(day.shares.dtype, np.integer) or np.any(day.shares <= 0):
        raise ValueError("Order shares must be positive integers")
