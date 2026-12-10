"""Execute one holding-time policy on an already-generated trading day.

This is the discrete-event simulation. There are NO random draws here, so
every policy evaluated on the same TradingDay sees identical inputs.
"""

from dataclasses import dataclass, field
import heapq
from typing import Optional

import numpy as np
import pandas as pd

from .config import GROUPS, validate_policy
from .market import validate_day
from .metrics import fills_frame, group_table, price_fills, summarize_fills


ARRIVAL, DEADLINE, MARKET_CLOSE = 0, 1, 2  # Priority when timestamps are equal.


# Records
# -------

@dataclass
class DeskState:
    """The only mutable state while a policy executes a trading day.

    Order attributes are plain lists: scalar access in the event loop is much
    faster on lists than on NumPy arrays.
    """

    side: list
    pod_id: list
    remaining_shares: list

    # Order index -> pod id. Python dictionaries keep insertion order (FIFO).
    buys: dict = field(default_factory=dict)
    sells: dict = field(default_factory=dict)

    # The fill log: just who, how many, when, and where. Pricing happens later.
    fill_order: list = field(default_factory=list)
    fill_shares: list = field(default_factory=list)
    fill_seconds: list = field(default_factory=list)
    fill_internal: list = field(default_factory=list)

    def queue_for(self, side):
        return self.buys if side == 1 else self.sells

    def record(self, order_index, shares, seconds, internal):
        self.fill_order.append(order_index)
        self.fill_shares.append(shares)
        self.fill_seconds.append(seconds)
        self.fill_internal.append(internal)

        self.remaining_shares[order_index] -= shares

    def fill_log(self):
        return (
            np.asarray(self.fill_order, dtype=np.int64),
            np.asarray(self.fill_shares, dtype=np.int64),
            np.asarray(self.fill_seconds, dtype=float),
            np.asarray(self.fill_internal, dtype=bool),
        )


@dataclass(frozen=True)
class DayResult:
    policy: object
    summary: dict  # Metric name -> length-4 array, rows in GROUPS order.
    fills: Optional[pd.DataFrame] = None

    @property
    def metrics(self):
        return group_table(self.summary)["all"]

    @property
    def by_type(self):
        table = group_table(self.summary)
        return {name: table[name] for name in GROUPS[1:]}


# Main entry point: one policy on one day
# ---------------------------------------

def simulate_day(day, policy, keep_fills=False, validate=True):
    """Run the DES on an already-generated day; return a DayResult.

    Pass validate=False when the same day and policy were already checked,
    e.g. inside a sweep that evaluates many policies on one day.
    """

    if validate:
        validate_policy(policy)
        validate_day(day)

    if policy.crossing_enabled:
        log = run_desk(day, policy)
    else:
        log = immediate_fill_log(day)

    fills = price_fills(day, *log)
    summary = summarize_fills(day, fills)

    return DayResult(policy, summary, fills_frame(fills) if keep_fills else None)


def immediate_fill_log(day):
    """Crossing disabled: every order executes externally on arrival."""

    return (
        np.arange(day.order_count),
        np.asarray(day.shares),
        np.asarray(day.arrival_seconds),
        np.zeros(day.order_count, dtype=bool),
    )


# Event loop
# ----------

def run_desk(day, policy):
    """Process arrivals, deadlines, and the close; return the fill log."""

    close = float(day.config.day_seconds)
    holds = np.asarray(policy.holding_seconds, dtype=float)[day.type_index].tolist()

    state = DeskState(day.side.tolist(), day.pod_id.tolist(), day.shares.tolist())
    events = generate_events(day.arrival_seconds.tolist(), holds, close)

    while events:
        seconds, event_type, order_index = heapq.heappop(events)

        if event_type == MARKET_CLOSE:
            for queue in (state.buys, state.sells):
                for index in list(queue):
                    execute_remainder(state, index, seconds)

        elif event_type == DEADLINE:
            execute_remainder(state, order_index, seconds)

        else:
            match_order(state, order_index, seconds)

            if state.remaining_shares[order_index] > 0:
                if holds[order_index] == 0 or seconds == close:
                    # Zero-hold remainders leave NOW, even if another arrival ties.
                    execute_remainder(state, order_index, seconds)

                else:
                    queue = state.queue_for(state.side[order_index])
                    queue[order_index] = state.pod_id[order_index]
                    # Do not create a new deadline after a partial match.

    if any(state.remaining_shares):
        raise AssertionError("Some submitted shares were not executed by the close")

    return state.fill_log()


def generate_events(arrivals, holds, close):
    """Create arrivals, ORIGINAL deadlines, and a final market-close event."""

    events = []

    for index, (arrival, hold) in enumerate(zip(arrivals, holds)):
        events.append((arrival, ARRIVAL, index))

        if hold > 0:
            events.append((min(arrival + hold, close), DEADLINE, index))

    events.append((close, MARKET_CLOSE, -1))
    heapq.heapify(events)

    return events


def match_order(state, incoming, seconds):
    """Cross against FIFO opposing orders, skipping orders from the same pod."""

    pod = state.pod_id[incoming]
    remaining = state.remaining_shares
    opposing_queue = state.queue_for(-state.side[incoming])

    for waiting, waiting_pod in list(opposing_queue.items()):
        if waiting_pod == pod:
            continue

        shares = min(remaining[incoming], remaining[waiting])

        # One matched share produces TWO order-leg fills in the accounting.
        state.record(waiting, shares, seconds, internal=True)
        state.record(incoming, shares, seconds, internal=True)

        if remaining[waiting] == 0:
            del opposing_queue[waiting]

        if remaining[incoming] == 0:
            break


def execute_remainder(state, order_index, seconds):
    """Send an unfilled remainder externally; ignore already-filled deadlines."""

    shares = state.remaining_shares[order_index]

    if shares > 0:
        state.record(order_index, shares, seconds, internal=False)

    state.queue_for(state.side[order_index]).pop(order_index, None)
