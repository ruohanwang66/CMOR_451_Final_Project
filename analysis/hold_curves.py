"""Objective vs holding time, one trader type at a time, plus uniform holds past 300 s.

Varies one type's hold while the other two stay at the reference (30, 120, 300),
at each urgency level, on the same days (common random numbers).

Usage:
    python -m analysis.hold_curves --out results/hold_curves
"""

import argparse
import sys

from crossing import (
    IMMEDIATE, TRADER_TYPES, save_results, specific_policy,
    summarize_sweep, sweep, uniform_policy,
)
from crossing.config import FIXED_REFERENCE_HOLDS


ONE_TYPE_HOLDS = (0, 15, 30, 60, 120, 180, 300, 450, 600)
UNIFORM_HOLDS = (0, 30, 60, 120, 300, 600, 900, 1800)


def curve_policies():
    """Policies for the curves, and a table mapping each to (curve, varied type, hold)."""

    policies, labels = {IMMEDIATE.name: IMMEDIATE}, []

    for index, trader_type in enumerate(TRADER_TYPES):
        for hold in ONE_TYPE_HOLDS:
            holds = list(FIXED_REFERENCE_HOLDS)
            holds[index] = hold
            policy = specific_policy(*holds)

            policies.setdefault(policy.name, policy)
            labels.append(dict(curve=f"vary_{trader_type}", varied_type=trader_type,
                               hold_seconds=hold, policy=policy.name))

    for hold in UNIFORM_HOLDS:
        policy = uniform_policy(hold) if hold else IMMEDIATE
        policies.setdefault(policy.name, policy)
        labels.append(dict(curve="uniform", varied_type="all", hold_seconds=hold, policy=policy.name))

    return tuple(policies.values()), labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--days", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)

    import pandas as pd

    policies, labels = curve_policies()
    print(f"{len(policies)} policies x 3 urgency levels x {args.days} days", file=sys.stderr)

    # Phase 3 keeps these days separate from the study's pilot/selection/validation days.
    daily = sweep({"urgency_scale": [0.0, 1.0, 2.0]}, policies=policies, days=args.days,
                  seed=args.seed, phase=3, workers=args.workers)
    summary = summarize_sweep(daily)
    curves = pd.DataFrame(labels).merge(summary, on="policy")

    save_results(dict(summary=summary, curves=curves), args.out)
    print(f"Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
