"""Sweep Config factors and save daily rows, a summary, and plots.

Examples:
    python -m analysis.run_sweep --factor arrival_rate_per_hour=120,240,480 --out results/arrival

    python -m analysis.run_sweep \\
        --factor annual_volatility=0.15,0.25,0.40 --factor urgency_scale=0,1,2 \\
        --policy immediate_external --policy uniform_60s --policy 30,120,300 \\
        --set buy_probability=0.65 --days 200 --out results/vol_urgency

Factor and --set values are typed from Config's defaults; separate the three
entries of a tuple field with ':' (e.g. trader_probabilities=0.5:0.3:0.2).
"""

import argparse
from dataclasses import asdict, fields
import sys
import time

from crossing import (
    Config, KEY_METRICS, policy_by_name, save_results, summarize_sweep,
    sweep, sweep_policies, wide,
)


FIELD_TYPES = {f.name: type(getattr(Config(), f.name)) for f in fields(Config)}


def parse_value(name, text):
    if name not in FIELD_TYPES:
        raise SystemExit(f"Unknown Config field {name!r}; choose from {sorted(FIELD_TYPES)}")

    kind = FIELD_TYPES[name]

    if kind is tuple:
        return tuple(float(x) for x in text.split(":"))

    return kind(float(text)) if kind is int else kind(text)


def parse_assignment(item, many):
    name, _, values = item.partition("=")

    if not values:
        raise SystemExit(f"Expected name=value, got {item!r}")

    parsed = [parse_value(name, v) for v in values.split(",")]

    return name, (parsed if many else parsed[0])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )

    parser.add_argument("--factor", action="append", default=[],
                        help="Config field and levels to sweep: name=v1,v2,... (repeatable)")
    parser.add_argument("--set", action="append", default=[], dest="settings",
                        help="Override a base Config field: name=value (repeatable)")
    parser.add_argument("--policy", action="append",
                        help="Preset name or 'S,M,L' holds (repeatable); default: sweep_policies()")
    parser.add_argument("--days", type=int, default=100, help="Independent days per scenario")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=None, help="Processes; default all cores")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    factors = dict(parse_assignment(item, many=True) for item in args.factor)
    settings = dict(parse_assignment(item, many=False) for item in args.settings)
    base_config = Config().with_factors(**settings)

    policies = (
        sweep_policies() if args.policy is None
        else tuple(policy_by_name(name) for name in args.policy)
    )

    scenario_count = 1

    for values in factors.values():
        scenario_count *= len(values)

    print(
        f"{scenario_count} scenarios x {args.days} days x {len(policies)} policies",
        file=sys.stderr,
    )

    start = time.time()
    daily = sweep(
        factors, base_config, policies, args.days, args.seed, workers=args.workers,
    )
    summary = summarize_sweep(daily)

    design = dict(
        factors={k: [str(v) if isinstance(v, tuple) else v for v in vs] for k, vs in factors.items()},
        base_config=asdict(base_config),
        policies=[asdict(p) for p in policies],
        days=args.days,
        seed=args.seed,
        runtime_seconds=round(time.time() - start, 1),
    )

    for path in save_results(dict(daily=daily, summary=summary, design=design), args.out):
        print(f"Wrote {path}", file=sys.stderr)

    # Print the aggregate rows: mean (± 95% half-width) per scenario and policy.
    overall = summary[summary["trader_type"] == "all"]
    by = list(factors) + ["policy"]
    means = wide(overall, by, KEY_METRICS)
    widths = wide(overall, by, KEY_METRICS, stat="half_width")

    table = means.round(3).astype(str) + " ± " + widths.round(3).astype(str)

    print(table.to_string())

    if not args.no_plot and len(factors) == 1:
        from analysis.plots import plot_sweep

        (name,) = factors

        if FIELD_TYPES[name] is not tuple:
            path = f"{args.out}/plot_{name}_all.png"
            plot_sweep(summary, name, path=path)
            print(f"Wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
