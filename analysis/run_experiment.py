"""Run the pilot -> selection -> validation study and save its tables.

Examples:
    python -m analysis.run_experiment --out results/experiment
    python -m analysis.run_experiment --quick --out results/experiment_quick
"""

import argparse
import sys
import time

from crossing import DEFAULT_LEVELS, run_experiment, save_results, wide


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=None, help="Processes; default all cores")
    parser.add_argument("--quick", action="store_true",
                        help="Two scenarios and small day budgets, to check the pipeline")
    args = parser.parse_args(argv)

    options = dict(seed=args.seed, workers=args.workers)

    if args.quick:
        options.update(
            levels={**{k: v[:1] for k, v in DEFAULT_LEVELS.items()}, "urgency_scale": (0.0, 1.0)},
            pilot_days=5,
            selection_minimum=10,
            validation_minimum=10,
            maximum_days=20,
        )

    start = time.time()
    study = run_experiment(**options)
    study["design"]["runtime_seconds"] = round(time.time() - start, 1)

    for path in save_results(study, args.out):
        print(f"Wrote {path}", file=sys.stderr)

    # Validation results: savings and objective improvement vs immediate.
    factors = list(study["design"]["levels"])
    validation = study["validation_summary"]
    table = wide(
        validation,
        ["scenario_id"] + factors + ["policy"],
        ("savings_bps", "objective_improvement_bps", "crossing_rate", "mean_delay_seconds"),
    )

    print(study["scenarios"][["scenario_id"] + factors + ["selected_policy", "uniform_policy"]].to_string(index=False))
    print()
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
