# Central crossing desk simulation

This guide explains the design and use of the [crossing/](crossing/) package and the [analysis/](analysis/) scripts built on it.

Most analysis starts with a **sweep**: change one or more `Config` inputs, run a few policies on many independent days, and compare the outputs.

```bash
python -m analysis.run_sweep --factor arrival_rate_per_hour=120,240,480 --days 100 --out results/arrival
```

This writes daily rows, a summary with confidence intervals, and a plot to `results/arrival/`.

## 1. Simulation overview

We simulate **one trading day at a multi-strategy hedge fund trading one stock through a central crossing desk**.

The fund has several trading teams, called **pods**. Each pod submits buy or sell orders. Pods belong to short-, medium-, or long-horizon trader types. By default, there are two pods of each type, giving six pods in total.

The desk can match a buy with a sell from a different pod. Both orders execute internally at the current market midpoint. Shares that cannot be matched immediately may wait for another order. Any remainder executes externally when its maximum holding time expires or the market closes.

Waiting creates a trade-off: it provides more opportunities to avoid external charges, but delays execution and exposes the order to uncertain price movements. The code measures execution costs, crossing rates, and delays. It also calculates a separate urgency penalty to express different preferences for timely execution.

The default setting is a 6.5-hour session, a stock starting at $100, and random order arrivals averaging 240 orders per hour across all pods. Prices, order times, sizes, and directions are synthetic. The trader types differ through their allowed holding times and urgency rates; the code does not simulate their investment signals or profitability.

These are modeling assumptions, not estimates from a real fund. The model covers one stock with independent order-flow components and exogenous prices. It does not include alpha decay, adverse selection, correlated pod strategies, capital constraints, or permanent price impact.

## 2. Layout and setup

Requires Python 3.9 or newer and the packages in [requirements.txt](requirements.txt) (NumPy, SciPy, pandas, Matplotlib). Run commands from the repository root.

| Module | Role |
|---|---|
| [crossing/config.py](crossing/config.py) | `Config`, `Policy`, preset policies, input validation |
| [crossing/market.py](crossing/market.py) | Random day generation; the only source of randomness |
| [crossing/desk.py](crossing/desk.py) | Discrete-event execution of one policy on one day |
| [crossing/metrics.py](crossing/metrics.py) | Fill pricing and daily summaries, vectorized |
| [crossing/stats.py](crossing/stats.py) | Confidence intervals and sample-size planning |
| [crossing/sweep.py](crossing/sweep.py) | Scenarios × days × policies, across worker processes |
| [crossing/experiment.py](crossing/experiment.py) | Pilot → selection → validation policy study |
| [crossing/results.py](crossing/results.py) | Save and load result tables |
| [analysis/run_sweep.py](analysis/run_sweep.py) | Command-line sweep |
| [analysis/run_experiment.py](analysis/run_experiment.py) | Command-line policy study |
| [analysis/plots.py](analysis/plots.py) | Metric-vs-factor plots with confidence bands |
| [analysis/report.py](analysis/report.py) | Report, tables, and figures from a study's results |
| [tests/test_crossing.py](tests/test_crossing.py) | Checks, including golden values from the original single-file version |

Run the checks with `python -m tests.test_crossing` (or `pytest`). Nothing runs, prints, or writes files when the package is imported.

Compared with the original single-file `simulation.py`, results are identical up to floating-point rounding. One policy-day runs about 25× faster on one core, and sweeps use all cores.

## 3. Running analyses

### 3.1 Sweep config factors from the command line

```bash
# One factor, default policies, 100 days per level.
python -m analysis.run_sweep --factor arrival_rate_per_hour=120,240,480 --out results/arrival

# Two factors (full factorial), chosen policies, a changed base input.
python -m analysis.run_sweep \
    --factor annual_volatility=0.15,0.25,0.40 --factor urgency_scale=0,1,2 \
    --policy immediate_external --policy uniform_60s --policy 30,120,300 \
    --set buy_probability=0.65 --days 200 --out results/vol_urgency

# Plot one factor while holding the other fixed.
python -m analysis.plots results/vol_urgency --x annual_volatility --where urgency_scale=1
```

| Option | Meaning |
|---|---|
| `--factor name=v1,v2,...` | A `Config` field and the levels to sweep. Repeat for a full factorial grid. Tuple fields separate their three entries with `:`, e.g. `trader_probabilities=0.5:0.3:0.2,0.7:0.25:0.05`. |
| `--set name=value` | Override a base `Config` field for every scenario. |
| `--policy` | A preset name from `candidate_policies()` or `S,M,L` holding seconds. Repeatable. Default: immediate, `uniform_30s`, `uniform_120s`, and `(30, 120, 300)`. |
| `--days` | Independent days per scenario (default 100). |
| `--seed` | Master seed (default 20261201). |
| `--workers` | Processes (default: all cores; `1` runs serially). |
| `--out` | Output folder. |
| `--no-plot` | Skip the automatic plot for single-factor sweeps. |

`plots.py` options: `--x` (factor on the horizontal axis), `--metric` (repeatable), `--trader-type` (`all`, `short`, `medium`, `long`), and `--where name=value` to hold other swept factors fixed.

### 3.2 Sweep from Python

```python
from crossing import Config, KEY_METRICS, specific_policy, summarize_sweep, sweep, uniform_policy, IMMEDIATE, wide

daily = sweep(
    {"arrival_rate_per_hour": [120, 240, 480], "urgency_scale": [0, 1, 2]},
    base_config=Config(annual_volatility=0.40),
    policies=[IMMEDIATE, uniform_policy(60), specific_policy(30, 120, 300)],
    days=100,
)

summary = summarize_sweep(daily)  # Long table: one row per scenario/policy/type/metric.

overall = summary[summary["trader_type"] == "all"]
print(wide(overall, ["arrival_rate_per_hour", "urgency_scale", "policy"], KEY_METRICS))
```

`sweep()` always computes the immediate benchmark, so paired savings are available for every policy, and adds it to the output if it is not listed. Factor levels form a full factorial grid; any `Config` field can be a factor.

### 3.3 Inspect one day

```python
from crossing import run_simulation

result = run_simulation(holding_seconds=(30, 120, 300), seed=42)

result.metrics                # Aggregate measurements.
result.by_type["short"]       # Short-horizon measurements.
result.fills                  # One row per fill (DataFrame).

benchmark = run_simulation(seed=42, immediate_external=True)
```

| `run_simulation()` argument | Default | Description |
|---|---|---|
| `config` | `None` | Supply a `Config` object. If omitted, the defaults below are used. |
| `holding_seconds` | `(30, 120, 300)` | Maximum holds for short / medium / long orders, in seconds. |
| `seed` | `20261201` | Seed for reproducible random inputs. The same configuration and seed regenerate the same day. |
| `immediate_external` | `False` | Set to `True` to disable crossing and execute every order externally on arrival. This overrides the holding-time argument. |
| `keep_fills` | `True` | Whether the fill DataFrame is built. Aggregate calculations are unchanged. |

For a uniform policy, pass the same hold three times, such as `(60, 60, 60)`. A zero hold allows an arrival to match an existing queue, then executes its remainder immediately. This differs from disabling crossing.

To evaluate several policies on the same day, generate it once: `day = generate_day(config, seed)`, then `simulate_day(day, policy)` for each policy. `Policy` contains a `name`, three `holding_seconds`, and a Boolean `crossing_enabled` flag; names must be unique within a comparison.

### 3.4 Run the policy-selection study

```bash
python -m analysis.run_experiment --quick --out results/experiment_quick   # Pipeline check.
python -m analysis.run_experiment --out results/experiment                  # Full 54-scenario study.
python -m analysis.report results/experiment                               # Tables, figures, report.md.
```

`analysis.report` writes `results/experiment/report/`: a `report.md` with headline numbers, achieved precision, selected policies and holds, fresh-day validation with paired contrasts against the best uniform and fixed reference policies, factor main effects and adjacent-level paired contrasts (for the fixed reference and for the selected policy), two-way tables, and trader-type breakdowns. Every table is also saved as a CSV at full precision, alongside the figures.

Or from Python: `study = run_experiment(seed=42)`, then `save_results(study, "results/experiment")`.

| `run_experiment()` argument | Default | Meaning |
|---|---|---|
| `base_config` | `None` | Supply a `Config` object with the base assumptions. If omitted, use the defaults. |
| `levels` | `DEFAULT_LEVELS` | Factor levels to combine into scenarios; any `Config` fields. |
| `policies` | `candidate_policies()` | Preset policies to compare. Custom candidates must include the immediate benchmark and a crossing reference with holds `(30, 120, 300)`. |
| `pilot_days` | 10 | Independent pilot days used to estimate variability and plan later sample sizes. |
| `selection_minimum` | 40 | Minimum new days used to compare and select candidate policies. |
| `validation_minimum` | 60 | Minimum fresh days used to evaluate the selected policies. |
| `maximum_days` | 200 | Cap applied to each planned selection or validation sample. |
| `target_half_width_bps` | 0.15 | Target confidence-interval half-width for paired savings and objective improvements, in bps. |
| `confidence` | 0.95 | Confidence level for intervals and sample planning. |
| `seed` | `20261201` | Master seed for the experiment. |
| `workers` | `None` | Processes; all cores by default. |
| `progress` | `True` | Print one line per scenario. |

The default factor levels are:

| Factor | Values combined into scenarios |
|---|---|
| `arrival_rate_per_hour` | 120, 240, 480 |
| `annual_volatility` | 0.15, 0.25, 0.40 |
| `buy_probability` | 0.50, 0.65 |
| `urgency_scale` | 0, 1, 2 |

Every combination is included: `3 × 3 × 2 × 3 = 54` scenarios. Other inputs retain their base values.

## 4. Outputs and configuration

### 4.1 Result tables

A sweep's **daily** table has one row per scenario, day, policy, and trader type:

| Column | Meaning |
|---|---|
| `scenario_id`, factor columns | Which scenario the row belongs to. |
| `replication`, `day_seed` | The independent day. Equal replication numbers share random inputs across policies and scenarios. |
| `policy` | Policy name. |
| `trader_type` | `all`, `short`, `medium`, or `long`. Type rows use that type's own volume and notional. |
| metrics | Every daily measurement listed in section 5.5. |
| `savings_dollars`, `savings_bps` | Immediate-benchmark cost minus policy cost on the same day; positive is better. |
| `objective_improvement_bps` | The same paired difference for cost + urgency penalty. |

The **summary** table is long: the grouping columns, then `metric`, `n`, `mean`, `sd`, `ci_low`, `ci_high`, and `half_width` (Student-t interval across days). `wide()` pivots it to one column per metric. Results folders are ignored by git.

### 4.2 Configuration

`Config` stores assumptions about the market and orders. Times are seconds after the open, prices are dollars per share, and one basis point (bp or bps) is 1/10,000 of notional. Change a copy with `config.with_factors(name=value)`, which validates the result.

#### Market

| Variable | Default | Description |
|---|---:|---|
| `day_seconds` | 23,400 | Length of the simulated session: 6.5 hours. |
| `start_price` | 100 | Stock midpoint at the market open, in dollars per share. |
| `annual_volatility` | 0.25 | Annualized price volatility. Enter 25% as `0.25`, not `25`. |
| `trading_days_per_year` | 252 | Converts annual volatility to volatility over the simulated session. |
| `price_step_seconds` | 1 | Spacing of the generated price grid. Event-time midpoints are interpolated between grid points. |

The price grid supports midpoint lookup. It is separate from the event clock: the desk does not process its queues every second.

#### Order flow

| Variable | Default | Description |
|---|---:|---|
| `arrival_rate_per_hour` | 240 | Expected orders per hour across all pods combined. The realized count is random. |
| `buy_probability` | 0.50 | Probability of a buy. The remaining probability is assigned to sells. |
| `mean_order_shares` | 1,000 | Arithmetic mean of the lognormal size distribution before rounding. |
| `size_log_sigma` | 0.65 | Standard deviation of log order size; controls size dispersion. |
| `trader_probabilities` | (0.70, 0.25, 0.05) | Shares of arriving orders assigned to short-, medium-, and long-horizon traders, respectively. They must sum to 1. |
| `pods_per_type` | 2 | Number of distinct pods assigned to each trader type. |

Orders receive a trader type, then an equally likely pod within that type. Pod identifiers are distinct across types. Sizes are rounded to whole shares with a minimum of one, so their realized mean can differ from the specified pre-rounding mean.

`trader_probabilities` controls order-submission frequency, rather than the number of pods or their capital allocation. The default mix assumes short-horizon traders submit orders much more often: 70% of arrivals are short-horizon, 25% medium-horizon, and 5% long-horizon. This is an illustrative assumption that can be calibrated from order counts; it is not an estimate from real trading data.

For each type, its expected aggregate arrival rate is `arrival_rate_per_hour × trader_probabilities[type]`. These shares are split equally among that type's pods. The total arrival rate remains unchanged when only the type probabilities change. Orders use the same size distribution across types, so this parameter models frequency without separately modeling type-specific sizes or parent-order splitting.

#### External charges and urgency

| Variable | Default | Description |
|---|---:|---|
| `full_spread_bps` | 4 | Full bid–ask spread. An external fill pays half the spread. |
| `fee_per_share` | 0.003 | External fee in dollars per executed share. |
| `impact_bps` | 1.5 | Per-share market-impact surcharge, in bps, at the reference quantity. |
| `impact_reference_shares` | 1,000 | Reference quantity for scaling impact by the square root of fill size. |
| `delay_bps_per_minute` | (1.5, 0.3, 0.06) | Short / medium / long urgency rates per minute of delay at reference volatility. |
| `urgency_scale` | 1 | Multiplier on all three urgency rates; zero removes the penalty. |
| `reference_volatility` | 0.25 | Reference annual volatility for the volatility-scaled urgency penalty. |

The urgency penalty is an assumed preference, not a market fee or realized loss. For a fixed policy, changing urgency affects the objective but does not alter matching, actual execution costs, or delays.

## 5. Simulation algorithm

The implementation uses **discrete-event simulation**. It separates generating a random day from applying an execution policy to that day. This makes it possible to evaluate different policies on identical random inputs.

### 5.1 Generate a day ([crossing/market.py](crossing/market.py))

`run_simulation()` constructs the policy and calls `generate_day()`.

1. **Validate the configuration.** Check units, ranges, probabilities, and counts.
2. **Create six random streams.** Separate streams generate arrivals, trader types, pods, directions, sizes, and prices.
3. **Generate orders.** Draw a Poisson daily count, sort uniformly distributed arrival times, and assign order attributes.
4. **Generate the price path.** Draw a zero-drift geometric Brownian midpoint path on the configured grid.
5. **Package the day.** Store orders and the shared price path in a `TradingDay` object.

The helper functions are `validate_config()`, `generate_orders()`, and `generate_price_path()`. Orders are stored as NumPy columns on the `TradingDay` (`day.orders` rebuilds `Order` records for inspection), and arrival midpoints are interpolated once per day.

For session length `T` and aggregate arrival rate `lambda`:

```text
number of orders ~ Poisson(lambda × T / 3600)
arrival times, conditional on the count ~ sorted Uniform(0, T) draws
```

This produces a homogeneous Poisson arrival process. Order sizes use a lognormal distribution with log mean `log(mean_order_shares) - size_log_sigma² / 2`.

For annual volatility `sigma` and `D` trading days per year, prices use:

```text
v = sigma² / (D × T)
P(t + dt) = P(t) × exp(-0.5 × v × dt + sqrt(v × dt) × Z)
Z ~ Normal(0, 1)
```

The half-variance correction gives zero expected price growth at grid points. Linear interpolation supplies event-time midpoints. This is a numerical approximation; executions do not change the path, and queue decisions do not use future prices.

### 5.2 Build the events and initialize the desk ([crossing/desk.py](crossing/desk.py))

`simulate_day()` validates the day and policy (a sweep validates once and skips this), then calls `run_desk()`, which initializes empty buy and sell queues and sets every order's remaining shares to its submitted quantity. When crossing is disabled, the event loop is skipped: every order executes externally on arrival, which gives the same fills.

`generate_events()` builds a priority queue containing order arrivals, original holding deadlines, and the market close. Each deadline is:

```text
deadline = min(original arrival + trader-type holding time, market close)
```

The clock then jumps to the earliest event. At equal times, arrivals precede positive-hold deadlines, followed by the close. Simultaneous arrivals retain their input order.

### 5.3 Process each event

On an **arrival**:

1. If crossing is enabled, inspect opposing pending orders in FIFO order.
2. Skip orders from the same pod without changing their queue position.
3. Match the smaller of the two remaining quantities and record a fill for each order.
4. Continue until the incoming order is filled or compatible supply is exhausted.
5. Queue any remainder, unless its hold is zero, crossing is disabled, or the market is closing. In those cases, execute the remainder externally immediately.

On a **deadline**, execute the remaining quantity externally and remove the order from its queue. If it has already filled, the event does nothing. Partial fills never reset the original deadline.

At **market close**, execute all pending remainders externally. Check that every submitted share has executed.

The main helpers are `match_order()`, `execute_remainder()`, and `DeskState.record()`. The event loop only logs which order traded, how many shares, when, and whether internally; all pricing happens afterwards on whole arrays. No random draws occur inside `simulate_day()`. Each day starts empty and ends fully executed, so no steady-state warm-up is needed.

### 5.4 Price each fill and calculate costs ([crossing/metrics.py](crossing/metrics.py))

`price_fills()` prices the whole fill log at once. An internal fill executes at the current midpoint with zero modeled spread, fee, and impact. An external fill pays the configured charges.

Let `s` be +1 for a buy or -1 for a sell, `q` be fill quantity, `P_a` the original arrival midpoint, and `P_t` the execution-time midpoint:

```text
impact in bps = impact_bps × sqrt(q / impact_reference_shares)
external execution price = P_t × [1 + s × (full_spread_bps / 2 + impact in bps) / 10000]
external fee = q × fee_per_share

actual execution cost = s × q × (execution price - P_a) + fee
```

Spread and impact already enter the execution price and are counted once. The decomposition is spread + impact + fee + signed midpoint movement. Favorable price movement can give a negative cost.

Separately, calculate:

```text
risk penalty = q × P_a / 10000 × delay in minutes
               × trader-type delay_bps_per_minute × urgency_scale
               × (annual_volatility / reference_volatility)²
```

This penalty enters the comparison objective but is excluded from actual savings. Independent zero-drift prices do not inherently produce positive expected dollar waiting costs; waiting introduces uncertainty. The urgency penalty provides an explicit preference for earlier execution.

### 5.5 Summarize and return the day

`summarize_fills()` calculates aggregate and trader-specific measurements in one pass, as `{metric: [all, short, medium, long]}`. `simulate_day()` returns a `DayResult`:

| Attribute | Contents |
|---|---|
| `policy` | The policy applied to the day. |
| `summary` | `{metric: array}` with rows in `GROUPS` order: `all`, `short`, `medium`, `long`. |
| `metrics` | The `all` row as `{metric: float}`. |
| `by_type` | The same measurements separately for `short`, `medium`, and `long`. |
| `fills` | A DataFrame of individual fills, or `None` when `keep_fills=False`. |

Key measurements include:

- `execution_cost_dollars` and its spread, fee, impact, and price-movement components.
- `risk_penalty_dollars` and `objective_dollars`, where objective = actual cost + penalty.
- `execution_cost_bps`, `risk_penalty_bps`, and `objective_bps`: corresponding dollars divided by gross arrival notional, multiplied by 10,000.
- `crossing_rate`: internally executed share legs divided by all submitted share legs.
- `mean_delay_seconds`: sum of fill shares × fill delay, divided by submitted shares.
- `order_count`, `total_shares`, and `arrival_notional_dollars`.

Internal matches count both order legs consistently. Type-level bps use that type's own arrival notional. Empty groups return zero ratios by convention. Across days, summaries average daily ratios and daily share-weighted delays, rather than pooling all denominators.

### 5.6 Compare policies across scenarios ([crossing/experiment.py](crossing/experiment.py))

`run_experiment()` uses **simulation-based comparison of preset policies**, rather than formal continuous optimization.

The decision variables are the maximum holds `(h_short, h_medium, h_long)`. `candidate_policies()` includes:

- Immediate external execution.
- Uniform holds of 5, 15, 30, 60, 120, or 300 seconds.
- All combinations of short holds `{0, 15, 30}`, medium holds `{0, 60, 120}`, and long holds `{0, 120, 300}` seconds.

After representing the all-zero combination with the immediate benchmark, there are 33 unique candidates. The holds are compared jointly because trader types share matching opportunities.

For each of the factorial scenarios, the procedure is:

1. **Run the pilot.** Use pilot days to estimate the standard deviations of paired actual savings and objective improvements against immediate execution.
2. **Plan selection days.** Apply `ceil((t × sd / target)²)` using the largest relevant pilot deviation, subject to the minimum and maximum budgets.
3. **Compare the candidates.** Run new selection days and rank policies by mean daily objective bps. Ties prefer the smaller sum of holds, then policy name.
4. **Plan validation days.** Use pilot variability for the chosen policies and fixed reference to determine a fresh validation budget.
5. **Validate independently.** Evaluate the selected policy, best uniform comparator, unchanged `(30, 120, 300)` reference, and immediate benchmark on new days.

The ranking objective is the daily ratio `10000 × (actual cost + separate penalty) / gross arrival notional`, averaged across selection days. Selection identifies the lowest estimated objective among the candidates tested; it does not establish a global optimum.

Pilot planning is an estimate, not a precision guarantee. The code retains requested counts, actual counts, cap flags, achieved interval widths, and target flags. Each phase's budget is fixed before generating its observations; validation is not extended after inspecting its outcomes.

### 5.7 Keep comparisons paired

Within a replication, every policy receives the same orders and midpoint path: common random numbers. Seeds use `(master seed, phase, replication)`, with separate phases for pilot, selection, and validation.

Across scenarios, overlapping phase/replication identifiers share random streams. Independent days are the replications; policies and scenarios sharing a replication are deliberately dependent.

`evaluate_day()` calculates daily baseline-minus-policy differences (overall and per trader type) before estimating uncertainty. `summarize()` and `confidence_interval()` use a Student-t interval across days:

```text
mean daily difference ± t(n - 1) × sample SD of differences / sqrt(n)
```

Intervals are pointwise Monte Carlo intervals without a multiple-comparison adjustment. Selection summaries are descriptive; fresh validation evaluates the selected policies. These intervals do not cover uncertainty in model assumptions or parameters.

To assess input effects, follow the fixed reference across scenarios and match observations on other factors and common replication identifiers. Compare execution costs, crossing rates, and delays using paired daily contrasts. Keep this separate from following scenario-selected policies, where both inputs and holds can change. Interactions can be examined by comparing a factor contrast at different levels of another factor.

The experiment returns DataFrames `scenarios`, `selection_summary`, `validation_summary`, and `validation_daily` (trader-type rows included), plus a `design` dictionary. Data stay in memory unless saved with `save_results()`.

For a condensed algorithm listing, see [simulation_pseudocode.txt](simulation_pseudocode.txt).
