# Systematic Trading Framework documentation

This guide teaches how to build a research experiment from supplied market
observations with `systematic_trading`. Begin with the first research exercise
if you are new to the library. For a specific function, use the API index to
find its import path and source.

The first exercise and the worked examples run as independent Python blocks.
Short fragments in the reference sections use the named inputs described nearby.

[Project overview](README.md) · [Example catalog](#example-catalog) · [Public API index](#public-api-index)

## Contents

1. [Installation](#installation)
2. [First research exercise](#first-research-exercise)
3. [Data and observation timing](#data-and-observation-timing)
4. [Feature engineering](#feature-engineering)
5. [Targets and label timing](#targets-and-label-timing)
6. [Chronological model selection](#chronological-model-selection)
7. [Preprocessing and model fitting](#preprocessing-and-model-fitting)
8. [Portfolio construction and risk](#portfolio-construction-and-risk)
9. [Execution and backtesting](#execution-and-backtesting)
10. [Evaluation and visualization](#evaluation-and-visualization)
11. [Example catalog](#example-catalog)
12. [Public API index](#public-api-index)
13. [Testing and reproducibility](#testing-and-reproducibility)

## Installation

The distribution is `systematic-trading-framework`. Import it in Python as
`systematic_trading`. The [package metadata](pyproject.toml) declares Python
3.11 and 3.12, with NumPy 1.26.4 and pandas 2.2.2 as direct dependencies. The
checks reported for this checkout use Python 3.11.

From the repository root, create an isolated environment and run the supplied
example.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/research_basics.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The example
uses synthetic hourly OHLC bars, where OHLC stands for open, high, low and
close. It prints five chronological folds and descriptive metrics for the
generated price series. The checkout supplies the example script. The wheel
supplies the library it imports.

| Extra | Install from the repository root | Use |
| --- | --- | --- |
| `signal` | `python -m pip install '.[signal]'` | `systematic_trading.features.scipy_signal.hilbert_endpoint` |
| `optimization` | `python -m pip install '.[optimization]'` | `systematic_trading.portfolio.project_weights` |
| `test` | `python -m pip install -e '.[test]'` | pytest and the pinned tools used by the packaging tests |

Both numerical extras use SciPy 1.14.1. Install multiple extras together with
`python -m pip install '.[signal,optimization]'`. The plotting module produces
figure specifications as dictionaries. A caller can install Plotly separately
to render them.

## First research exercise

Suppose you observe the close of an hourly bar and want to predict the simple
return over the following three bars. The goal here is to construct and verify
the experiment. Every data value is synthetic.

| Object | What it represents | First time it can be used |
| --- | --- | --- |
| `close[t]` | Price at the close of bar `t` | At the close of `t` |
| `X.iloc[t]` | Current return, price relative to EMA, and trailing volatility | At the close of `t`, after warm-up |
| `y.iloc[t]` | `close[t + 3] / close[t] - 1` | At the close of `t + 3` |
| `predictions.iloc[t]` | Forecast from a model fitted on earlier eligible labels | At the decision close `t` |

This exercise concerns forecast accuracy. If you trade on such a forecast,
choose an executable fill after the decision close and compute realized
returns from the simulated fills. The close-to-close target is the quantity
being forecast.

### Build the inputs and fit each fold

The following block runs by itself in an environment with the core library.
Keep the original row positions throughout. Select complete training pairs
**after** the chronological split has fixed the allowed positions.

```python
import numpy as np
import pandas as pd

from systematic_trading import evaluation, features, model_selection, models, targets

index = pd.date_range(
    start="2025-01-01",
    periods=120,
    freq="h",
    tz="UTC"
)
step = np.arange(
    len(index),
    dtype=float
)
close = pd.Series(
    data=100.0 + 0.05 * step + 2.0 * np.sin(step / 5.0),
    index=index,
    name="close"
)

returns = features.returns(prices=close)
ema_12 = features.ema(
    prices=close,
    span=12
)
volatility = features.rolling_volatility(
    returns=returns,
    window=8
)
X = pd.DataFrame(
    data={
        "return_1": returns,
        "distance_to_ema": close / ema_12 - 1.0,
        "volatility_8": volatility,
    },
    index=index
)
horizon = 3
y = targets.forward_return(
    prices=close,
    horizon=horizon
)
folds = model_selection.purged_walk_forward_split_indices(
    n_samples=len(index),
    train_size=60,
    test_size=20,
    purge_bars=horizon,
    embargo_bars=2
)

predictions = pd.Series(
    data=np.nan,
    index=index,
    name="oos_prediction",
    dtype=float
)
for fold in folds:
    model_selection.assert_no_forward_label_leakage(
        train_idx=fold.train_idx,
        test_start=fold.test_start,
        target_horizon=horizon
    )
    training_features = X.iloc[fold.train_idx]
    training_target = y.iloc[fold.train_idx]
    complete = np.isfinite(training_features).all(axis=1) & np.isfinite(training_target)
    training_features = training_features.loc[complete]
    training_target = training_target.loc[complete]

    scaling = models.fit_standardizer(X_train=training_features)
    X_train_scaled = models.transform_standardized(
        X=training_features,
        fitted=scaling
    )
    fitted = models.fit_ridge(
        X_train=X_train_scaled,
        y_train=training_target,
        alpha=0.1
    )
    X_test_scaled = models.transform_standardized(
        X=X.iloc[fold.test_idx],
        fitted=scaling
    )
    forecast = models.predict_linear(
        X=X_test_scaled,
        fitted=fitted
    )
    predictions.iloc[fold.test_idx] = forecast.to_numpy()

score = evaluation.regression_metrics(
    y_true=y,
    y_pred=predictions
)
zero_forecast = predictions.where(
    cond=predictions.isna(),
    other=0.0
)
baseline = evaluation.regression_metrics(
    y_true=y,
    y_pred=zero_forecast
)
assert len(folds) == 3
assert y.iloc[-horizon:].isna().all()
assert predictions.iloc[:60].isna().all()
assert score["evaluation_rows"] == baseline["evaluation_rows"] == 57
print(f"Scored pairs: {score['evaluation_rows']}")
print(f"Ridge MAE: {score['mae']:.6f}")
print(f"Zero forecast MAE: {baseline['mae']:.6f}")
```

### Interpret the result

With the documented core dependencies, the example prints:

```text
Scored pairs: 57
Ridge MAE: 0.000122
Zero forecast MAE: 0.007228
```

- The three test intervals are `[60, 80)`, `[80, 100)` and `[100, 120)`. In
  the first fold, the last eligible training position is 56. Its label ends
  at 59, before the test starts at 60. A label starting at 57 would end at 60.
- Sixty test rows receive a prediction. The last three have unavailable
  targets, so the metric uses 57 pairs. Initial training rows cannot appear
  in the forecast score because their predictions are missing.
- The zero forecast uses exactly the same scored rows. The MAEs are about
  1.22 and 72.28 basis points respectively. To convert from fractional return
  units to basis points, multiply by 10,000. The sinusoidal structure is built
  into the synthetic prices, so the comparison illustrates the workflow on a
  known input pattern.
- `fit_standardizer` and `fit_ridge` run separately in each fold. Test
  observations use the same fitted column order and scaling as the training
  observations for that fold. A workflow that tunes `alpha` needs a tuning
  split inside the training history.

Run [the features and targets example](examples/features_and_targets.py) to
see the same separation when the target is converted into classes with
numeric cutoffs estimated on training labels.

## Data and observation timing

The caller supplies the observation grid, column names, units and information
release times. A price `Series` has one observation per row. A portfolio
`DataFrame` usually has observation rows and asset columns. A model
`DataFrame` has observation rows and feature columns. Many multi-input tools
require exactly matching axes, including order. The reference sections
describe exceptions where a tool has its own input contract.

Decide what each timestamp means before combining series. A daily bar stamped
at midnight can describe data available only at that day's close. A separate
series released later can still have the same nominal observation date.
Record the actual availability time and match on that time.

| Boundary | What to record |
| --- | --- |
| Observation | Bar position or event time, and the time the value can first be observed |
| Decision | When every input used by the decision was available |
| Fill | Fill position and phase, plus the supplied price or quote convention |
| Label | Last observation required to know the outcome, such as `t + horizon` or `label_position` |

A positional horizon of six means six rows on the supplied grid. A data gap can
make six rows span more than six nominal bar intervals. Run gap diagnostics
before choosing any resampling or filtering policy. Features may have warm-up
NaNs and labels may have unavailable tail rows. Retain those rows while
building elapsed-time or positional boundaries. Select the observed rows you
need within the already defined folds.

### Worked alignment example

A measurement for 09:00 is released at 09:05. With a two-minute age limit,
the 09:04 decision sees no row, 09:06 sees the measurement, and 09:08 still
records the selected release but masks its stale value.

```python
import pandas as pd

from systematic_trading.data import align_asof

source = pd.DataFrame(
    data={"measurement": [42.0]},
    index=pd.to_datetime(
        arg=["2025-01-01 09:00"],
        utc=True
    )
)
available_at = pd.to_datetime(
    arg=["2025-01-01 09:05"],
    utc=True
)
decisions = pd.to_datetime(
    arg=["2025-01-01 09:04", "2025-01-01 09:06", "2025-01-01 09:08"],
    utc=True
)
aligned = align_asof(
    source=source,
    target_index=decisions,
    available_at=available_at,
    max_age=pd.Timedelta(minutes=2)
)
assert aligned.matched.tolist() == [False, True, True]
assert aligned.within_tolerance.tolist() == [False, True, False]
assert aligned.values["measurement"].isna().tolist() == [True, False, True]
assert aligned.values["measurement"].iloc[1] == 42.0
```

### Time, clock encoding and availability alignment

`systematic_trading.data` supplies four numerical functions and `AsOfAlignment`:

- `convert_timezone(index, timezone=..., naive_timezone=...)` converts a
  DatetimeIndex while preserving instants, order, duplicates, name and storage
  unit. Naive inputs require their explicit source timezone. DST localization
  follows explicit `ambiguous` / `nonexistent` controls, both raising by default.
- `elapsed_time(target_index, reference_index, unit="minutes")` pairs equal-length
  indexes by position and returns float64 target-minus-reference durations on
  the target index. Units are seconds, minutes, hours or days. NaT yields NaN.
  Negative values remain negative. Aware inputs measure actual elapsed time
  across DST and can have different zones. Naive/aware mixing is rejected.
- `hour_interval_mask(index, start_hour=..., end_hour=...)` uses the supplied
  clock without converting zones. Start is an integer 0..23, end 0..24. The bool
  interval is start-inclusive/end-exclusive, can wrap midnight, and equal
  bounds select a full day. NaT is always inactive. No session names or holiday
  calendar are inferred.
- `align_asof(source, target_index, available_at=None, max_age=None,
  allow_exact_matches=True)` selects the latest **whole row** available at or
  before each target. Explicit availability is a positional DatetimeIndex or a
  datetime Series with exactly the source index. Otherwise the source index
  provides availability. Supply release/close times when event timestamps are
  earlier than observation availability. Availability must be sorted, unique
  and non-NaT. Target order and duplicates remain unchanged. NaT and targets
  before the first release are unmatched. Strict matching excludes exact
  release times when `allow_exact_matches=False`.

`AsOfAlignment.values` contains only source columns, so names such as `age` or
`matched` cannot collide with metadata. Separate `available_at`, `age`, `matched`
and `within_tolerance` Series share the exact target index. Missing cells in a
selected row stay missing. An older row is never used to fill an individual cell.
An explicit nonnegative elapsed `max_age` masks stale values, preserving the
selected availability and age for inspection. Zero tolerance allows only exact
matches. The default has no age cutoff. Empty inputs are supported, and source
and target clocks must both be naive or both aware. No sorting, deduplication,
data loading, universal validation policy or market schema is imposed.

`features.cyclical_encoding(values, period=...)` computes one angle and returns
float64 `sin` / `cos` columns on the supplied Series index. Period must be finite
and positive. Nonnumeric/nonfinite observations yield NaN. It uses
`2*pi*value/period` without modulo reduction. Researchers choose the clock and
period explicitly. A five-day convention differs from a seven-day convention.

The [time and alignment example](examples/time_and_alignment.py) uses synthetic
observations with a five-minute publication delay and an explicit age limit:

```bash
python examples/time_and_alignment.py
```

### Gaps, efficiency and stateless transforms

`data.gap_diagnostics(index, expected_bar_minutes=..., tolerance_minutes=0.0)`
measures intervals against the numerical sampling step supplied by the caller.
For this chronological calculation, require a unique increasing DatetimeIndex
without NaT. Keep the index/timezone/storage unit unchanged. Do not sort, fill or
repair observations. Elapsed time uses actual instants across DST and supports
ns/us/ms/s storage, including timestamp spans whose difference exceeds int64 ns.

The frozen `GapDiagnostics` result has exactly six Series:

| Field | Numerical meaning |
| --- | --- |
| `elapsed_minutes` | Actual time since the previous supplied timestamp |
| `elapsed_bars` | elapsed_minutes / expected_bar_minutes |
| `missing_minutes` | max(elapsed_minutes - expected_bar_minutes, 0) |
| `is_gap` | elapsed_minutes > expected_bar_minutes + tolerance_minutes |
| `post_gap_age` | Observations since the latest True comparison, initially 0 |
| `contiguous_bars` | post_gap_age + 1, initially 1 |

The first elapsed_minutes, elapsed_bars and missing_minutes are NaN because no
previous timestamp is supplied. The first is_gap is False. Counters restart on
True comparison rows. Tolerance must be finite and nonnegative. The expected
interval must be finite and strictly positive. Tolerance affects the comparison
and counters. Measured elapsed and missing minutes use the actual interval and
the supplied sampling step. Empty inputs retain the same typed fields. The Series
remain ordinary mutable pandas objects despite frozen dataclass bindings.

There is no weekend, exchange-calendar, severity, eligibility or data-quality
classification. Equal elapsed intervals receive equal numerical treatment on
weekdays and weekends. These optional measurements impose no dataset contract
on other tools, and an is_gap result does not accept/reject a dataset.

`features.efficiency_ratio(prices, window=..., epsilon=1e-12, signed=False,
contiguous_bars=None)` returns float64 on [0, 1], or [-1, 1] with signed=True.
It divides endpoint change by the trailing absolute path floored at epsilon.
Flat paths give zero. Windows count supplied observations and require window+1
observations initially. Nonnumeric/infinite prices raise. Missing prices remain
missing. No timestamp index, bar duration or automatic gap reset is required.
Ordinary, unsorted and duplicate indices retain their supplied order.

The caller may supply an identically indexed `contiguous_bars` Series of finite
nonnegative integer counts or NaN. Estimates below window+1, or with NaN counts,
are masked. Counts are used directly, without recomputing gaps. For example,
researchers may explicitly pass `gap_diagnostics(...).contiguous_bars` if that
sampling definition matches their experiment.

Both efficiency entrypoints share one full-precision displacement/path kernel.
`path_efficiency` accepts raw or log input, returns float32 and gives NaN for a
flat path. `efficiency_ratio` returns float64 and uses a floored denominator by
default, giving zero for a flat path.

The arithmetic transforms are `affine`, `difference`, `lag`, `log_transform`,
`product`, `ratio` and `reciprocal`. Arithmetic outputs are float32 except that
`lag` follows pandas' dtype behavior. `difference` can subtract a supplied
reference Series, in which case `periods` is ignored. Binary operations retain
pandas label alignment. Cleaning and epsilon conventions remain function-specific:
for example product cleans infinite inputs, while ratio retains arithmetic
infinities in the numerator and masks small denominators. `log_transform` takes
the log of `value+offset` only above eps.

`threshold_flag`, `rising_flag`, `between_flag` and `crossing_flag` return int8.
Missing/nonfinite observations produce zero. Crossings require both current
and previous values. An up crossing means previous <= threshold and current >
threshold, with reversed inequalities for down crossings.

`rolling_stat` exposes the existing local extrema, mean, RMS, population std,
sum and variance calculations. `rolling_count` counts available numeric values
after the initial row-window warm-up, including zero in a fully missing window.
Both return float32 and require no external feature-calculation backend.

`lagged_return(prices, periods=..., log=False)` returns float64 and preserves the
full index without filling. Log mode masks nonpositive price ratios. It counts
observations, not elapsed time. Gaps are reported by diagnostics and do not
automatically reset returns, transforms or efficiency. Efficiency continuity
masking is an explicit caller choice as described above.

The [gaps and transforms example](examples/gaps_and_transforms.py) demonstrates
a synthetic timestamp gap and an explicit efficiency warm-up reset.

## Feature engineering

Start with one measurement you can interpret and confirm when it becomes
available. For a feature calculated from a completed bar, use that bar's
close as the earliest default decision time. Label a feature from a delayed
or revised data source with its actual release time.

Decide whether the current row belongs in the reference window. For example,
`rolling_zscore` compares the current value with earlier moments by default.
With a window of three and a one-row shift, earlier values 100, 102 and 104
have mean 102 and population standard deviation `sqrt(8/3)`. A current
value of 106 has z-score about 2.4495. With shift zero, the reference
window would instead contain 102, 104 and 106. Specify this choice before
comparing features or interpreting model coefficients.

Many functions return pandas objects on the input grid. A warm-up NaN
means the required input window or initial state is unavailable. Each tool
documents what it does with missing observations, finite zero denominators
and index order. Check that convention before joining outputs or passing
them to another tool.

### Calculation conventions

- EMA exposes pandas' `adjust` setting. SMA requires a complete window unless
  `min_periods` is supplied.
- ATR distinguishes classic SMA-seeded Wilder smoothing, recursive pandas EWM,
  and a simple rolling mean. These conventions are not interchangeable.
- RSI returns values on [0, 100]. Incomplete windows remain missing.
- Stochastic K/D and Schaff Trend Cycle use [0, 100]. Stochastic RSI K/D use
  [0, 1]. ADX uses classic SMA-seeded Wilder smoothing with a second warm-up.
- MACD is in price units. PPO is fractional `(fast EMA - slow EMA) / slow EMA`,
  without multiplication by 100. Return momentum is a trailing arithmetic sum.
  Price momentum and ROC are fractional price changes.
- Bollinger bands and volume z-scores use population standard deviation
  (`ddof=0`). Rolling volatility defaults to sample standard deviation (`ddof=1`).
  EWMA volatility uses pandas' bias-corrected standard deviation with
  `adjust=False`. Annualization is explicit.
- Future realized volatility uses a complete future return window and defaults
  to `ddof=0`. Its optional `annualization_factor` is observations per year.
  The standard deviation is multiplied by its square root.
- VWAP consumes the price and volume Series supplied by the caller. It has no
  session reset. Zero total window volume yields NaN. TWAP weights observations
  equally, requiring an evenly spaced input grid for a time average.
- Volume/ATR divides the supplied Series directly. Its `window` argument names
  the result and does not apply another rolling calculation.
- Return metrics consume fractional simple returns. `periods_per_year` is
  explicit. The Sharpe risk-free rate is annual, while the Sortino downside
  threshold is per observation.
- Purge and embargo lengths are positional observation counts. The supplied
  data must already represent the intended chronological sampling grid.
- Cost attribution reports supplied costs and compounded gross/net differences.
  It does not infer an execution model or manufacture a trade ledger.

### Rolling statistics and normalization

The additional trailing tools are `rolling_mean`, `rolling_sum`, `rolling_std`,
`rolling_zscore`, `rolling_clip`, `rolling_linear_regression`, `rms` and `slope`.
They retain the input index and return float32 results. The regression function
returns a tuple of slope, intercept and R² Series, fitted against local row
positions starting at zero. Constant finite windows have R² equal to one.
`rolling_std` defaults to `ddof=0`, independently of `rolling_volatility`'s
`ddof=1`. `rolling_zscore` and `rolling_clip` lag their reference statistics by
one row by default. Other rolling tools default to an unshifted trailing result.

Normalization tools include `atr_scaled_distance`, `atr_fraction`,
`volatility_scaled_return`, `range_position`, `rolling_percent_rank`,
`robust_zscore`, `relative_volume` and `rolling_beta_residual`. Multiple Series
must have identical indices in the same order. Public functions do not silently
align or sort them. Most normalization outputs are float32. `atr_fraction`
retains float64. Missing numeric observations remain visible.

- Percent-rank excludes the current row by default and counts prior values
  `<= current`. With `shift_window=False`, pandas average ranks include the
  current row. These conventions differ when values tie.
- Robust z-score uses the previous window's median and scaled MAD, with
  `mad_scale=1.4826`. Zero MAD produces NaN.
- Relative volume returns a dataframe containing `relative_volume`. Request
  `include_zscore=True` for an additional population-std `zscore` column.
- Beta residual returns `residual`, `beta` and `alpha` columns. Parameters use
  sample covariance/variance and are lagged one row by default. Residual is
  `asset - (alpha + beta * benchmark)`. Small benchmark variance yields NaN.

### Pure composition and shared calculations

Each reusable calculation has one implementation. Full-precision
rolling kernels provide moments, extrema, quantiles, counts, RMS and OLS. OLS fits
each finite window once for slope/intercept/R². Public wrappers retain their
result names, casts, cleaning and warm-up conventions. The RMS functions document
which accumulation they use.

EMA/EWM calculations belong to moving averages. MACD/PPO/STC call that owner.
ADX reuses ATR and Wilder smoothing. Return and range-normalization calculations
are shared. Recursive high/low-pass calculations have one owner, with explicit
seeds and update masks preserving roofing and standalone filter behavior.

To reuse supplied fast/slow EMAs, call `macd_from_ema(fast_ema, slow_ema, signal=9)`
or `ppo_from_ema(...)`. Results have float64 columns `macd`/`ppo`, `signal`,
`histogram`. Only the signal EMA is calculated. Supplied Series must have the same
index. The caller chooses their spans and smoothing convention. PPO is fractional,
without a factor of 100, and retains zero-denominator NaN/Inf behavior.

`mesa_components(prices, fast_limit=.5, slow_limit=.05)` computes seven float64
columns once: `period`, `smooth_period`, `phase`, `delta_phase`, `alpha`, `mama`,
`fama`. Phase quantities are degrees, periods count observations and moving
averages retain input units. Reading multiple result columns does not rerun MESA.
Separate convenience calls to MAMA/FAMA/phase remain independent evaluations.
Use the combined result when a workflow needs several outputs. There is no global
cache or mandatory execution graph.

The [composition example](examples/composing_tools.py) reuses both EMA and MESA
intermediates on synthetic observations. No strategy or regime policy is defined.

### Statistical, volatility and cycle diagnostics

Additional statistical, volatility and cycle calculations use no dependencies beyond the core NumPy/Pandas pins:

| Group | Functions |
| --- | --- |
| Statistics | `hurst_exponent`, `katz_fractal_dimension`, `rolling_autocorrelation`, `path_efficiency`, `rolling_extrema`, `zscore_momentum` |
| Entropy | `shannon_entropy`, `permutation_entropy` |
| OHLC and supplied-volatility diagnostics | `parkinson_volatility`, `garman_klass_volatility`, `yang_zhang_volatility`, `volatility_of_volatility`, `trend_slope_volatility` |
| Recursive filters | `supersmoother`, `roofing_filter`, `decycler`, `decycler_oscillator` |
| Cycle and adaptive indicators | `autocorrelation_periodogram`, `center_of_gravity`, `cyber_cycle`, `dominant_cycle_period`, `dominant_cycle_phase`, `even_better_sinewave`, `fama`, `fisher_transform`, `frama`, `homodyne_discriminator`, `instantaneous_trendline`, `inverse_fisher_transform`, `laguerre_rsi`, `mama`, `sinewave_indicator` |

These functions consume supplied Series and preserve row order. Multiple input
Series require identical indices. No alignment, interpolation or calendar is
inferred. Windows, lags and periods count observations on the caller's grid.
Outputs describe information available through the current observation, which
must itself be available before a research decision or simulated fill.

- Hurst is the clipped [0, 1] slope of log standard deviations of lagged price
  differences against log lag, requiring at least three usable lag scales.
  It is not an R/S estimator. Katz dimension uses row/price geometry and depends
  on the supplied price scale. It is not computed as `2 - H`.
- Shannon histogram bins are estimated within each trailing window. Entropy
  uses natural logs (nats), optionally divided by `log(bins)`. Permutation
  entropy uses stable positional ordering for equal values and optionally
  divides by `log(order!)`. Delay counts observations.
- Rolling autocorrelation and path efficiency return float32. Extrema returns
  int8. The other statistics in this group return float64. Z-score momentum uses current
  trailing population standard deviation and retains float64.
- Path efficiency divides absolute endpoint displacement by the trailing path
  on raw or log prices. It needs the endpoint lag even with partial path sums.
  A zero path gives NaN. It does not reset on timestamp gaps. Gap-aware
  `efficiency_ratio` has its separately documented optional continuity and flat-path rules.
- Rolling extrema compares the current high/low with the previous full window.
  A new high only gives +1, a new low only -1. Both, neither or unavailable
  comparisons give 0. It uses no centered window or future pivot confirmation.
- Parkinson, Garman-Klass and Yang-Zhang return per-observation log-return
  volatility without annualization. Nonpositive OHLC inputs invalidate their
  affected windows. Estimated variance is floored at zero. Yang-Zhang uses
  sample variance (`ddof=1`) and previous-close/current-open transitions on the
  supplied grid. It does not identify exchange sessions.
- `trend_slope_volatility` requires supplied prices and return volatility. It
  returns `slope`, `volatility`, `ratio`. Ratio divides slope by absolute current
  price and then volatility. Annualization requires explicit `periods_per_year`.
- MESA period/phase, MAMA and FAMA share one recursive implementation. Phase
  defaults to degrees, Laguerre RSI to [0, 1] (optional percentage), and the
  period estimator starts from 10 with an internal [6, 50] bound. Missing prices
  retain previous adaptive state. Other recursive filters have individual seed
  and missing-state conventions. No uniform restart policy is introduced.
- `frama` returns `frama`, `alpha`, `dimension`. Before a full window it copies
  finite prices into `frama` while diagnostics are NaN. `instantaneous_trendline`
  returns `trendline`, `trigger`. `sinewave_indicator` returns `sine`, `lead_sine`.
  Its lead is a phase offset, without reading future observations.
  `autocorrelation_periodogram` returns `period`, `power` from positive
  autocorrelation squared. It does not estimate FFT spectral density.

The [statistical and cycles script](examples/statistical_and_cycles.py) combines
these diagnostics on synthetic OHLC observations. The optional `signal` extra
supplies SciPy for the trailing Hilbert endpoint.

### Worked Yang-Zhang volatility example

Here, `open_` is the open-price series. Supply open, high, low and close on
the same index. The result is trailing volatility in return units on the
supplied bar grid. The first rows are missing while it accumulates a full
window and its required previous closes.

```python
import numpy as np
import pandas as pd

from systematic_trading.features import yang_zhang_volatility

step = np.arange(
    64,
    dtype=float
)
close = pd.Series(
    data=100.0 + 0.04 * step + np.sin(step / 4.0),
    name="close"
)
open_price = close.shift(periods=1)
endpoints = pd.concat(
    objs=[open_price, close],
    axis=1
)
volatility = yang_zhang_volatility(
    open_=open_price,
    high=endpoints.max(axis=1) + 0.3,
    low=endpoints.min(axis=1) - 0.3,
    close=close,
    window=20
)
assert volatility.index.equals(other=close.index)
assert volatility.iloc[:20].isna().all()
assert np.isfinite(volatility.iloc[-1])
```

### Optional trailing Hilbert endpoints

```python
from systematic_trading.features.scipy_signal import hilbert_endpoint

components = hilbert_endpoint(
    values=prices,
    window=64
)
```

The tool mean-centers each complete finite window and calls SciPy's
Hilbert transform once. It returns three float64 columns: `amplitude` in input
units, `phase` in radians, and `instantaneous_frequency` in cycles per
observation. Phase is unwrapped within each window. Successive output phases
do not form a globally unwrapped sequence. Frequency uses the final two phases
inside the same window. Windows have at least four observations. Incomplete or
nonfinite windows remain NaN. Only observations through the current row are
used. A trailing FFT endpoint remains subject to finite-window boundary effects.
For a recursive filter, see the MESA tools in the statistical and cycle section.

After installing the signal extra, run the deterministic optional example:

```bash
python examples/hilbert_endpoint.py
```

### Realized variation and persistence

`realized_semivariance(returns, window=..., eps=0.0, squared_returns=None)` returns
float64 `positive`, `negative`, `imbalance`. The first two are window means of
`r²*I(r>0)` and `r²*I(r<0)`, using the entire window as denominator, without
subtracting the mean. Imbalance is `(positive-negative)/(positive+negative+eps)`.
Public tools require complete finite observations. Missing inputs invalidate
both legs. Zero moments with eps=0 give a missing imbalance.

`realized_variation_components(returns, window=..., eps=0.0,
squared_returns=None, absolute_returns=None)` returns `realized_variance`,
`realized_volatility`, `bipower_variation`, `jump_variation`, `jump_share`.
Realized variance is the trailing sum of squared supplied returns. Volatility
is its square root, not standard deviation or RMS. Bipower uses
`pi/2 * sum(abs(r[t])*abs(r[t-1]))` over window products and therefore needs one
additional observation. Jump variation is `max(realized_variance-bipower,0)`.
Share divides by `realized_variance+eps`. No annualization or finite-sample
correction is inferred. Second moments have squared-return units. Their square
root has return units, and shares/ratios are dimensionless.

Supplied squared/absolute returns are optional aligned full-precision Series.
Provide them when several calculations/windows share inputs. The caller ensures
they correspond to the supplied returns: the library does not recompute them to
verify consistency. Invalid/nonfinite intermediates remain unavailable. All
outputs preserve the full index, warm-up and float64 precision, without filling,
resampling or sorting. For a forward target, `future_realized_volatility`
takes the standard deviation of the complete future return window.

`variance_ratio_components(one_period_returns, horizon_returns, window=...,
horizon=..., ddof=1, eps=0.0)` returns both window variances and
`variance_ratio = horizon_variance/(horizon*one_period_variance)`.
The caller supplies trailing horizon returns and their compounding/log convention.
Both input indices must match. Complete windows and ddof<window are required.
The ratio is unavailable when abs(one_period_variance)<=eps. No horizon is
constructed by filtering rows or reading a future endpoint.

`rolling_mean_reversion(values, window=..., eps=0.0,
half_life_method="ar1", max_half_life=None)` fits
`delta(y[t]) = alpha + beta*y[t-1]` on each trailing window and returns float64
`alpha`, `beta`, `phi=1+beta`, `half_life`. The shared covariance/beta owner uses
sample moments (ddof=1) and is evaluated once. A window of coefficients needs
window+1 value observations. The AR1 half-life is `-log(2)/log1p(beta)` for
0<phi<1 and beta<-eps. Euler uses `-log(2)/beta` for beta<-eps: this is a
continuous-time approximation, without a discrete-time stability guarantee.
Half-life counts observations. An optional positive max_half_life explicitly
caps the result. None has no cap. Invalid/small predictor variance and incomplete
windows remain missing. These fits do not establish stationarity or define a
regime/trading decision. No learned state persists outside the supplied window.

`rolling_trend_correlation(values, window=..., positions=None)` correlates values
with supplied numeric positions, defaulting to 0..n-1 in input row order. It
returns float64 and requires complete windows. Constant/nonfinite windows give
NaN. Default positions measure observation order, not elapsed clock time across
gaps. Supply an aligned positions Series for another explicit time/position scale.
The calculation uses the shared correlation kernel without another OLS fit.

The [variation and persistence example](examples/variation_and_persistence.py)
uses synthetic observations and shares squared/absolute return intermediates:

```bash
python examples/variation_and_persistence.py
```

### Supplied-observation state-space filters

`features.kalman_local_linear` estimates level and drift with transition
`[[1, dt], [0, drift_persistence**dt]]` and supplied diagonal process covariance.
It returns `level`, `drift`, `level_variance`, `level_drift_covariance`,
`drift_variance`, `innovation`, `innovation_variance` and `innovation_z` from one
pass. Drift is in observation units per base step. Covariance entries use the
corresponding products of state units. The default initial covariance is identity.
Supply any finite symmetric positive-semidefinite 2x2 initial covariance.

`features.kalman_mean_reverting` predicts a scalar state as
`baseline[t] + persistence**dt * (previous_state - baseline[t])`, with prediction
variance `(persistence**dt)**2 * previous_variance + process_variance[t]`.
It returns `state`, `state_variance`, `innovation`, `innovation_variance` and
`innovation_z`. The initial variance defaults to 1.0 and may be zero. There is
no implicit log-variance transform, volatility conversion or horizon scaling.

Both tools require supplied observation noise variance greater than zero and
process variances at least zero. Baseline and noise inputs accept finite numeric
scalars or Series with exactly matching index/order, including duplicate labels.
No alignment, sorting, filling or canonical data validation occurs. Persistence
is explicit in [0, 1]. Local drift persistence defaults to 1.0. `elapsed_steps`
is a positive finite scalar or matching Series, defaulting to one per row. Noise
variances are already **per transition**: the tools do not multiply them by elapsed
time or infer gap/calendar policies. The caller supplies the intended base step.

The first finite observation seeds state, with drift zero for the local-linear
model. It retains the supplied initial covariance and performs no measurement
update. Outputs before this seed and all three seed innovation diagnostics are
NaN. Later NaN/infinite observations perform prediction only, retaining the row.
Their innovation diagnostics remain NaN. A genuine update reports raw innovation
and its pre-update variance and standardized value. A zero innovation is a valid
observed result, distinct from an unavailable measurement. All outputs are float64.

Huber clipping is opt-in with `huber_threshold` in innovation-standard-deviation
units. Scalar `state_bounds=(lower, upper)` is also opt-in and applies to the seed
and subsequent states. Neither is active by default. Joseph covariance updates
use an explicit `variance_floor=1e-12` for posterior diagonal/variance floors and
innovation normalization. The seed covariance is retained. Covariance under
clipping is algorithmic uncertainty, without calibrated-probability claims.
Invalid mathematical inputs and unrepresentable/nonfinite arithmetic raise.
Observations are not silently repaired. Returned state is local and caller data
is never modified.

Outputs at t include observations[t]. A strategy must choose its own subsequent
execution time. Noise estimates and baselines supplied at t must already be
available by t, with any fitted parameters estimated only within training data.
These are forward filters, without future smoothing or an internal fit workflow.
The [synthetic state-space example](examples/state_space_filters.py) uses explicit
variances and reuses the combined outputs without a second filtering pass.

### OHLC measurements and supplied-uncertainty changes

`features.ohlc_variance_components(open_, high, low, close)` returns four float64
columns: `close_to_close_variance`, `parkinson_variance`,
`rogers_satchell_variance` and the reusable `log_range`. Measurements are per bar,
in squared log-return units. Log_range is log(high/low). No rolling average,
smoothing, annualization or gap policy is inferred. Each component needs only
its own finite positive endpoints. Invalid endpoints mask that component. No
high/low repair, sorting or canonical OHLC schema validation occurs. The first
close-to-close measurement is unavailable without a preceding close.

Rogers-Satchell is raw by default and may be negative on inconsistent bars.
`clip_negative_rs=True` explicitly clips it to zero. Optional `close_log_returns`
and `log_range` Series must match index/order and are reused without recomputing
their formulas. Rolling Parkinson applies division **after** rolling
mean of squared log range. Yang-Zhang retains its own unclipped RS aggregation.
Reusing shared primitives does not reorder those numerical operations.

`features.ewm_mean(values, span=..., adjust=False, min_periods=0,
ignore_na=False, reset=None, preserve_missing=True)` accepts Series or DataFrame,
retaining the same shape, labels and float64 precision. A matching, nonmissing
boolean reset Series starts a new segment on each True row. No calendar or gap
is inferred. preserve_missing=True masks the returned estimate where its input
is missing. Internal weights retain the supplied ignore_na convention. Explicit
False reports the carried estimate without filling input observations. Existing
EMA/EWMA defaults and raw std bias conventions are unchanged.

`features.standardized_change(values, standard_errors, periods=1,
covariance=None, variance_epsilon=0.0, change=None)` returns `change`, `change_std`
and `change_z`. The uncertainty is
`sqrt(s[t]**2 + s[t-periods]**2 - 2*covariance[t] + variance_epsilon)`.
None explicitly assumes zero cross-time covariance. A supplied finite scalar or
matching covariance Series must satisfy its standard-error product bound where
available. This is cross-time covariance, not a within-state covariance entry.
Standard errors and variance epsilon are nonnegative. Epsilon has squared
observation units. Missing/zero uncertainty gives NaN z. The first positional
lag remains missing unless the caller supplies a corresponding change. No fit
or calibrated-probability claim is made by this propagation calculation.

`features.scaled_change(values, scale, periods=1, epsilon=0.0, change=None,
contiguous_bars=None)` returns float64 change/(scale+epsilon). Scale is supplied
and nonnegative, with epsilon in its units. Zero denominator or nonfinite
arithmetic yields NaN. It never estimates volatility, takes logs, clips outcomes
or multiplies by sqrt(horizon). Optional continuity masks rows below periods+1.
Counts are supplied, without inferring a timeline. Both change tools accept a
supplied change and do not recompute it for verification. Reuse is positional
with exact index/order matching, including duplicates and unsorted labels.

`features.efficiency_ratio` retains `denominator_policy="floor"` by default.
`"add"` explicitly uses path+epsilon. Optional `absolute_changes` reuses matching
nonnegative one-step increments across windows. They are not recomputed to verify
consistency. The existing path_efficiency mask-denominator convention is retained.

The calculations preserve caller-owned inputs and the original index. No
inputs are fitted or made available retroactively: supplied uncertainties,
covariances and scales must already be available at the relevant observation.
Outputs at t include completed observations at t. Execution timing remains external.
The [synthetic composition example](examples/measurements_and_changes.py) combines
measurements, explicitly reset smoothing and supplied change/scale intermediates.

### Event ages, confirmed pivots and relative paths

`bars_since_event(events, include_current=True)` counts rows since the last true
event, returning NaN before the first event and zero on its row. Set
`include_current=False` to measure only strictly prior events, including on a
new event row. Missing events mean False. `event_pulses(state)` returns boolean
false-to-true transitions, with an initial False reference and missing states
interpreted as False. Neither function infers elapsed time.

`signed_run_lengths(values)` returns float64 `positive` and `negative` counts.
Finite values of one sign increment that side and reset the other. Zero and
nonfinite values reset both. `cusum_scores(values, threshold=5.0)` returns the
same two column names: it accumulates positive/negative changes, emits tanh-scaled
scores and then resets a side that reaches its threshold. Nonfinite observations
emit NaN and reset both accumulators. No event threshold is estimated from data,
and the numerical states carry no trading or regime decision.

`confirmed_extrema(high, low=None, left_bars=3, right_bars=3, strict=True)`
returns int8 `high_event`/`low_event` flags and float64 `high_price`/`low_price`
columns. A candidate at `t-right_bars` becomes available only at `t`, after all
right-hand observations have arrived. Flags are zero during warm-up. Prices are
NaN outside confirmed events. Strict comparisons reject ties, while
`strict=False` includes ties. Missing comparisons cannot confirm a pivot.
Ordered infinities retain comparison semantics. All shifts are nonnegative.
No raw centered pivot is exposed as a causal observation.

`evaluation.drawdown_path(values, initial_reference=None)` divides values by
the running peak and subtracts one. `drawup_path` uses the running trough.
Their default has no implicit initial capital. An explicit reference floors
the peak for drawdown or caps the trough for drawup. Both retain the input
index/name and float64 output, skip missing observations when accumulating the
reference, and preserve NaN on missing rows and NaN/Inf from zero denominators.
`evaluation.max_drawdown` uses an initial-capital floor
of one and empty-input result of zero.

`rolling_max_drawdown(values, window=48)` and `rolling_max_drawup` reset the
reference inside each full trailing window and reduce the relative path to its
minimum/maximum. Window size must be at least two. They return float64 fractions
without a capital floor. Incomplete or nonfinite windows produce NaN. A zero
reference retains NumPy reduction behavior, including NaN propagation.

`sample_entropy(values, window=48, tolerance_scale=0.2)` counts distinct template
pairs of lengths two and three within each full finite window. Tolerance is
`tolerance_scale * std(window, ddof=0)`, using inclusive distance comparisons.
It returns `-log(matches_3 / matches_2)` in nats, zero for a constant window,
and NaN when either count is absent. The minimum window is eight. Output is
float64. No resampling or missing-value filling is performed.

The [events and paths example](examples/events_and_paths.py) combines these
tools on deterministic synthetic observations.

### Quotes, candle geometry and volume proxies

`quote_midpoint(bid, ask)` returns a float64 Series named `mid`, computing
`(bid+ask)/2` pointwise. `quote_metrics(bid, ask, mid=None, eps=0.0)` returns
`mid`, `spread_absolute`, `spread_fraction` and `spread_bps` together. A supplied
`mid` is an explicit normalization reference and is not recomputed or forced to
equal the arithmetic midpoint. The spread is `ask-bid` in price units. Fraction
divides by the reference and bps multiplies that fraction by 10,000. Crossed
quotes retain a negative spread. Prices are never swapped, made positive or
repaired. Missing/nonfinite inputs and results become NaN in dependent fields.
`abs(mid)<=eps` invalidates normalized outputs while preserving the raw spread.

All Series require identical indices, without sorting, alignment or filling.
The caller supplies synchronous observations and their availability. Applying a
midpoint to corresponding bid/ask OHLC fields does not reconstruct extrema of
an unobserved intrabar midpoint path.

`candle_geometry(open, high, low, close, eps=0.0)` returns nine float64 columns:
`range`, `body`, `upper_wick`, `lower_wick`, `body_ratio`, `upper_wick_ratio`,
`lower_wick_ratio`, `close_location`, `pressure`. Body is signed `close-open`.
Its ratio uses absolute body. Wicks use the maximum/minimum of open and close.
Ratios require `range=high-low > eps`. A flat/negative range is not replaced by
an epsilon floor. Close location is `(close-low)/range`. Pressure is twice this
location minus one. Outputs are not clipped: nonphysical finite OHLC can expose
negative wicks and out-of-range locations. Both endpoints are required for a
wick. Missing/nonfinite inputs/results invalidate dependent fields only.
Complete candle OHLC must be available before using its outputs in a decision.

`volume_from_pressure(volume, pressure, eps=0.0)` consumes already calculated
pressure and returns `signed_volume_proxy`, `buy_volume_proxy`,
`sell_volume_proxy`, `normalized_flow_proxy`. On finite rows with `volume>=0`
and pressure in [-1,1], signed volume is volume*pressure, buy is
(volume+signed)/2, and sell is (volume-signed)/2. Other rows give NaN. Zero
volume yields three zero allocations and missing normalization. Normalization
requires volume>eps. No clipping or inferred trade classification is applied.
These quantities remain proxies when composed with OFI/VPIN-style statistics.

To compose the tools, compute the midpoint once and pass it to `quote_metrics`.
Then pass the `pressure` column from `candle_geometry` to `volume_from_pressure`.

```bash
python examples/quotes_and_candles.py
```

The [quotes and candles example](examples/quotes_and_candles.py) uses synthetic
observations.

### Trade and book flow

`trade_flow_components(buy_volume, sell_volume)` returns two float64 columns:
`signed_flow = buy - sell` and `total_flow = buy + sell`. Compute them once and
pass the same Series to subsequent tools. Inputs require identical indices.
Missing arithmetic remains missing and supplied volumes are never classified,
filled or clipped.

`book_flow_components(bid_price, ask_price, bid_size, ask_size)` returns the same
column names in supplied book-size units. A rising bid contributes current bid
size. A falling bid subtracts previous size. A falling ask subtracts current ask
size. A rising ask contributes previous size. Equal prices apply both terms.
The denominator is current bid size plus ask size. It is not traded volume.
The first signed flow is NaN. A missing/nonfinite current or previous price/size
makes signed flow unavailable. The total depends only on current sizes.
Previous observations are computed once and reused. No quote repair, trade
inference or mandatory quote schema is applied.

`rolling_flow_imbalance(signed_flow, total_flow=None, window=1, normalize=False)`
returns a float64 Series named `flow_imbalance`. Larger windows use complete
trailing sums. `window=1` uses direct arithmetic. Normalized mode requires a
supplied aligned total and divides the signed sum by its sum, masking zero
denominators. An unused total is checked for index agreement but not aggregated.
Window sizes count observations on the caller's sampling grid.

`vpin(signed_volume, total_volume, window=50, bucket_volume=None)` returns a
float64 Series named `vpin`. Bar mode divides the trailing sum of absolute
signed volume by total volume, including a rolling calculation at window one.
This bar imbalance proxy differs from volume-clock VPIN. A positive finite
`bucket_volume` selects fixed-volume buckets. Each row is split across buckets
at its constant signed-volume density. Only completed buckets contribute.
`window` counts completed buckets and results are unavailable until that many
buckets have completed. Outputs retain the latest estimate during a partial
bucket. Nonfinite inputs or negative total volume skip bucket updates and keep
previous state/output. Zero volume does not advance a bucket. Input observations
are never filled. Both modes preserve the full input index and perform no clipping.
The result lies in [0,1] only for consistent signed/total inputs.

A bucket size or remaining input too small for floating-point progress raises
`ValueError`. Both remaining volume and partial-bucket accumulation must advance.
The algorithm cannot silently loop forever or discard an unrepresentable update.
All bucket state is local to a call. Nonfinite/nonpositive bucket sizes are
rejected.

The [flow and volume example](examples/flow_and_volume.py) reuses trade components
for multiple calculations and separately demonstrates supplied book observations.

### Order-book depth and microprice

`features.book_depth(bid_sizes, ask_sizes, levels=None)` accepts two numeric
DataFrames: each row is a supplied observation and each column a level in the
researcher's chosen order. Row indices must match exactly, including order and
duplicates. Column names and side widths may differ. No prices, symbols, feed
objects or fixed market-data schema are required. `None` selects all levels.
A positive integer selects up to the first N independently on each side.

One combined float64 result provides:

| Column | Meaning |
| --- | --- |
| `bid_depth` | Sum of selected bid sizes |
| `ask_depth` | Sum of selected ask sizes |
| `signed_depth` | bid_depth - ask_depth |
| `total_depth` | bid_depth + ask_depth |
| `bid_share` | bid_depth / total_depth, normally in [0, 1] |
| `imbalance` | signed_depth / total_depth, normally in [-1, 1] |

Size/depth units follow the supplied quantities. Share and imbalance are
dimensionless. Selected missing, negative or nonfinite sizes make that side's
depth and dependent outputs unavailable. NaN levels are never skipped. An empty
side has zero depth. Zero total gives NaN ratios. Nonfinite arithmetic results
are unavailable. The tool does not sort levels, fill observations or change inputs.

`features.microprice(bid, ask, bid_size, ask_size, total_size=None, eps=0.0)`
returns the opposite-size-weighted price:

```text
(ask * bid_size + bid * ask_size) / total_size
```

Without `total_size`, bid_size+ask_size is computed once. A supplied total is the
explicit normalization reference and is used without recomputing or checking
its sum. For shared top-level work, pass `book_depth(..., levels=1).total_depth`.
All Series require identical indices and order. Prices must be finite and sizes
finite/nonnegative. Invalid inputs yield NaN. A total must be finite and >eps,
with finite eps>=0. Nonfinite arithmetic results become NaN. Finite crossed or
negative prices are not repaired. There is no automatic midpoint fallback.
Inputs must describe information available at decision time. The tools do not
infer release times, elapsed-time aggregation, fills or trading decisions.

The [order-book example](examples/order_book_tools.py) composes depth and
microprice from synthetic observations and reuses the top-level total:

```bash
python examples/order_book_tools.py
```

## Targets and label timing

A target describes an outcome whose last required observation is usually
after the decision. Store a target separately from the features and record
its availability. For a two-row forward return on closes 100, 103, 101 and
104, the target at row 0 is `101/100 - 1 = 1%`. At row 1 it is
`104/103 - 1 ≈ 0.9709%`. The last two rows have no forward endpoint.

| Research question | Outcome |
| --- | --- |
| What return followed this decision over a fixed number of observations? | `forward_return` or `forward_return_from_returns` |
| Did an upper or lower price barrier touch first, or did time expire? | `triple_barrier_outcomes` |
| What was the excursion or realized R of a trade with a specified exit schedule? | `trade_path_targets` on a completed lifecycle |

Price-path targets and executed P&L use different inputs. When evaluating
a trade, use the actual modeled entry and exit prices, position size and
cost assumptions from your experiment.

### Features and future labels

Use separate objects for causal inputs and future-derived labels:

```python
from systematic_trading import features, targets

returns = features.returns(prices=bars["close"])
X = bars[["close"]].copy()
X["return"] = returns
X["volatility"] = features.rolling_volatility(
    returns=returns,
    window=20
)
X["vwap"] = features.vwap(
    price=bars["close"],
    volume=bars["volume"],
    window=20
)
y = targets.forward_return(
    prices=bars["close"],
    horizon=6
)
```

`features.returns()` keeps the complete index by default (`dropna=False`) and
never fills missing prices. Opting into `dropna=True` removes every missing
return row. Preserve the intended sampling grid before constructing horizons
or positional splits. An observation count does not measure elapsed clock time
across a gap.

`targets.forward_return()` compares the price at `t` with `t+horizon`. Missing
endpoints and a zero starting price produce NaN. Log returns require positive
endpoints. An interior missing price does not invalidate two available endpoints.
`targets.forward_return_from_returns()` instead requires every supplied return
from `t+1` through `t+horizon`: it compounds simple returns or sums log returns.
Neither function fills observations or drops the unavailable final horizon.

`targets.threshold_labels()` uses a strict `value > threshold` rule.
`targets.quantile_labels()` assigns 0 at or below `low_value`, 1 at or above
`high_value`, and NaN in between. Its arguments are numeric cutoffs, not quantile
probabilities. Fit cutoffs on a training fold and reuse them on validation/test
observations. No label function estimates thresholds from a full dataset.
Both return unnamed float32 Series and preserve missing observations.

The complete [features and targets example](examples/features_and_targets.py)
demonstrates training-only cutoff calibration and purged chronological folds.
It keeps targets outside `X` and reports usable label coverage without fitting a
model or asserting predictive performance.

### Regression and excursion labels

Regression labels compose supplied future returns with explicit scales:
`volatility_normalized_return`, `risk_adjusted_return`, `r_multiple_return`,
`mfe_mae_score` and `downside_adjusted_return`. Supply matching horizons and
units. A risk-adjusted label divides by future return volatility. An ATR-scaled
label divides by the decision-time fractional price scale `ATR / abs(price)`.
These labels do not simulate stops, costs, order fills or realized trades.

`future_mfe`, `future_mae` and `future_range` require complete high/low windows
from `t+1` through `t+horizon`. Short outcomes use entry-notional PnL
`1 - future_price / entry_price`. Favorable/adverse values are not clipped to
zero. Signed MFE favors the long excursion on equal magnitudes. Signed MAE
favors the downward excursion. MAE measures excursion from entry, independently
of any intervening peak. No public peak-to-trough drawdown target is implied.

`future_trend_slope` fits only future prices, requiring at least two observations.
It divides by the current absolute price by default. `future_path_efficiency`
uses the full path from `t` through `t+horizon`, with signed endpoint movement
by default. Flat paths produce NaN. These are labels and must stay outside `X`.

`excess_return` subtracts supplied benchmark forward returns. `residual_return`
subtracts `beta[t] * benchmark_forward_return`, without an intercept. Supply beta
estimated from information available by `t` or from training-only state. The
function keeps the supplied beta in double precision for the target calculation.

The [rolling and regression example](examples/rolling_and_regression.py) uses
synthetic observations, separate `X`/`y`, causal beta estimates and purged folds.

### Explicit first-touch barrier primitives

`targets.first_barrier_touch(high, low, upper=..., lower=..., tie_break=...,
open=None, start=0, stop=None, equal_distance="ambiguous", open_priority=False,
missing="raise")` searches a supplied path by position over `[start, stop)`.
stop defaults to path length. Neither bounds nor horizons are silently clipped.
The result's position is an absolute iloc position in the supplied Series.
Indices must match in order, including duplicate, unsorted or non-time labels.
Bounds must be finite and ordered. No OHLC schema or positive-price gate is imposed.

The immutable `BarrierTouch` contains `kind`, `position`, `price`, `ambiguous`
and `at_open`. The possible kinds are `upper`, `lower`, `ambiguous`,
`unavailable` and `none`. The `none` result has both position and price
set to `None`. Ambiguous or unavailable events retain a position with price
set to `None`.
A resolved simultaneous high/low touch keeps ambiguous=True. Reported price is
the bound, or an observed crossing open with opening priority. It is a numerical
outcome, not a guaranteed executable fill or a backtest trade result.

Tie handling is always explicit: upper, lower, ambiguous or closest_to_open.
`targets.resolve_barrier_tie` exposes the same operation for a known double touch.
Closest-to-open requires a supplied open and defaults to ambiguous on equal
distances. Choose an explicit equal_distance override to resolve it. Opening
priority is opt-in and evaluates observed opening crossings before high/low,
so a crossing open is sufficient even if later extrema are unavailable.

Nonfinite required path observations raise by default. Explicit missing="stop"
returns unavailable at the first incomplete row without skipping unknown history.
Only observations up to the first event are inspected by the search. Open values
are needed when supplying ordering evidence, not for an ordinary single range hit.
Empty intervals return none. The caller supplies entry timing, post-entry scan
bounds, barrier units and any intrabar subpath. No entry delay, side, volatility,
terminal-close outcome, threshold calibration, cost or eligibility policy is
inferred. When a supplied path is future-derived, its outcome belongs to labels
or ex-post evaluation, outside causal model inputs. Inputs are never mutated.
There is no filesystem/network I/O, hidden randomness or persistent state.

The [synthetic barrier example](examples/barrier_primitives.py) demonstrates exact
interval boundaries and unresolved ambiguity.

`targets.triple_barrier_outcomes(high, low, close, ...)` builds aligned labels
and numerical path statistics using the same first-touch kernel. Pass positive
upper/lower distances in price units or as fractions of the entry price. Distances
and side can be scalars or Series aligned to the decision grid. Their values at
the decision row are frozen for the event. Side 0 or missing skips that row.
Supply `entry_at`, `entry_delay`, `horizon` and a tie rule. The decision is at the
close of row t. A later open entry includes its bar in the scan. Close entry starts
at the following bar. Horizon counts scanned bars and must be available in full.
Timeout uses the last scanned close. An unavailable horizon or unresolved tie
produces no label. The output keeps every position on the decision grid.

`label` distinguishes upper (+1), lower (-1) and timeout (0). `side_label` orients
them as profit (+1) and stop (-1) for the supplied side. The result includes
nullable positional indices for entry/exit and `label_position` for purging.
Use the label no earlier than the end of that row, even when intrabar evidence
exists. Optional child high/low/open Series use a supplied `intrabar_parent`
Series of nondecreasing parent positions. Child rows are inspected only within
the first parent bar that touches both bounds. If the child path does not resolve
the order, the supplied tie rule applies. Missing required history cannot be
skipped. Explicit opening priority reports a crossing open as the outcome price.

Gross return is side * (exit/entry - 1). Gross R divides the oriented price
change by the supplied initial stop distance in price units. MFE and MAE in R
include entry, exit and completed bars before the exit touch. They omit the
unknown extrema of a touch bar. When child data resolves a double touch, only
completed children before the touch contribute. Timeout includes the full final
bar. These are gross outcomes and do not model sizing, costs or execution fills.
See the [triple-barrier label example](examples/barrier_labels.py) for a synthetic
next-open example. Keep all future-derived outcomes out of model inputs.

## Chronological model selection

A fold is a pair of positional index arrays. Take rows with `.iloc` on the
original decision grid. Keep `train_idx` as the source of truth when applying
embargo, since it can exclude positions inside the nominal training bounds.

| API | When to use it |
| --- | --- |
| `time_split_indices(n_samples, train_frac=0.7)` | One chronological holdout |
| `walk_forward_split_indices(...)` | Repeated chronological fits |
| `purged_walk_forward_split_indices(...)` | Repeated fits with a gap before each test and exclusions after earlier tests |
| `trim_train_indices_for_horizon(...)` | Trim an existing candidate array for a fixed forward horizon |
| `assert_no_forward_label_leakage(...)` | Check the final training positions for that fixed horizon |

`train_size` sets the first test start for walk-forward splits. The first
training set can be smaller after a purge. With `expanding=True`, each
candidate training interval starts at zero. With `expanding=False`, it uses
up to `train_size` rows before the purged boundary. `test_size` sets the
nominal test width. The final interval can be shorter. `step_size` defaults
to `test_size`, so test intervals advance without overlap. Smaller steps can
produce multiple predictions for one row. Choose a policy for overlapping
predictions before calculating coverage or metrics. Larger steps can leave
unscored gaps.

### Purge by the time a label becomes available

At test start `s`, a fixed-horizon label beginning at training position `t`
must satisfy `t + h < s`. Use `purge_bars=h` when its last required row is
exactly `t + h`.

For example, with 100 observations, `train_size=50`, `test_size=20`,
`purge_bars=5` and the default step, the first test is `[50, 70)` and the
first candidate training interval is `[0, 45)`. Training row 44 has a label
ending at 49. Row 45 has a label ending at 50 and is excluded.

Use the actual completion field for a variable-duration target.
`triple_barrier_outcomes` and `trade_path_targets` both let the caller retain
the relevant `label_position`. From any candidate `train_idx`, keep the
positions whose label exists and whose completion position is strictly
before the test start. If the source has a further publication delay, use
the actual availability boundary. Apply this filter on the original grid.

### Embargo on later training folds

For each test interval `[test_start, test_end)`, `embargo_bars` records
`[test_end, test_end + embargo_bars)` for exclusion from later training
arrays. For instance, a test ending at 70 with a two-row embargo excludes
positions 70 and 71 from later training arrays. Purge controls label
overlap before the current test. Embargo controls reuse of rows after an
earlier test. Inspect both rules when comparing results across experiments.

### Keep model selection inside the training boundary

Treat feature scaling, imputation, label cutoff estimation, feature
selection, hyperparameter selection, and calibration as fitted steps.
Construct their inputs from the permitted training positions for each
reported test window. Preserve evaluation rows with missing forecasts in
the output so that score coverage stays inspectable.

## Preprocessing and model fitting

The model API separates fitting from application. A fit returns an immutable
object that can be passed to later calculations or reused on new supplied
features. Match columns and their order before prediction. Model selection
code controls the training boundary.

### Standardization and forecast scores

`fit_standardizer(X_train, ddof=0)` estimates a per-column mean and
standard deviation from finite training rows. Columns must be unique, and
there must be more rows than `ddof`. A constant column gets scale one. A
constant value at its training mean then transforms to zero.

`transform_standardized(X, fitted)` applies `(X - centers) / scales` using
that frozen state. It preserves the supplied index and columns and carries
NaN forward. Infinite inputs and an incompatible column order raise.
`inverse=True` restores feature units using the same state.

If you want a bounded ranking score, `fit_forecast_scale(train_target)` fits a
positive sample standard deviation on at least two finite training targets.
`forecast_probability(forecasts, scale=...)` divides by that supplied scale,
clips the logits at ±25, and applies the sigmoid. An input of zero gives 0.5.
A score of 0.8 simply denotes that location on the chosen sigmoid scale.
Estimating event probabilities requires a calibration procedure and
evaluation on held-out events.

For a complete combination of the standardizer and ridge, run the
[first research exercise](#first-research-exercise).

### HAR design and explicit linear fitting

`features.har_design(values, windows=(5, 15, 60, 240), include_current=True)`
returns float64 `current`, then `mean_<window>` columns in the supplied order.
Each unique positive window counts observations and requires its full trailing
window. Duplicate windows are rejected. The function retains every supplied row,
including duplicate or unsorted index labels. It never sorts or fills. Nonfinite
values become missing. It does not infer a frequency, transform observations into
log variance, generate a target or reset across gaps.

`models.fit_ridge(X_train, y_train, alpha=1e-8, fit_intercept=True,
missing="raise")` minimizes squared error plus `alpha * sum(coefficients**2)`.
It computes in float64 using augmented least squares, with training-only
centering for an unpenalized intercept. `alpha=0` returns minimum-norm slopes
for rank-deficient features. No standardization, target shift, clipping, split
selection or availability inference occurs. `LinearFit` stores immutable tuples
of coefficients and feature labels, the intercept, retained training-row count,
alpha and intercept flag. It retains no mutable estimator or training arrays.

Training features and target must have identical indices in the same order,
including duplicate labels. Feature labels must be unique. Nonfinite training
inputs raise by default. `missing="drop"` explicitly selects complete pairs by
position, without realignment. At least one finite training row is required.
An empty feature set gives an intercept-only fit, or zero with
`fit_intercept=False`.

`models.predict_linear(X, fitted)` requires the exact fitted feature labels and
order, performs no fit, and returns a float64 Series named `prediction` in the
target's units. All rows remain. Rows with unavailable/nonfinite inputs or
nonfinite projections become NaN. It does not convert log variance into
volatility or apply a horizon multiplier.

The [HAR and linear example](examples/har_and_linear.py) uses synthetic supplied
observations, causal inputs and a separate five-observation future target. It
bounds each target's availability by the training cutoff on the original grid
**before** selecting finite training pairs. This demonstrates training boundaries,
not predictive performance. Researchers define their own target, horizon and
sampling timeline.

## Portfolio construction and risk

A portfolio experiment supplies asset returns and proposed weights. Use
the same asset order across exposures, covariance and accounting. A signed
weight of 0.5 means long half of equity and -0.5 means short half of equity.
For example, weights +0.6 and -0.4 have net exposure 0.2 and gross exposure
1.0. A per-asset position, a risk budget and a gross exposure limit
describe different constraints on that vector.

### Covariance and exposure sizing

`covariance_matrix(returns, ddof=1, min_observations=1, missing="pairwise")`
estimates covariance in squared return units. Asset labels stay in column
order. Nonfinite returns are missing. With `missing="pairwise"`, each matrix
entry uses its own finite pairs and denominator `n - ddof`. This can yield a
matrix that is not positive semidefinite. With `missing="complete"`, each
entry uses the same rows. Insufficient support gives NaN.

`rolling_covariance(returns, window=..., min_periods=..., step=1, lag=0)`
returns matrices keyed by zero-based decision positions, so duplicate
time labels do not collapse results. At decision position `t`, the last
included row is `t - lag`. The first position is
`lag + min_periods - 1`, and eligible observations in each estimate must meet
`min_periods`, which defaults to `window`. Input order defines the grid.

`portfolio_volatility(weights, covariance, periods_per_year=None)` consumes
an existing symmetric covariance matrix with both axes in the same order
as the signed weights. It returns the square root of the projected variance.
Optional square-root-of-time scaling uses the supplied periods per year.

`volatility_target_leverage(volatility, target_volatility=...)` divides a
target by a supplied volatility in the same units and horizon.
`risk_budget_exposure(stop_distance, risk_budget=...)` divides a fraction of
equity by a stop distance expressed as a fraction of entry price. Both accept
a scalar or a Series and an optional `max_leverage`. A nonpositive or
nonfinite denominator yields NaN. Direction, stops, fills and costs are chosen
by the caller. See the [synthetic example](examples/covariance_and_sizing.py).

### Portfolio weights and individual constraints

`weight_exposures(weights)` returns the signed sum and the sum of absolute
weights as `net_exposure` and `gross_exposure`. `weight_turnover(weights,
previous_weights)` sums the absolute changes in weights. It is two-sided,
so a move from +0.3 to -0.2 contributes 0.5. Weight vectors use finite
fractions of equity and unique asset labels. Both vectors in a turnover
calculation must have the same asset labels in the same order.

- `clip_weight_bounds` clips each weight between the supplied lower and upper bounds.
- `cap_gross_leverage` scales all weights by the same factor when gross exposure exceeds the cap.
- `cap_group_leverage` applies proportional scaling per capped group using the supplied mapping from original asset labels to groups.
- `cap_weight_turnover` interpolates from previous to proposed weights to satisfy the supplied turnover cap.
- `rebalance_net_exposure` adjusts the signed sum in proportion to the available headroom within the bounds. It raises if the target is unreachable within an absolute tolerance of 1e-10.

Each of these transformations applies its own constraint. The
[synthetic portfolio example](examples/covariance_and_sizing.py)
limits turnover after a proposed sign change and computes the resulting exposures.

### Joint weight projection and bar-based P&L

`project_weights` minimizes half the sum of squared deviations from the
proposed weights. The caller supplies per-asset bounds and any combination of
net exposure, gross leverage, group gross exposure and two-sided turnover
constraints. The SLSQP solver uses a linear formulation for absolute exposures
and verifies the returned weights to a tolerance of 1e-8. It raises when the
constraints are infeasible or the solver fails to find a feasible optimum.

`portfolio_pnl(weights, asset_returns, cost_per_turnover=0.0,
slippage_per_turnover=0.0, missing_return_policy="raise_if_exposed",
liquidate_at_end=False)` starts flat at unit equity. Both frames have the
same observation and asset axes. At row `t`, weights from row `t-1` earn
row `t` simple returns. Costs on the weight transition are charged at row
`t`. The result includes applied weights, turnover, gross and net returns,
costs, equity, and terminal exposure. Liquidation at the end includes the
final closing turnover. Net loss is limited to available equity and
accounting ends after bankruptcy.

Use an explicit missing-return rule when data are incomplete. The default
raises if an asset with a nonzero held weight has a missing return. `"raise"`
also checks assets with zero held weight, and `"fill_zero"` substitutes zero
for missing returns. `weight_transition_counts` counts resizes and rebalances
as well as entry and exit legs. A sign flip counts as two legs.

### Worked portfolio accounting example

One asset starts flat. At the end of row 0, the intended weight becomes
0.5. At row 1 the same weight stays in place. At row 2 the end-of-bar
weight becomes zero. Use a cost of 0.002 per unit of turnover, equivalent
to 20 basis points on a full unit change.

| Row | Asset return | Prior weight earning the return | End weight | Turnover | Gross | Cost | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0.0 | 0.5 | 0.5 | 0.000 | 0.001 | -0.001 |
| 1 | 0.04 | 0.5 | 0.5 | 0.0 | 0.020 | 0.000 | 0.020 |
| 2 | -0.02 | 0.5 | 0.0 | 0.5 | -0.010 | 0.001 | -0.011 |

With starting equity of 1, multiply `0.999 × 1.020 × 0.989` to get
`1.00777122`. The example makes the accounting lag visible. Entering a
weight at the end of row 2 would leave the gross return for row 2 unchanged.

```python
import numpy as np
import pandas as pd

from systematic_trading.portfolio import portfolio_pnl

weights = pd.DataFrame(data={"A": [0.5, 0.5, 0.0]})
asset_returns = pd.DataFrame(data={"A": [0.00, 0.04, -0.02]})
result = portfolio_pnl(
    weights=weights,
    asset_returns=asset_returns,
    cost_per_turnover=0.002
)
np.testing.assert_allclose(
    actual=result.net_returns.to_numpy(),
    desired=[-0.001, 0.020, -0.011]
)
assert np.isclose(a=result.equity.iloc[-1], b=1.00777122)
```

Use `portfolio_pnl` when the observations are return rows and the intended
positions are end-of-row weight vectors. Use the execution and trade tools
when the experiment needs a discrete fill record, entry price or intrabar
stop. A workflow can translate fills into positions and then aggregate
returns on its chosen grid, with one consistent accounting for costs.

### Historical tail risk

`historical_tail_risk(returns, confidence=...)` takes nonempty, finite
simple returns measured over one common horizon. It converts returns to
losses as `loss = -return`. VaR is the inverse empirical loss distribution
at the supplied confidence. Expected shortfall averages the worst
`1 - confidence` of sample mass, using a fractional observation if the
tail cuts through a sample. Loss magnitudes have the same units and
horizon as the supplied returns.

With four simple returns of -4%, -2%, +1% and +3%, the ascending losses
are -3%, -1%, +2% and +4%. At 75% confidence, VaR is the third sorted loss,
2%. The worst 25% contains one observation, so expected shortfall is 4%.
At confidence 62.5%, the worst 37.5% contains 1.5 observations. The expected
shortfall is `(0.04 + 0.5 × 0.02) / 1.5`, approximately 3.33%.

```python
import numpy as np
import pandas as pd

from systematic_trading.risk import historical_tail_risk

returns = pd.Series(data=[-0.04, -0.02, 0.01, 0.03])
tail = historical_tail_risk(
    returns=returns,
    confidence=0.75
)
assert np.isclose(a=tail.value_at_risk, b=0.02)
assert np.isclose(a=tail.expected_shortfall, b=0.04)
assert tail.observations == 4
```

## Execution and backtesting

Choose a simulation level to match the data you have.

| Data and question | Starting point |
| --- | --- |
| Bar positions and a signal's availability | `execution_window` describes which bar can fill the order and which bars are exposed |
| A quote or reference price | `execution_price` models the selected side of the quote and any adverse price adjustment |
| An already specified trade and OHLC path | `simulate_trade_lifecycle` evaluates supplied stop, target and partial-exit rules |
| A sequence of received book events | `replay_book` reconstructs price levels from snapshots and updates |
| One book and a quantity to execute | `estimate_book_fill` walks the displayed opposing levels inside the supplied limit |

For a decision at close 10 with a one-row delay and next-open execution,
the entry position is 11. If `holding_bars=3`, exposure is `[11, 14)`,
so bars 11, 12 and 13 can trigger exits. With a close entry at the same
entry position, exposure begins at 12 and comprises bars 12, 13 and 14.
Choose explicitly whether a shorter final interval is acceptable.

### Execution timing and transaction costs

`execution_window` uses zero-based positions on the supplied bar grid.
Specify when the decision is available, whether execution is at open or close,
and the row delay. An open entry is exposed on its own bar, while a close
entry starts exposure on the next bar. The result gives the entry and
half-open exposure interval. A decision at the close cannot fill at that
bar's open. If the fill or first exposed bar is unavailable, the function
returns `None`. A truncated exposure interval is returned only when
`allow_partial_horizon=True`.

`execution_price` uses ask for buy orders and bid for sell orders on a
supplied quote. Give both the quote and a reference price to offset the
reference by the corresponding half spread instead. Additional slippage is
an adverse price fraction. `turnover_cost` applies a linear charge to supplied
scalar or Series turnover, with all amounts expressed as fractions of equity.

`trade_pnl` starts from the supplied entry and exit prices and applies optional
per-side price slippage and commission on both legs. Use spread-adjusted
prices as inputs when modeling a spread. Gross return is measured relative to
those pre-slippage prices. The result separates commission, slippage drag and
net return. Optional `risk_distance` in price units enables R multiples with
denominator `size * risk_distance / entry_price`. The
[synthetic execution example](examples/execution_and_costs.py) composes the tools.

### Trade lifecycle on supplied bars

`simulate_trade_lifecycle` takes a supplied `ExecutionWindow`, OHLC arrays,
direction, entry price and initial stop. One R is the initial adverse price
distance. `StopLock` can move the stop to breakeven or lock profit after a
supplied R threshold. `TrailingStop` follows the favorable price extreme by
a supplied distance in R. Stop updates based on a bar's range become active
on the next bar. A full stop or target crossed at the open fills at the open.
For simultaneous intrabar stop and target touches, the caller chooses the
full-exit rule. The default favors the stop.

`PartialExit` closes a fraction of the original size at its trigger price,
at the close, or at the next open. The fractions can total up to one.
Each rule fills at most once, and the trade closes when the position is
exhausted. A full exit at the open takes precedence
over pending partials. If the trade stays open, pending partials and trigger
orders reached at the open can fill before the intrabar range is evaluated.
When a bar reaches only the full target, subsequent close and next-open
orders are canceled, and intrabar trigger orders can fill up to that target.
The final close of the exposure window closes any remaining quantity.
Excursions describe completed exposure bars.

The result contains immutable exit legs with positions, prices, fractions
and reasons, together with the original entry and risk distance. The
[synthetic lifecycle example](examples/trade_lifecycle.py) combines a trigger
partial with a trailing-stop gap.

### Targets from a completed trade lifecycle

`trade_path_targets(lifecycle, commission_per_turnover=0.0, entry_slippage=0.0,
exit_slippage=None)` reuses the fills and excursions from a single call to
`simulate_trade_lifecycle`. It returns gross and net realized R and
transaction cost in R. The initial stop distance fixes 1R. With a uniform
exit slippage rate, the fill-weighted exit price gives the same linear
return and turnover charge as the individual legs.

The target-before-stop label is 1 when the trade closes at the full take
profit and 0 when a stop, timeout or full liquidation through partials
ends the trade. With no full target configured, the label is `None`. MFE
and MAE combine the completed-bar excursions with executed exit prices.
The high and low of an intrabar exit bar can contain movements after the
exit and are excluded from the label. `label_position` is the final exit
row on the supplied grid. Use it for purging so training labels cannot
overlap the evaluation interval.

### Order-book replay and visible-depth fills

`replay_book` applies supplied `BookEvent` snapshots and absolute size
updates in receive order. A snapshot resets all the levels in the book. An update with zero
or negative size removes that price level. The result contains the book
after each event, with both sides sorted best price first. Choose the snapshot
that was available at the simulated decision or execution time.

`estimate_book_fill` walks the opposite side of that snapshot up to the
supplied quantity and an optional inclusive limit price. It returns fills by
level, remaining quantity, notional in quote currency and a size-weighted
average price. The result assumes immediate execution against displayed
depth and makes no estimate of queue position or latency.

### Worked visible-depth fill

Start with three ask levels, two within the limit. The update replaces the displayed quantity at
100.25 with two units. Buying four units with a limit of 100.50 fills two
at 100.25 and one at 100.50. Notional is 301.00 in quote-currency units,
the average is approximately 100.3333, and one unit remains unfilled.

```python
import math

from systematic_trading.backtesting import BookEvent, estimate_book_fill, replay_book

snapshots = replay_book(
    events=(
        BookEvent(
            kind="snapshot",
            bids=((100.00, 4.0),),
            asks=((100.25, 3.0), (100.50, 1.0), (101.00, 2.0)),
            sequence=50
        ),
        BookEvent(
            kind="update",
            asks=((100.25, 2.0),),
            sequence=51
        ),
    )
)
fill = estimate_book_fill(
    book=snapshots[-1],
    side="buy",
    quantity=4.0,
    limit_price=100.50
)
assert fill.levels == ((100.25, 2.0), (100.50, 1.0))
assert fill.filled_quantity == 3.0
assert fill.unfilled_quantity == 1.0
assert fill.notional == 301.0
assert math.isclose(a=fill.average_price, b=301.0 / 3.0)
```

Snapshots and updates are supplied in receive order. Sequence numbers, when
present, check nondecreasing update order after a snapshot. Locked or
crossed states raise. Select the book available at the simulation's
execution instant. An estimate consumes displayed quantity within that
calculation and leaves the snapshot available for inspection.

## Evaluation and visualization

Run forecast diagnostics on aligned observations and predictions. Run trading
metrics on returns from an explicit execution or portfolio accounting model.
Keep the sampling horizon and missing-value policy with every reported metric.

### Forecast diagnostics

`regression_metrics(y_true, y_pred)` requires identical indices and uses
pairs where both values are finite. Its result includes `evaluation_rows`,
MAE and RMSE in target units, MSE in squared target units, Pearson correlation,
R², mean prediction and mean target. Directional accuracy compares
`sign(y_true)` and `sign(y_pred)`, including an exact zero as its own sign.
Correlation needs nonconstant paired values. R² is reported when the
centered target sum of squares exceeds `1e-12`. Undefined metrics are
`None`. Compare forecast variants on the same scored rows.

`residual_autocorrelation(y_true, y_pred, lags=...)` uses actual minus
predicted. It shifts the original residual grid by each requested positive
row lag, then excludes missing pairs for that lag. If residuals at rows
3 and 5 exist and row 4 is missing, they are still two positions apart.
Undefined correlations are NaN. Strong residual dependence can motivate
further investigation of the temporal structure of the errors.

### Return and trading diagnostics

Returns are simple fractions. A return of `0.01` equals 1%, or 100 basis
points. Specify `periods_per_year` for the sampling grid of the returns. The
default of 252 applies a 252-observation annualization convention. It does not
derive a sample rate from timestamps.

| Tool | Calculation and boundary |
| --- | --- |
| `equity_curve_from_returns` | Compounds from 1. Missing return rows compound at zero return. A nonpositive or nonfinite return multiplier sends later equity to zero. |
| `drawdown_path`, `drawup_path` | Fractional moves relative to a running peak or trough, with optional initial reference. Drawdowns are usually negative. |
| `max_drawdown` | Minimum drawdown with the initial running peak floored at unit equity. |
| `annualized_return` | Raises compounded terminal capital to `periods_per_year / n_observed` and subtracts one. |
| `annualized_volatility` | Sample standard deviation times the square root of periods per year. |
| `sharpe_ratio` | Uses sample deviation and an annual risk-free rate converted to one observation by compounding. |
| `downside_volatility`, `sortino_ratio` | Shortfall against a per-observation minimum. Values above it contribute zero to the shortfall mean square. |
| `calmar_ratio` | Annualized return divided by the magnitude of maximum drawdown, with zero for no negative drawdown. |
| `profit_factor` | Sum of positive observations divided by the absolute sum of negative observations. Aggregate into per-trade returns first if you want trade-level profit factor. |
| `hit_rate` | Fraction of positive observations among nonzero, nonmissing observations. The unit of observation is whatever was supplied. |
| `turnover_stats` | Mean and total of supplied turnover across nonmissing observations. |
| `cost_attribution` | Compares compounded gross and net return and sums the supplied charges. When gross returns are omitted, gross is reconstructed by outer-aligning net plus costs and using zero for missing counterparts. |

Use the same index when you compare multiple cost scenarios.
`stress_transaction_costs(gross_returns, costs, multiplier=...)` returns the
supplied gross return, scaled charge, and net return on that grid. Choose
nonnegative charges and a nonnegative multiplier. A multiplier of two
doubles the supplied charge. A missing gross return or missing cost leaves
the net return missing. This scenario keeps the realized gross path fixed.

### Read the figures with the accounting assumptions in view

`equity_drawdown_figure`, `positions_turnover_figure` and
`returns_distribution_figure` return Plotly-compatible dictionaries.
A caller with Plotly installed can pass one to `plotly.graph_objects.Figure`
and choose where to render or save it. Supply aligned positions and
turnover series. The equity figure accepts a precomputed drawdown or uses
the shared running-peak calculation. The histogram reports observation
counts per bin.

## Example catalog

Run these scripts from the repository root after installation. They generate their own synthetic inputs.

| Script | What it demonstrates |
| --- | --- |
| [`research_basics.py`](examples/research_basics.py) | Four indicators, chronological folds and descriptive return metrics. |
| [`features_and_targets.py`](examples/features_and_targets.py) | Causal features, forward returns and training-only cutoffs. |
| [`time_and_alignment.py`](examples/time_and_alignment.py) | Time zones, elapsed time, clock encodings and delayed publication. |
| [`gaps_and_transforms.py`](examples/gaps_and_transforms.py) | Gap records, continuity and stateless transforms. |
| [`rolling_and_regression.py`](examples/rolling_and_regression.py) | Rolling moments, beta residuals and future path labels. |
| [`statistical_and_cycles.py`](examples/statistical_and_cycles.py) | Filters, volatility estimators, cycle measures and entropy. |
| [`composing_tools.py`](examples/composing_tools.py) | Reuse supplied EMAs and the combined MESA calculation. |
| [`events_and_paths.py`](examples/events_and_paths.py) | Event counts, confirmed extrema and drawdown paths. |
| [`flow_and_volume.py`](examples/flow_and_volume.py) | Trade flow, quote-book flow and VPIN. |
| [`quotes_and_candles.py`](examples/quotes_and_candles.py) | Spread, candle geometry and pressure-based volume proxies. |
| [`variation_and_persistence.py`](examples/variation_and_persistence.py) | Realized variation, semivariance and half-life. |
| [`order_book_tools.py`](examples/order_book_tools.py) | Depth, share, imbalance and microprice from supplied levels. |
| [`har_and_linear.py`](examples/har_and_linear.py) | HAR features and a ridge fit with a forward training cutoff. |
| [`state_space_filters.py`](examples/state_space_filters.py) | Causal state estimates with supplied process and observation variance. |
| [`measurements_and_changes.py`](examples/measurements_and_changes.py) | OHLC measurements, uncertainty scaling and segmented smoothing. |
| [`barrier_primitives.py`](examples/barrier_primitives.py) | First-touch bounds and ambiguous intrabar order. |
| [`barrier_labels.py`](examples/barrier_labels.py) | Aligned next-open triple-barrier outcomes. |
| [`covariance_and_sizing.py`](examples/covariance_and_sizing.py) | Covariance, leverage, stop-distance sizing and turnover. |
| [`execution_and_costs.py`](examples/execution_and_costs.py) | Entry position, quoted execution and trade return components. |
| [`trade_lifecycle.py`](examples/trade_lifecycle.py) | Partial fills, trailing stops and realized path targets. |
| [`hilbert_endpoint.py`](examples/hilbert_endpoint.py) | Trailing phase and frequency with the `signal` extra. |

## Public API index

Import each name using its section's module path. Follow the source link
for the function signature, defaults or result fields. The optional Hilbert
tool uses its own import path.

### `systematic_trading.data`

| Name | Purpose | Source |
| --- | --- | --- |
| `align_asof` | Select the latest whole source row available at each target timestamp. | [Source](src/systematic_trading/data/alignment.py#L59) |
| `AsOfAlignment` | Independent values and match metadata on the exact supplied target index. | [Source](src/systematic_trading/data/alignment.py#L13) |
| `convert_timezone` | Return timestamps in ``timezone``, preserving order, name and storage unit. | [Source](src/systematic_trading/data/time.py#L38) |
| `elapsed_time` | Return float64 target-minus-reference durations, paired by position. | [Source](src/systematic_trading/data/time.py#L114) |
| `gap_diagnostics` | Measure elapsed intervals and continuity against explicit numerical inputs. | [Source](src/systematic_trading/data/gaps.py#L107) |
| `GapDiagnostics` | Numerical intervals and counters. No market calendar or quality verdict. | [Source](src/systematic_trading/data/gaps.py#L14) |
| `hour_interval_mask` | Return bool membership in a half-open interval on the supplied local clock. | [Source](src/systematic_trading/data/time.py#L159) |

### `systematic_trading.features`

| Name | Purpose | Source |
| --- | --- | --- |
| `adx` | Return Wilder-smoothed +DI, -DI and ADX columns on the supplied bar index. | [Source](src/systematic_trading/features/trend.py#L14) |
| `affine` | Apply scale * value + offset to numeric observations. Return float32. | [Source](src/systematic_trading/features/transforms.py#L18) |
| `atr` | Smooth true range using the requested ATR method and window, preserving the input bar index. | [Source](src/systematic_trading/features/volatility.py#L47) |
| `atr_fraction` | Return ATR / price in fractional units. Zero prices become NaN, without filling. | [Source](src/systematic_trading/features/normalizations.py#L281) |
| `atr_scaled_distance` | Return (base-reference)/ATR as float32. Mask \|ATR\| <= eps and nonfinite inputs. | [Source](src/systematic_trading/features/normalizations.py#L249) |
| `autocorrelation_periodogram` | Trailing positive-autocorrelation-squared period estimate and maximum correlation power. | [Source](src/systematic_trading/features/cycles.py#L79) |
| `bars_since_event` | Count rows since an event, with NaN before the first available event. | [Source](src/systematic_trading/features/events.py#L31) |
| `between_flag` | Return int8 membership in the supplied interval with explicit boundary inclusion. | [Source](src/systematic_trading/features/transforms.py#L150) |
| `bollinger_bands` | Return trailing mean, upper/lower bands, relative width and percent B. | [Source](src/systematic_trading/features/bands.py#L9) |
| `book_depth` | Return float64 depth totals, bid share and signed imbalance together. | [Source](src/systematic_trading/features/order_book.py#L60) |
| `book_flow_components` | Return float64 signed_flow and total_flow from successive top-of-book quotes. | [Source](src/systematic_trading/features/flow.py#L118) |
| `candle_geometry` | Return raw range/body/wicks, their ratios, close_location and pressure. | [Source](src/systematic_trading/features/candles.py#L48) |
| `center_of_gravity` | Return the negative weighted-price sum divided by the window price sum. | [Source](src/systematic_trading/features/cycles.py#L154) |
| `confirmed_extrema` | Return high_event, low_event, high_price and low_price at confirmation time. | [Source](src/systematic_trading/features/extrema.py#L55) |
| `crossing_flag` | Return int8 crossings of a threshold using the current and previous observations. | [Source](src/systematic_trading/features/transforms.py#L182) |
| `cusum_scores` | Return float64 positive/negative tanh-scaled CUSUM scores. | [Source](src/systematic_trading/features/events.py#L155) |
| `cyber_cycle` | Extract a recursive cycle from four-point smoothed prices. | [Source](src/systematic_trading/features/cycles.py#L238) |
| `cyclical_encoding` | Encode supplied values as float64 sin/cos with an explicit positive period. | [Source](src/systematic_trading/features/transforms.py#L400) |
| `decycler` | Remove the recursive two-pole high-pass component from prices. | [Source](src/systematic_trading/features/filters.py#L26) |
| `decycler_oscillator` | Return 100 * (fast decycler - slow decycler) / current price. | [Source](src/systematic_trading/features/filters.py#L85) |
| `difference` | Return float32 current-minus-reference or a periods-row difference. | [Source](src/systematic_trading/features/transforms.py#L359) |
| `dominant_cycle_period` | Return the smoothed MESA period estimate in observation counts. | [Source](src/systematic_trading/features/cycles.py#L271) |
| `dominant_cycle_phase` | Return causal MESA phase in degrees by default, or radians. | [Source](src/systematic_trading/features/cycles.py#L317) |
| `efficiency_ratio` | Return float64 trailing displacement/path efficiency on the supplied index. | [Source](src/systematic_trading/features/efficiency.py#L99) |
| `ema` | Return the exponentially weighted mean of a price Series using pandas ewm. span controls decay and adjust selects normalized weights versus recursive calculation. Preserve the index and name the output from the input Series. | [Source](src/systematic_trading/features/moving_averages.py#L12) |
| `even_better_sinewave` | Normalize smoothed high-pass prices by trailing root mean power. | [Source](src/systematic_trading/features/cycles.py#L395) |
| `event_pulses` | Return boolean false-to-true pulses, treating missing/initial prior state as False. | [Source](src/systematic_trading/features/events.py#L59) |
| `ewm_mean` | Return a float64 EWM mean of a supplied Series or DataFrame. | [Source](src/systematic_trading/features/moving_averages.py#L194) |
| `ewma_volatility` | Exponentially weighted standard deviation of supplied one-period returns. | [Source](src/systematic_trading/features/volatility.py#L129) |
| `fama` | Return the following adaptive moving average driven by MAMA. | [Source](src/systematic_trading/features/cycles.py#L450) |
| `fisher_transform` | Recursively transform trailing min/max normalized prices with a log ratio. | [Source](src/systematic_trading/features/cycles.py#L524) |
| `frama` | Return frama, alpha and dimension float64 columns on the supplied index. | [Source](src/systematic_trading/features/cycles.py#L627) |
| `garman_klass_volatility` | Trailing Garman-Klass OHLC volatility in per-observation log-return units. | [Source](src/systematic_trading/features/volatility.py#L432) |
| `har_design` | Return float64 current/trailing-mean inputs without fitting or labeling. | [Source](src/systematic_trading/features/har.py#L37) |
| `homodyne_discriminator` | Return the MESA homodyne period estimate in observation counts. | [Source](src/systematic_trading/features/cycles.py#L689) |
| `hurst_exponent` | Trailing log-lag/std-of-differences Hurst estimate, clipped to [0, 1]. | [Source](src/systematic_trading/features/statistics.py#L96) |
| `instantaneous_trendline` | Return trendline and trigger float64 columns in price units. | [Source](src/systematic_trading/features/cycles.py#L762) |
| `inverse_fisher_transform` | Return tanh(scale * value), optionally after trailing min/max normalization. | [Source](src/systematic_trading/features/cycles.py#L825) |
| `kalman_local_linear` | Filter supplied level observations with a damped local-linear state. | [Source](src/systematic_trading/features/state_space.py#L319) |
| `kalman_mean_reverting` | Filter a scalar state toward a supplied baseline, in observation units. | [Source](src/systematic_trading/features/state_space.py#L442) |
| `katz_fractal_dimension` | Trailing Katz dimension using this implementation's row/price geometry. | [Source](src/systematic_trading/features/statistics.py#L196) |
| `lag` | Lag supplied observations by a nonnegative row count, without sorting or dropping. | [Source](src/systematic_trading/features/transforms.py#L213) |
| `lagged_return` | Return a trailing price change over periods observations without filling gaps. | [Source](src/systematic_trading/features/returns.py#L97) |
| `laguerre_rsi` | Return the four-stage Laguerre gain/loss oscillator with smoothing gamma. | [Source](src/systematic_trading/features/cycles.py#L924) |
| `log_transform` | Return log(value + offset) as float32 where value + offset > eps. | [Source](src/systematic_trading/features/transforms.py#L230) |
| `macd` | Return MACD, its EMA signal line and their difference in price units. | [Source](src/systematic_trading/features/trend.py#L71) |
| `macd_from_ema` | Return macd, signal and histogram from supplied, identically indexed EMAs. | [Source](src/systematic_trading/features/trend.py#L178) |
| `mama` | Return the MESA adaptive moving average in supplied price units. | [Source](src/systematic_trading/features/cycles.py#L972) |
| `mesa_components` | Compute period, smooth_period, phase, delta_phase, alpha, mama and fama once. | [Source](src/systematic_trading/features/cycles.py#L1034) |
| `mfi` | Return trailing Money Flow Index from aligned high, low, close and volume. | [Source](src/systematic_trading/features/volume.py#L10) |
| `microprice` | Return float64 opposite-size-weighted top-of-book price on the input index. | [Source](src/systematic_trading/features/quotes.py#L171) |
| `ohlc_variance_components` | Return float64 per-bar log-return variance measurements and log range. | [Source](src/systematic_trading/features/volatility.py#L278) |
| `parkinson_volatility` | Trailing Parkinson high/low volatility in per-observation log-return units. | [Source](src/systematic_trading/features/volatility.py#L371) |
| `path_efficiency` | Return float32 trailing displacement/path length on raw or log prices. | [Source](src/systematic_trading/features/statistics.py#L327) |
| `permutation_entropy` | Trailing ordinal-pattern entropy in nats, optionally divided by log(order!). | [Source](src/systematic_trading/features/entropy.py#L185) |
| `ppo` | Return fractional PPO, its EMA signal line and their difference. | [Source](src/systematic_trading/features/trend.py#L102) |
| `ppo_from_ema` | Return ppo, signal and histogram from supplied, identically indexed EMAs. | [Source](src/systematic_trading/features/trend.py#L208) |
| `price_momentum` | Return price / price.shift(window) - 1 as a fractional price change. | [Source](src/systematic_trading/features/momentum.py#L82) |
| `product` | Multiply supplied Series and finite scale using pandas label alignment. | [Source](src/systematic_trading/features/transforms.py#L266) |
| `quote_metrics` | Return float64 mid, spread_absolute, spread_fraction and spread_bps together. | [Source](src/systematic_trading/features/quotes.py#L86) |
| `quote_midpoint` | Return float64 (bid+ask)/2 on the supplied, identical indices. | [Source](src/systematic_trading/features/quotes.py#L66) |
| `range_position` | Position current values within trailing high/low extrema. Complete window, float32. | [Source](src/systematic_trading/features/normalizations.py#L322) |
| `ratio` | Divide numerator by denominator + offset, then subtract the supplied scalar. | [Source](src/systematic_trading/features/transforms.py#L308) |
| `realized_semivariance` | Return float64 positive/negative zero-centered second moments and imbalance. | [Source](src/systematic_trading/features/variation.py#L113) |
| `realized_variation_components` | Return realized variance/volatility, bipower, jump variation and jump share. | [Source](src/systematic_trading/features/variation.py#L159) |
| `reciprocal` | Return reciprocal as float32, masking absolute denominators <= eps. | [Source](src/systematic_trading/features/transforms.py#L330) |
| `relative_volume` | Return float32 relative_volume and optional zscore columns on the full index. | [Source](src/systematic_trading/features/normalizations.py#L455) |
| `return_momentum` | Sum supplied returns over a complete trailing window of observations. | [Source](src/systematic_trading/features/momentum.py#L103) |
| `returns` | Compute fractional simple returns or log price ratios without filling gaps. | [Source](src/systematic_trading/features/returns.py#L11) |
| `rising_flag` | Return int8 one when current value exceeds its periods-row lag. | [Source](src/systematic_trading/features/transforms.py#L125) |
| `rms` | Return trailing root mean square as float32 on the original index. | [Source](src/systematic_trading/features/rolling.py#L336) |
| `robust_zscore` | Standardize against trailing median and scaled MAD, lagged one row by default. | [Source](src/systematic_trading/features/normalizations.py#L388) |
| `roc` | Return fractional rate of change over a positive integer observation lag. | [Source](src/systematic_trading/features/momentum.py#L123) |
| `rolling_autocorrelation` | Compute causal rolling correlation between a series and its lag. | [Source](src/systematic_trading/features/statistics.py#L254) |
| `rolling_beta_residual` | Return float32 residual, beta and alpha columns from trailing OLS moments. | [Source](src/systematic_trading/features/normalizations.py#L419) |
| `rolling_clip` | Clip current values to trailing quantile bounds lagged one row by default. | [Source](src/systematic_trading/features/rolling.py#L226) |
| `rolling_count` | Count nonmissing numeric observations in trailing row windows, as float32. | [Source](src/systematic_trading/features/rolling.py#L527) |
| `rolling_extrema` | Flag current extrema against the previous full window, excluding current data. | [Source](src/systematic_trading/features/statistics.py#L424) |
| `rolling_flow_imbalance` | Sum supplied signed flow, optionally dividing by the full-window total flow. | [Source](src/systematic_trading/features/flow.py#L180) |
| `rolling_linear_regression` | Return trailing OLS slope, intercept and R² as three float32 Series. | [Source](src/systematic_trading/features/rolling.py#L296) |
| `rolling_max_drawdown` | Return worst value/running-peak - 1 within each full finite trailing window. | [Source](src/systematic_trading/features/path.py#L63) |
| `rolling_max_drawup` | Return largest value/running-trough - 1 within a complete finite window. | [Source](src/systematic_trading/features/path.py#L82) |
| `rolling_mean` | Average supplied observations over a trailing window, returning float32. | [Source](src/systematic_trading/features/rolling.py#L81) |
| `rolling_mean_reversion` | Fit delta(y[t])=alpha+beta*y[t-1] in complete trailing windows. Return phi=1+beta. | [Source](src/systematic_trading/features/statistics.py#L611) |
| `rolling_percent_rank` | Rank current values against a trailing window, returning float32 on [0, 1]. | [Source](src/systematic_trading/features/normalizations.py#L357) |
| `rolling_stat` | Compute a trailing numeric statistic after a nonnegative input shift. Return float32. | [Source](src/systematic_trading/features/rolling.py#L459) |
| `rolling_std` | Return trailing standard deviation as float32, with population ddof=0 by default. | [Source](src/systematic_trading/features/rolling.py#L131) |
| `rolling_sum` | Sum supplied observations over a trailing window. Return float32 on the full index. | [Source](src/systematic_trading/features/rolling.py#L31) |
| `rolling_trend_correlation` | Correlate each complete finite trailing window with supplied numeric positions. | [Source](src/systematic_trading/features/statistics.py#L685) |
| `rolling_volatility` | Trailing standard deviation of supplied one-period returns. | [Source](src/systematic_trading/features/volatility.py#L102) |
| `rolling_zscore` | Standardize current values using trailing mean/std lagged one row by default. | [Source](src/systematic_trading/features/rolling.py#L185) |
| `roofing_filter` | Apply a two-pole high-pass filter followed by a two-pole low-pass filter. | [Source](src/systematic_trading/features/filters.py#L159) |
| `rsi` | Return RSI on [0, 100] from smoothed gains and losses. | [Source](src/systematic_trading/features/momentum.py#L16) |
| `sample_entropy` | Return trailing sample entropy using the preserved order-2/order-3 counts. | [Source](src/systematic_trading/features/entropy.py#L255) |
| `scaled_change` | Return float64 positional change/(supplied scale+epsilon), named scaled_change. | [Source](src/systematic_trading/features/changes.py#L175) |
| `schaff_trend_cycle` | Return Schaff Trend Cycle on [0, 100] from two stochastic/EMA stages. | [Source](src/systematic_trading/features/momentum.py#L148) |
| `shannon_entropy` | Trailing histogram entropy in nats, optionally divided by log(bins). | [Source](src/systematic_trading/features/entropy.py#L74) |
| `signed_run_lengths` | Return float64 positive/negative run counts on the unchanged index. | [Source](src/systematic_trading/features/events.py#L140) |
| `sinewave_indicator` | Return sine and lead_sine float64 columns from causal MESA phase. | [Source](src/systematic_trading/features/cycles.py#L1009) |
| `slope` | Fit a trailing linear slope against row positions and return float32. | [Source](src/systematic_trading/features/rolling.py#L383) |
| `sma` | Return a trailing arithmetic mean of the supplied price Series. | [Source](src/systematic_trading/features/moving_averages.py#L41) |
| `standardized_change` | Return float64 change, change_std and change_z using supplied uncertainties. | [Source](src/systematic_trading/features/changes.py#L58) |
| `stochastic_d` | Return the complete-window trailing mean of a supplied stochastic %K Series. | [Source](src/systematic_trading/features/momentum.py#L322) |
| `stochastic_k` | Return trailing stochastic %K on [0, 100] using aligned close/high/low. | [Source](src/systematic_trading/features/momentum.py#L279) |
| `stochastic_rsi` | Return smoothed stochastic RSI K and D columns on [0, 1]. | [Source](src/systematic_trading/features/momentum.py#L343) |
| `supersmoother` | Apply the two-pole recursive SuperSmoother to supplied prices. | [Source](src/systematic_trading/features/filters.py#L211) |
| `threshold_flag` | Compare current observations using gt/ge/lt/le/eq/ne, optionally in absolute value. | [Source](src/systematic_trading/features/transforms.py#L85) |
| `trade_flow_components` | Return float64 signed_flow=buy-sell and total_flow=buy+sell on the input index. | [Source](src/systematic_trading/features/flow.py#L35) |
| `trend_slope_volatility` | Return float64 slope, volatility and fractional-slope/volatility ratio columns. | [Source](src/systematic_trading/features/volatility.py#L654) |
| `true_range` | Return the row-wise maximum of high-low, absolute high-minus-previous-close, and absolute low-minus-previous-close. | [Source](src/systematic_trading/features/volatility.py#L19) |
| `twap` | Return the equally weighted trailing mean of supplied price observations. | [Source](src/systematic_trading/features/moving_averages.py#L115) |
| `variance_ratio_components` | Return full-precision window variances and Var(horizon)/(horizon*Var(one)). | [Source](src/systematic_trading/features/statistics.py#L500) |
| `vol_normalized_momentum` | Divide a complete-window return sum by supplied volatility plus eps. | [Source](src/systematic_trading/features/momentum.py#L427) |
| `volatility_of_volatility` | Trailing population standard deviation of supplied volatility, in the same units. | [Source](src/systematic_trading/features/volatility.py#L583) |
| `volatility_scaled_return` | Return supplied returns / volatility as float32, masking \|volatility\| <= eps. | [Source](src/systematic_trading/features/normalizations.py#L296) |
| `volume_from_pressure` | Return signed/buy/sell volume proxies and normalized_flow_proxy from pressure. | [Source](src/systematic_trading/features/flow.py#L353) |
| `volume_over_atr` | Divide supplied volume by supplied ATR using pandas index alignment. | [Source](src/systematic_trading/features/volume.py#L82) |
| `volume_zscore` | Standardize current volume within a complete trailing window, including itself. | [Source](src/systematic_trading/features/volume.py#L62) |
| `vpin` | Return float64 volume imbalance from supplied signed and total trade volumes. | [Source](src/systematic_trading/features/flow.py#L298) |
| `vwap` | Return rolling sum(price * volume) / sum(volume) for supplied observations. | [Source](src/systematic_trading/features/volume.py#L98) |
| `wilder_smooth` | Classic Wilder smoothing with an initial ``window``-observation SMA seed. | [Source](src/systematic_trading/features/moving_averages.py#L73) |
| `yang_zhang_volatility` | Trailing Yang-Zhang OHLC volatility with sample overnight/open-close variance. | [Source](src/systematic_trading/features/volatility.py#L526) |
| `zscore_momentum` | Standardize current prices against their unshifted trailing mean/population std. | [Source](src/systematic_trading/features/statistics.py#L235) |

### `systematic_trading.targets`

| Name | Purpose | Source |
| --- | --- | --- |
| `BarrierTouch` | Immutable first event: kind, absolute iloc position and numerical touch price. | [Source](src/systematic_trading/targets/barriers.py#L16) |
| `downside_adjusted_return` | Subtract penalty_lambda * abs(MAE) from supplied directional future returns. | [Source](src/systematic_trading/targets/scaling.py#L130) |
| `excess_return` | Subtract benchmark forward return from asset forward return on identical indices. | [Source](src/systematic_trading/targets/benchmark.py#L23) |
| `first_barrier_touch` | Scan [start, stop) by position for the first inclusive fixed-bound touch. | [Source](src/systematic_trading/targets/barriers.py#L325) |
| `forward_return` | Return price[t+horizon] / price[t] - 1, or its log ratio. | [Source](src/systematic_trading/targets/returns.py#L16) |
| `forward_return_from_returns` | Aggregate one-period returns from t+1 through t+horizon into a label. | [Source](src/systematic_trading/targets/returns.py#L44) |
| `future_mae` | Return fractional adverse excursion from entry over complete future bars. | [Source](src/systematic_trading/targets/excursions.py#L113) |
| `future_mfe` | Return fractional favorable excursion over bars t+1 through t+horizon. | [Source](src/systematic_trading/targets/excursions.py#L75) |
| `future_path_efficiency` | Divide endpoint movement by total absolute movement over t..t+horizon. | [Source](src/systematic_trading/targets/path.py#L123) |
| `future_range` | Return future max(high)-min(low), normalized by price, volatility, or neither. | [Source](src/systematic_trading/targets/excursions.py#L226) |
| `future_realized_volatility` | Return standard deviation of returns[t+1:t+horizon+1] as a label at t. | [Source](src/systematic_trading/targets/volatility.py#L18) |
| `future_trend_slope` | Fit slope on future prices t+1..t+horizon, requiring at least two observations. | [Source](src/systematic_trading/targets/path.py#L95) |
| `mfe_mae_score` | Return MFE/abs(MAE), or MFE-abs(MAE) in difference mode, on aligned labels. | [Source](src/systematic_trading/targets/excursions.py#L168) |
| `quantile_labels` | Label values <= low_value as 0 and >= high_value as 1. | [Source](src/systematic_trading/targets/labels.py#L67) |
| `r_multiple_return` | Scale supplied future returns by atr_multiple * volatility/abs(price). | [Source](src/systematic_trading/targets/scaling.py#L82) |
| `residual_return` | Return asset_forward-beta[t]*benchmark_forward without an intercept term. | [Source](src/systematic_trading/targets/benchmark.py#L42) |
| `resolve_barrier_tie` | Resolve a known double touch using an explicitly supplied convention. | [Source](src/systematic_trading/targets/barriers.py#L287) |
| `risk_adjusted_return` | Divide supplied future returns by supplied future return std. This is a label. | [Source](src/systematic_trading/targets/scaling.py#L52) |
| `threshold_labels` | Label nonmissing values as 1 strictly above threshold and 0 otherwise. | [Source](src/systematic_trading/targets/labels.py#L43) |
| `trade_path_targets` | Derive ex-post targets from a completed trade lifecycle. | [Source](src/systematic_trading/targets/trade_path.py#L40) |
| `TradePathTargets` | Realized return in R, target-first label and excursion targets. | [Source](src/systematic_trading/targets/trade_path.py#L23) |
| `triple_barrier_outcomes` | Return fixed triple-barrier labels, timing and gross path statistics at t. | [Source](src/systematic_trading/targets/barrier_labels.py#L258) |
| `volatility_normalized_return` | Divide supplied future returns by volatility/abs(price) observed at decision time. | [Source](src/systematic_trading/targets/scaling.py#L20) |

### `systematic_trading.model_selection`

| Name | Purpose | Source |
| --- | --- | --- |
| `assert_no_forward_label_leakage` | Ensure train indices are safe for forward labels of length ``target_horizon``. | [Source](src/systematic_trading/model_selection/splits.py#L283) |
| `purged_walk_forward_split_indices` | Build chronological folds with a pre-test purge and exclusions for embargo intervals recorded after earlier tests. | [Source](src/systematic_trading/model_selection/splits.py#L143) |
| `time_split_indices` | Return one chronological train/test split using floor(n_samples * train_frac) as the boundary. | [Source](src/systematic_trading/model_selection/splits.py#L77) |
| `TimeSplit` | Represent one chronological train/test fold with both scalar boundaries and the exact numpy indices used by the time-aware evaluation routines. | [Source](src/systematic_trading/model_selection/splits.py#L10) |
| `trim_train_indices_for_horizon` | Trim training indices so forward-looking labels cannot overlap the test window. | [Source](src/systematic_trading/model_selection/splits.py#L252) |
| `walk_forward_split_indices` | Build expanding or rolling chronological folds with the requested train, test, step, and fold limits. | [Source](src/systematic_trading/model_selection/splits.py#L118) |

### `systematic_trading.models`

| Name | Purpose | Source |
| --- | --- | --- |
| `fit_forecast_scale` | Return the sample standard deviation of supplied finite training targets. | [Source](src/systematic_trading/models/preprocessing.py#L184) |
| `fit_ridge` | Fit squared error + alpha*sum(coefficient**2), without penalizing intercept. | [Source](src/systematic_trading/models/linear.py#L161) |
| `fit_standardizer` | Fit per-column mean and standard deviation on supplied training rows. | [Source](src/systematic_trading/models/preprocessing.py#L60) |
| `forecast_probability` | Apply a fixed sigmoid to forecasts divided by a supplied positive scale. | [Source](src/systematic_trading/models/preprocessing.py#L210) |
| `LinearFit` | Immutable fitted values: coefficients follow feature_names exactly. | [Source](src/systematic_trading/models/linear.py#L14) |
| `predict_linear` | Project supplied features with a fixed LinearFit, retaining every row. | [Source](src/systematic_trading/models/linear.py#L228) |
| `Standardizer` | Immutable training feature moments in the original feature order. | [Source](src/systematic_trading/models/preprocessing.py#L16) |
| `transform_standardized` | Apply or invert a supplied training fit without estimating new moments. | [Source](src/systematic_trading/models/preprocessing.py#L104) |

### `systematic_trading.portfolio`

| Name | Purpose | Source |
| --- | --- | --- |
| `cap_gross_leverage` | Scale weights proportionally to limit their total gross exposure. | [Source](src/systematic_trading/portfolio/constraints.py#L187) |
| `cap_group_leverage` | Limit gross exposure independently for each supplied group. | [Source](src/systematic_trading/portfolio/constraints.py#L219) |
| `cap_weight_turnover` | Limit two-sided turnover by interpolating between two weight vectors. | [Source](src/systematic_trading/portfolio/constraints.py#L258) |
| `clip_weight_bounds` | Clip each asset weight independently to a closed interval. | [Source](src/systematic_trading/portfolio/constraints.py#L155) |
| `covariance_matrix` | Estimate the covariance between each pair of supplied asset returns. | [Source](src/systematic_trading/portfolio/covariance.py#L117) |
| `portfolio_pnl` | Account for a supplied sequence of end-of-bar portfolio weights. | [Source](src/systematic_trading/portfolio/accounting.py#L256) |
| `portfolio_volatility` | Project supplied asset covariance onto a fixed weight vector. | [Source](src/systematic_trading/portfolio/covariance.py#L243) |
| `PortfolioPnL` | Bar-level return components and terminal state from unit initial equity. | [Source](src/systematic_trading/portfolio/accounting.py#L19) |
| `project_weights` | Find the closest weight vector satisfying all supplied constraints. | [Source](src/systematic_trading/portfolio/projection.py#L255) |
| `rebalance_net_exposure` | Adjust total signed exposure within uniform per-asset bounds. | [Source](src/systematic_trading/portfolio/constraints.py#L300) |
| `rolling_covariance` | Estimate a covariance matrix at each selected decision position. | [Source](src/systematic_trading/portfolio/covariance.py#L164) |
| `weight_exposures` | Measure the signed and absolute exposures of a weight vector. | [Source](src/systematic_trading/portfolio/weights.py#L101) |
| `weight_transition_counts` | Count asset changes, rebalances and entry/exit legs over a weight path. | [Source](src/systematic_trading/portfolio/accounting.py#L345) |
| `weight_turnover` | Calculate two-sided turnover between two supplied weight vectors. | [Source](src/systematic_trading/portfolio/weights.py#L124) |

### `systematic_trading.risk`

| Name | Purpose | Source |
| --- | --- | --- |
| `historical_tail_risk` | Calculate empirical VaR and expected shortfall in loss units. | [Source](src/systematic_trading/risk/tail.py#L24) |
| `HistoricalTailRisk` | Empirical quantile and mean of the worst loss fraction. | [Source](src/systematic_trading/risk/tail.py#L15) |
| `risk_budget_exposure` | Convert the supplied stop distance and risk budget to gross exposure. | [Source](src/systematic_trading/risk/sizing.py#L106) |
| `volatility_target_leverage` | Size a unit exposure to a volatility target. | [Source](src/systematic_trading/risk/sizing.py#L71) |

### `systematic_trading.backtesting`

| Name | Purpose | Source |
| --- | --- | --- |
| `BookEvent` | A snapshot or a set of absolute quantity updates in received order. | [Source](src/systematic_trading/backtesting/order_book.py#L15) |
| `BookFill` | A hypothetical fill against one static book, with its unfilled quantity. | [Source](src/systematic_trading/backtesting/order_book.py#L34) |
| `BookSnapshot` | Best-first immutable price levels after processing one event. | [Source](src/systematic_trading/backtesting/order_book.py#L25) |
| `estimate_book_fill` | Walk the opposing displayed levels of a supplied snapshot. | [Source](src/systematic_trading/backtesting/order_book.py#L143) |
| `execution_price` | Compute a side-specific execution price from supplied price inputs. | [Source](src/systematic_trading/backtesting/costs.py#L177) |
| `execution_window` | Translate a decision into a fill row and subsequent exposure interval. | [Source](src/systematic_trading/backtesting/timing.py#L49) |
| `ExecutionWindow` | Positional fill and half-open interval of exposed bars. | [Source](src/systematic_trading/backtesting/timing.py#L17) |
| `PartialExit` | Close a fraction of the original size after reaching a favorable R level. | [Source](src/systematic_trading/backtesting/lifecycle.py#L22) |
| `replay_book` | Return the book immediately after each supplied event. | [Source](src/systematic_trading/backtesting/order_book.py#L75) |
| `simulate_trade_lifecycle` | Apply explicit stop and exit rules to one already specified trade. | [Source](src/systematic_trading/backtesting/lifecycle.py#L604) |
| `StopLock` | Tighten the stop to an entry-relative R level after a favorable move. | [Source](src/systematic_trading/backtesting/lifecycle.py#L31) |
| `trade_pnl` | Account for a round trip at supplied entry and exit prices. | [Source](src/systematic_trading/backtesting/costs.py#L306) |
| `TradeExit` | One exit fill as a fraction of the original position. | [Source](src/systematic_trading/backtesting/lifecycle.py#L47) |
| `TradeLifecycle` | Immutable fills, stop diagnostics and entry data for one trade. | [Source](src/systematic_trading/backtesting/lifecycle.py#L59) |
| `TradePnL` | Round-trip return components expressed per unit of initial equity. | [Source](src/systematic_trading/backtesting/costs.py#L22) |
| `TrailingStop` | Trail the favorable extreme by a fixed distance in initial risk units. | [Source](src/systematic_trading/backtesting/lifecycle.py#L39) |
| `turnover_cost` | Compute a linear cost from supplied turnover. | [Source](src/systematic_trading/backtesting/costs.py#L254) |

### `systematic_trading.evaluation`

| Name | Purpose | Source |
| --- | --- | --- |
| `annualized_return` | Annualize compounded simple returns using the number of non-missing observations and periods_per_year. | [Source](src/systematic_trading/evaluation/metrics.py#L57) |
| `annualized_volatility` | Scale the sample standard deviation of non-missing returns by sqrt(periods_per_year). | [Source](src/systematic_trading/evaluation/metrics.py#L75) |
| `calmar_ratio` | Divide geometrically annualized return by the absolute maximum drawdown of compounded unit equity. | [Source](src/systematic_trading/evaluation/metrics.py#L161) |
| `cost_attribution` | Compare gross and net compounded returns and report summed costs and cost drag. | [Source](src/systematic_trading/evaluation/metrics.py#L220) |
| `downside_volatility` | Annualize the root mean squared shortfall below minimum_acceptable_return. | [Source](src/systematic_trading/evaluation/metrics.py#L116) |
| `drawdown_path` | Return float64 value/running-peak - 1, preserving index, names and missing rows. | [Source](src/systematic_trading/evaluation/paths.py#L46) |
| `drawup_path` | Return float64 value/running-trough - 1 on the unchanged index. | [Source](src/systematic_trading/evaluation/paths.py#L64) |
| `equity_curve_from_returns` | Compound simple returns from unit capital, treating missing returns as zero. | [Source](src/systematic_trading/evaluation/metrics.py#L11) |
| `hit_rate` | Return the fraction of strictly positive observations among non-zero, non-missing returns. | [Source](src/systematic_trading/evaluation/metrics.py#L192) |
| `max_drawdown` | Return the most negative equity-to-running-peak drawdown. | [Source](src/systematic_trading/evaluation/metrics.py#L41) |
| `profit_factor` | Divide the sum of positive returns by the absolute sum of negative returns. | [Source](src/systematic_trading/evaluation/metrics.py#L177) |
| `regression_metrics` | Measure paired regression errors on explicitly aligned observations. | [Source](src/systematic_trading/evaluation/diagnostics.py#L65) |
| `residual_autocorrelation` | Correlate actual-minus-prediction residuals at supplied row lags. | [Source](src/systematic_trading/evaluation/diagnostics.py#L112) |
| `sharpe_ratio` | Return annualized mean excess return divided by sample return volatility. | [Source](src/systematic_trading/evaluation/metrics.py#L89) |
| `sortino_ratio` | Divide annualized arithmetic mean return above the per-observation minimum by downside volatility. | [Source](src/systematic_trading/evaluation/metrics.py#L138) |
| `stress_transaction_costs` | Apply a cost scenario to already supplied gross returns and charges. | [Source](src/systematic_trading/evaluation/diagnostics.py#L180) |
| `turnover_stats` | Return mean and summed turnover after excluding missing values. | [Source](src/systematic_trading/evaluation/metrics.py#L206) |

### `systematic_trading.plotting`

| Name | Purpose | Source |
| --- | --- | --- |
| `equity_drawdown_figure` | Build an equity and drawdown figure from supplied series. | [Source](src/systematic_trading/plotting.py#L74) |
| `positions_turnover_figure` | Build aligned position and turnover panels. | [Source](src/systematic_trading/plotting.py#L107) |
| `returns_distribution_figure` | Plot explicit histogram counts for finite supplied returns. | [Source](src/systematic_trading/plotting.py#L136) |

### `systematic_trading.features.scipy_signal`

| Name | Purpose | Source |
| --- | --- | --- |
| `hilbert_endpoint` | Trailing-window analytic-signal amplitude, phase, and endpoint frequency. | [Source](src/systematic_trading/features/scipy_signal.py#L48) |

## Testing and reproducibility

From a clean environment at the repository root, run the core tests.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Run the full suite with both numerical extras if you use SciPy in your study.

```bash
python -m pip install -e '.[test,signal,optimization]'
python -m pytest -q
```

The optional numerical test modules skip when SciPy is absent. To check
distribution contents, imports and examples from an installed wheel, run
`python -m pytest -q tests/test_packaging.py` in the test environment.
The packaging tests build and install a wheel into temporary locations and
exercise examples outside the source checkout.

Keep enough context to reproduce each experiment:

1. Record the data origin, sampling grid, timezone, availability rules and
   treatment of gaps and incomplete bars.
2. Record indicator parameters, units and warm-up conventions. Keep
   targets on the original row grid and record their completion times.
3. Save the positional train/test membership, the dates represented by
   those positions, and fitted preprocessing and model parameters.
4. Record execution phase, spread, slippage, commissions, sizing, exit
   ordering and any missing-return assumption used in accounting.
5. Report scored-row coverage, sampling horizon, gross and net results, and
   the exact annualization convention alongside summary statistics.

[Return to the project overview](README.md) · [MIT license](LICENSE).
