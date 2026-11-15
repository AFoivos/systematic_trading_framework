# Systematic Trading Framework

A Python library for quantitative trading research. Use `systematic_trading`
to build features from supplied observations, construct forward targets, fit
models on chronological splits, and evaluate execution and portfolio results.

Each tool has explicit inputs and outputs. You choose the data, observation
times, model, position rules, and execution assumptions for your experiment.

## Quickstart

Run from a checkout with Python 3.11 or 3.12.

```bash
python -m pip install .
python examples/research_basics.py
```

The [example](examples/research_basics.py) generates synthetic hourly OHLC
bars, computes ATR, EMA, SMA and RSI, and checks five chronological folds for
overlap with 12-bar forward labels. It prints the latest indicator values and
descriptive metrics for the synthetic asset.

The [research guide](DOCUMENTATION.md) teaches the library step by step.
Start with the [first research exercise](DOCUMENTATION.md#first-research-exercise)
to go from raw observations to out-of-sample predictions.

## What you can build

| Research task | Tools |
| --- | --- |
| Prepare point-in-time inputs | Time-zone conversion, gap diagnostics, as-of alignment, and quote, candle and order-book features |
| Design features and outcomes | Indicators, rolling statistics, filters, forward returns, triple-barrier labels and path-based targets |
| Evaluate forecasts | Chronological and purged walk-forward splits, training-only scaling, ridge fitting and residual diagnostics |
| Study weights and risk | Covariance, exposure sizing, portfolio constraints, bar-based P&L, historical VaR and expected shortfall |
| Simulate and inspect execution | Bar timing, spread and slippage, stops and partial exits, order-book replay and visible-depth fills |
| Review results | Equity, drawdown, return and turnover metrics, cost scenarios and figure specifications |

The core depends on NumPy and pandas. SciPy extras enable the trailing Hilbert
endpoint and joint weight projection. See the [installation guide](DOCUMENTATION.md#installation)
and the [public API index](DOCUMENTATION.md#public-api-index) for import paths.

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The [validation section](DOCUMENTATION.md#testing-and-reproducibility)
shows how to include the SciPy tests and run the packaging checks.

## License

[MIT](LICENSE).
