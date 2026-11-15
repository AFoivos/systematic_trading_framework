from __future__ import annotations

import ast
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

import systematic_trading
from systematic_trading import (
    backtesting,
    data,
    evaluation,
    features,
    model_selection,
    models,
    plotting,
    portfolio,
    risk,
    targets,
)


def test_version_matches_installed_distribution() -> None:
    assert systematic_trading.__version__ == version("systematic-trading-framework")


def test_public_surface_contains_only_implemented_components() -> None:
    assert set(plotting.__all__) == {
        "equity_drawdown_figure",
        "positions_turnover_figure",
        "returns_distribution_figure",
    }
    assert set(backtesting.__all__) == {
        "ExecutionWindow",
        "TradePnL",
        "execution_window",
        "execution_price",
        "turnover_cost",
        "trade_pnl",
        "PartialExit",
        "StopLock",
        "TrailingStop",
        "TradeExit",
        "TradeLifecycle",
        "simulate_trade_lifecycle",
        "BookEvent",
        "BookFill",
        "BookSnapshot",
        "estimate_book_fill",
        "replay_book",
    }
    assert set(features.__all__) == {
        "ohlc_variance_components", "ewm_mean", "standardized_change", 
        "scaled_change", "kalman_local_linear", "kalman_mean_reverting", 
        "har_design", "book_depth", "microprice", "cyclical_encoding", 
        "realized_semivariance", "realized_variation_components", "variance_ratio_components",
        "rolling_mean_reversion", "rolling_trend_correlation",
        "quote_midpoint", "quote_metrics", "candle_geometry", "volume_from_pressure",
        "trade_flow_components", "book_flow_components", "rolling_flow_imbalance", "vpin",
        "bars_since_event", "event_pulses", "signed_run_lengths", "cusum_scores",
        "rolling_max_drawdown", "rolling_max_drawup", "sample_entropy", "confirmed_extrema",
        "macd_from_ema", "ppo_from_ema", "mesa_components",
        "atr", "ema", "rsi", "sma", "true_range", "wilder_smooth",
        "adx", "bollinger_bands", "macd", "mfi", "ppo", "price_momentum",
        "return_momentum", "roc", "schaff_trend_cycle", "stochastic_k",
        "stochastic_d", "stochastic_rsi", "twap", "vol_normalized_momentum",
        "volume_zscore", "volume_over_atr", "vwap", "rolling_volatility",
        "ewma_volatility", "returns",
        'efficiency_ratio', 'lagged_return', 
        'rolling_stat', 'rolling_count', 'affine', 
        'difference', 'lag', 'log_transform', 
        'product', 'ratio', 'reciprocal', 
        'threshold_flag', 'rising_flag', 
        'between_flag', 'crossing_flag',
        'rolling_mean', 'rolling_sum', 'rolling_std', 
        'rolling_zscore', 'rolling_clip', 'rolling_linear_regression',
        'rms', 'slope', 'atr_scaled_distance', 'atr_fraction', 
        'volatility_scaled_return', 'range_position', 'rolling_percent_rank', 
        'robust_zscore', 'relative_volume', 'rolling_beta_residual',
        'autocorrelation_periodogram',
        'center_of_gravity',
        'cyber_cycle',
        'decycler',
        'decycler_oscillator',
        'dominant_cycle_period',
        'dominant_cycle_phase',
        'even_better_sinewave',
        'fama',
        'fisher_transform',
        'frama',
        'garman_klass_volatility',
        'homodyne_discriminator',
        'hurst_exponent',
        'instantaneous_trendline',
        'inverse_fisher_transform',
        'katz_fractal_dimension',
        'laguerre_rsi',
        'mama',
        'parkinson_volatility',
        'path_efficiency',
        'permutation_entropy',
        'rolling_autocorrelation',
        'rolling_extrema',
        'roofing_filter',
        'shannon_entropy',
        'sinewave_indicator',
        'supersmoother',
        'trend_slope_volatility',
        'volatility_of_volatility',
        'yang_zhang_volatility',
        'zscore_momentum',
    }
    assert set(targets.__all__) == {
        "BarrierTouch", "first_barrier_touch", 
        "resolve_barrier_tie", "triple_barrier_outcomes",
        "TradePathTargets", "trade_path_targets",
        "forward_return", "forward_return_from_returns", 
        "threshold_labels", "quantile_labels", 
        "future_realized_volatility", 'volatility_normalized_return', 
        'risk_adjusted_return', 'r_multiple_return', 
        'downside_adjusted_return', 'future_mfe', 
        'future_mae', 'mfe_mae_score', 
        'future_range', 'future_trend_slope', 
        'future_path_efficiency', 'excess_return', 
        'residual_return',
    }
    assert set(model_selection.__all__) == {
        "TimeSplit", "time_split_indices", "walk_forward_split_indices",
        "purged_walk_forward_split_indices", "trim_train_indices_for_horizon",
        "assert_no_forward_label_leakage",
    }
    assert set(evaluation.__all__) == {
        "drawdown_path", "drawup_path",
        "equity_curve_from_returns", "max_drawdown", "annualized_return",
        "annualized_volatility", "sharpe_ratio", "downside_volatility",
        "sortino_ratio", "calmar_ratio", "profit_factor", "hit_rate",
        "turnover_stats", "cost_attribution",
        "regression_metrics", "residual_autocorrelation", "stress_transaction_costs",
    }
    assert set(models.__all__) == {
        "LinearFit", "fit_ridge", "predict_linear", "Standardizer",
        "fit_forecast_scale", "fit_standardizer", "forecast_probability", "transform_standardized",
    }
    assert set(portfolio.__all__) == {
        "covariance_matrix",
        "rolling_covariance",
        "portfolio_volatility",
        "weight_exposures",
        "weight_turnover",
        "clip_weight_bounds",
        "cap_gross_leverage",
        "cap_group_leverage",
        "cap_weight_turnover",
        "rebalance_net_exposure",
        "project_weights",
        "PortfolioPnL",
        "portfolio_pnl",
        "weight_transition_counts",
    }
    assert set(risk.__all__) == {
        "volatility_target_leverage", "risk_budget_exposure",
        "HistoricalTailRisk", "historical_tail_risk",
    }
    from dataclasses import is_dataclass
    assert is_dataclass(models.LinearFit)
    assert models.fit_ridge.__module__ == "systematic_trading.models.linear"
    assert models.predict_linear.__module__ == "systematic_trading.models.linear"
    for module in (features, evaluation, model_selection, targets, models, portfolio, risk):
        for name in module.__all__:
            assert callable(getattr(module, name))


def test_library_has_no_legacy_or_optional_backend_imports() -> None:
    root = Path(systematic_trading.__file__).parent
    forbidden = (
        "src", 
        "yaml", 
        "torch", 
        "sklearn", 
        "scipy", 
        "hmmlearn", 
        "tsfresh", 
        "lightgbm", 
        "xgboost", 
        "apps"
    )
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [entry.name for entry in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            assert not any(
                (module == prefix or module.startswith(prefix + "."))
                and not (path == root / "features" / "scipy_signal.py" and module == "scipy.signal" and prefix == "scipy")
                and not (path == root / "portfolio" / "projection.py" and module == "scipy.optimize" and prefix == "scipy")
                for module in modules for prefix in forbidden
            ), path


@pytest.mark.parametrize(
    "name", 
    [
        "ema", 
        "sma", 
        "rsi", 
        "atr", 
        "true_range", 
        "wilder_smooth"
    ]
)
def test_indicators_preserve_inputs_and_index(name: str) -> None:
    index = pd.date_range("2024-01-01", periods=16, freq="h", tz="UTC")
    close = pd.Series(np.arange(16, dtype=float) + 10.0, index=index, name="close")
    high, low = close + 0.5, close - 0.5
    before = [item.copy(deep=True) for item in (high, low, close)]
    if name in {"atr", "true_range"}:
        result = getattr(features, name)(high, low, close, **({"window": 3} if name == "atr" else {}))
    else:
        result = getattr(features, name)(close, **({"span": 3} if name == "ema" else {"window": 3}))
    assert result.index.equals(index)
    for actual, expected in zip((high, low, close), before):
        assert_series_equal(actual, expected)


@pytest.mark.parametrize(
    "name", 
    [
        "ema", 
        "sma", 
        "rsi", 
        "atr", 
        "true_range", 
        "wilder_smooth"
    ]
)
def test_future_price_changes_cannot_change_indicator_prefix(name: str) -> None:
    close = pd.Series([10., 11., 10., 12., 11., 14., 12., 15., 13., 16.], name="close")
    high, low = close + 1.0, close - 1.0
    changed = [item.copy() for item in (high, low, close)]
    for item in changed:
        item.iloc[7:] = item.iloc[7:] * 100.0
    if name in {"atr", "true_range"}:
        kwargs = {"window": 3} if name == "atr" else {}
        original = getattr(features, name)(high, low, close, **kwargs)
        modified = getattr(features, name)(*changed, **kwargs)
    else:
        kwargs = {"span": 3} if name == "ema" else {"window": 3}
        original = getattr(features, name)(close, **kwargs)
        modified = getattr(features, name)(changed[2], **kwargs)
    assert_series_equal(original.iloc[:7], modified.iloc[:7])


def test_data_surface_exposes_implemented_numerical_time_and_gap_tools() -> None:
    from dataclasses import is_dataclass
    assert set(data.__all__) == {
        "GapDiagnostics", 
        "gap_diagnostics", 
        "convert_timezone",
        "elapsed_time", 
        "hour_interval_mask", 
        "AsOfAlignment", 
        "align_asof"
    }
    assert is_dataclass(data.AsOfAlignment)
    assert data.align_asof.__module__ == "systematic_trading.data.alignment"
    for name in ("convert_timezone", "elapsed_time", "hour_interval_mask"):
        assert getattr(data, name).__module__ == "systematic_trading.data.time"
    assert is_dataclass(data.GapDiagnostics)
    from dataclasses import fields
    assert {f.name for f in fields(data.GapDiagnostics)} == {
        "elapsed_minutes", 
        "elapsed_bars", 
        "missing_minutes", 
        "is_gap", 
        "post_gap_age", 
        "contiguous_bars"
    }
    assert data.gap_diagnostics.__module__ == "systematic_trading.data.gaps"


def test_scipy_adapter_is_explicitly_optional():
    assert "hilbert_endpoint" not in features.__all__
    core_files = [Path(features.__file__), Path(systematic_trading.__file__)]
    for path in core_files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "scipy_signal"
            if isinstance(node, ast.Import):
                assert all(not name.name.startswith("scipy") for name in node.names)
