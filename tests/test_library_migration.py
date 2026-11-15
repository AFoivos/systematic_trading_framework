from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from systematic_trading.evaluation import (
    annualized_return, annualized_volatility, calmar_ratio, cost_attribution,
    downside_volatility, equity_curve_from_returns, hit_rate, max_drawdown,
    profit_factor, sharpe_ratio, sortino_ratio, turnover_stats,
)
from systematic_trading.features import atr, ema, rsi, sma, true_range, wilder_smooth
from systematic_trading.model_selection import (
    assert_no_forward_label_leakage, purged_walk_forward_split_indices,
    time_split_indices, trim_train_indices_for_horizon,
)


@pytest.mark.parametrize("adjust,expected", [
    (False, [1., 1.5, 2.25, 3.125]),
    (True, [1., 5 / 3, 17 / 7, 49 / 15]),
])
def test_ema_frozen_values_preserve_both_weighting_conventions(adjust, expected) -> None:
    result = ema(pd.Series([1., 2., 3., 4.], name="close"), span=3, adjust=adjust)
    np.testing.assert_allclose(result, expected)
    assert result.name == "close_ema_3"


def test_sma_frozen_values_and_partial_window_override() -> None:
    prices = pd.Series([1., 2., 3., 4.], name="close")
    np.testing.assert_allclose(sma(prices, window=2), [np.nan, 1.5, 2.5, 3.5], equal_nan=True)
    np.testing.assert_allclose(sma(prices, window=2, min_periods=1), [1., 1.5, 2.5, 3.5])


def test_wilder_reseeds_after_missing_values() -> None:
    values = pd.Series([1., 2., 3., 4., np.nan, 5., 6., 7., 8.])
    expected = [np.nan, np.nan, 2., 8 / 3, np.nan, np.nan, np.nan, 6., 20 / 3]
    np.testing.assert_allclose(wilder_smooth(values, window=3), expected, equal_nan=True)


@pytest.mark.parametrize("window", [True, 0, -1, 1.5])
def test_wilder_invalid_window_contract(window) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        wilder_smooth(pd.Series([1., 2., 3.]), window=window)


@pytest.mark.parametrize("method,expected", [
    ("wilder", [np.nan, np.nan, 7 / 3, 20 / 9, 76 / 27, 260 / 81, 925 / 243]),
    ("wilder_ewm", [np.nan, np.nan, 20 / 9, 58 / 27, 224 / 81, 772 / 243, 2759 / 729]),
    ("simple", [np.nan, np.nan, 7 / 3, 8 / 3, 10 / 3, 10 / 3, 13 / 3]),
])
def test_atr_frozen_values_keep_smoothing_modes_distinct(method, expected) -> None:
    high = pd.Series([1., 2., 4., 3., 6., 5., 8.])
    low = pd.Series([0., 0., 0., 1., 2., 1., 4.])
    close = pd.Series([.5, 1., 2., 2., 5., 3., 7.])
    np.testing.assert_allclose(true_range(high, low, close), [1., 2., 4., 2., 4., 4., 5.])
    np.testing.assert_allclose(atr(high, low, close, window=3, method=method), expected, equal_nan=True)


def test_rsi_seed_and_recursive_update_frozen_values() -> None:
    prices = pd.Series([1., 2., 3., 2., 4.], name="close")
    np.testing.assert_allclose(rsi(prices, window=3), [np.nan, np.nan, np.nan, 200 / 3, 250 / 3], equal_nan=True)
    assert rsi(prices, window=3).name == "close_rsi_3"


@pytest.mark.parametrize("method", ["wilder", "simple"])
def test_rsi_unidirectional_prices_and_flat_window(method) -> None:
    assert rsi(pd.Series([1., 2., 3., 4., 5.]), window=3, method=method).iloc[-1] == 100.
    assert rsi(pd.Series([5., 4., 3., 2., 1.]), window=3, method=method).iloc[-1] == 0.
    assert rsi(pd.Series([1., 1., 1., 1., 1.]), window=3, method=method).isna().all()


def test_equity_absorbs_bankruptcy_and_preserves_missing_return_convention() -> None:
    returns = pd.Series([.1, -1., .5, np.nan], name="returns")
    expected = pd.Series([1.1, 0., 0., 0.], name="equity")
    assert_series_equal(equity_curve_from_returns(returns), expected)
    np.testing.assert_allclose(equity_curve_from_returns(pd.Series([.1, np.nan, -.1])), [1.1, 1.1, .99])


def test_metrics_known_return_path_and_units() -> None:
    returns = pd.Series([.1, -.2, 0., .05, np.nan])
    equity = equity_curve_from_returns(returns)
    np.testing.assert_allclose(equity, [1.1, .88, .88, .924, .924])
    assert max_drawdown(equity) == pytest.approx(-.2)
    assert annualized_return(returns, periods_per_year=4) == pytest.approx(-.076)
    assert annualized_volatility(returns, periods_per_year=4) == pytest.approx(2 * np.sqrt(83 / 4800))
    assert sharpe_ratio(returns, periods_per_year=4) == pytest.approx(-.025 / np.sqrt(83 / 4800))
    assert downside_volatility(returns, periods_per_year=4) == pytest.approx(.2)
    assert sortino_ratio(returns, periods_per_year=4) == pytest.approx(-.25)
    assert calmar_ratio(returns, periods_per_year=4) == pytest.approx(-.38)
    assert profit_factor(returns) == pytest.approx(.75)
    assert hit_rate(returns) == pytest.approx(2 / 3)
    turnover = turnover_stats(pd.Series([0., .2, np.nan, .4]))
    assert turnover["avg_turnover"] == pytest.approx(.2)
    assert turnover["total_turnover"] == pytest.approx(.6)


def test_annual_risk_free_rate_is_compounded_per_observation() -> None:
    returns = pd.Series([.01, .03, -.02, .04])
    risk_free_per_period = 1.12 ** .25 - 1.
    expected = 2 * (.015 - risk_free_per_period) / np.sqrt(.0007)
    assert sharpe_ratio(returns, periods_per_year=4, risk_free_rate=.12) == pytest.approx(expected)


def test_cost_attribution_reconstructs_gross_without_double_charging() -> None:
    result = cost_attribution(
        net_returns=pd.Series([.09, -.06, .01]),
        gross_returns=None,
        costs=pd.Series([.01, .01, .01]),
    )
    assert result["gross_pnl"] == pytest.approx(.0659)
    assert result["net_pnl"] == pytest.approx(.034846)
    assert result["total_cost"] == pytest.approx(.03)
    assert result["cost_drag"] == pytest.approx(.031054)


@pytest.mark.parametrize("func", [annualized_return, annualized_volatility, sharpe_ratio,
    downside_volatility, sortino_ratio, calmar_ratio, profit_factor, hit_rate])
def test_empty_metric_inputs_preserve_zero_contract(func) -> None:
    assert func(pd.Series(dtype=float)) == 0.


def test_purged_folds_match_frozen_boundaries_and_exclude_previous_embargo() -> None:
    folds = purged_walk_forward_split_indices(40, 12, 5, purge_bars=1, embargo_bars=3, max_folds=3)
    assert [(f.train_start, f.train_end, f.test_start, f.test_end) for f in folds] == [
        (0, 11, 12, 17), (0, 16, 17, 22), (0, 21, 22, 27),
    ]
    np.testing.assert_array_equal(folds[2].train_idx, [*range(17), 20])
    for fold in folds:
        assert_no_forward_label_leakage(fold.train_idx, fold.test_start, target_horizon=1)


def test_rolling_training_boundaries_and_embargo_indices() -> None:
    folds = purged_walk_forward_split_indices(20, 6, 4, purge_bars=2, embargo_bars=2, expanding=False, max_folds=3)
    assert [(f.train_start, f.train_end) for f in folds] == [(0, 4), (2, 8), (6, 12)]
    np.testing.assert_array_equal(folds[2].train_idx, [6, 7, 8, 9])


def test_forward_label_boundary_is_strict_and_rejects_overlap() -> None:
    trimmed = trim_train_indices_for_horizon(np.arange(10), test_start=10, target_horizon=3)
    np.testing.assert_array_equal(trimmed, np.arange(7))
    assert_no_forward_label_leakage(trimmed, test_start=10, target_horizon=3)
    with pytest.raises(ValueError, match="Forward-label leakage"):
        assert_no_forward_label_leakage(np.array([7]), test_start=10, target_horizon=3)


def test_chronological_split_indices_are_half_open() -> None:
    fold, = time_split_indices(10, train_frac=.6)
    np.testing.assert_array_equal(fold.train_idx, np.arange(6))
    np.testing.assert_array_equal(fold.test_idx, np.arange(6, 10))
