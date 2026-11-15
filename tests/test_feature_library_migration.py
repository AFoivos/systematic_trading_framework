"""Frozen pre-migration values, causality and input contracts for batch-two features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading import features


FROZEN = {
    "returns": {"close_ret": (1, 0.022685366732113854)},
    "rolling_volatility": {"ret_rollvol_3": (3, 0.009825496367512133)},
    "ewma_volatility": {"ret_ewmvol_3": (2, 0.015545968647923479)},
    "adx": {"plus_di_3": (2, 47.45066193322391), "minus_di_3": (2, 13.507213439179488), "adx_3": (4, 44.92100085076955)},
    "bollinger_bands": {
        "bb_ma_3": (2, 102.34866961314476),
        "bb_upper_3_2.0": (2, 105.84723564304927),
        "bb_lower_3_2.0": (2, 98.85010358324026),
        "bb_width_3_2.0": (2, 0.06836563764098375),
        "bb_percent_b_3_2.0": (2, 0.8143649825025328),
    },
    "macd": {"macd_2_4": (0, 0.8226828743587902), "macd_signal_2": (0, 0.4801021620137635), "macd_hist_2_4_2": (0, 0.3425807123450267)},
    "mfi": {"mfi_3": (2, 100.0)},
    "ppo": {"ppo_2_4": (0, 0.00800688298229861), "ppo_signal_2": (0, 0.004663122805548885), "ppo_hist_2_4_2": (0, 0.0033437601767497254)},
    "price_momentum": {"close_mom_3": (3, 0.047187516627505977)},
    "return_momentum": {"ret_mom_3": (3, 0.04655954390744821)},
    "roc": {"roc_3": (3, 0.047187516627505977)},
    "schaff_trend_cycle": {"stc": (6, 96.34146341461857)},
    "stochastic_k": {"close_stoch_k_3": (2, 84.07605947794033)},
    "stochastic_d": {"close_d3": (2, 102.34866961314476)},
    "stochastic_rsi": {"stoch_rsi_k": (6, 1.0), "stoch_rsi_d": (7, 1.0)},
    "twap": {"twap_3": (2, 102.34866961314476)},
    "vol_normalized_momentum": {"ret_norm_mom_3": (20, 2.8031481846862434)},
    "volume_zscore": {"volume_z_3": (2, -0.2572199885130056)},
    "volume_over_atr": {"volume_over_atr_3": (0, 451.2677362139671)},
    "vwap": {"vwap_3": (2, 102.34539958414265)},
}


def _bars(n: int = 96) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC", name="time")
    x = np.arange(n, dtype=float)
    close = 100.0 + np.sin(x * 0.8) * 3.0 + x * 0.03
    return pd.DataFrame({
        "close": close, "high": close + 1.0, "low": close - 1.0,
        "volume": 1000.0 + np.cos(x * 0.3) * 100.0,
    }, index=index)


def _calculate(name: str, bars: pd.DataFrame):
    c, h, l, v = (bars[col] for col in ("close", "high", "low", "volume"))
    r = (c / c.shift(1) - 1.0).rename("ret")
    vol = np.log(c / c.shift(1)).rolling(20).std()
    atr = pd.Series(2.0, index=bars.index, name="atr_14")
    calls = {
        "returns": ((c,), {}),
        "rolling_volatility": ((r,), {"window": 3}),
        "ewma_volatility": ((r,), {"span": 3}),
        "adx": ((h, l, c), {"window": 3}),
        "bollinger_bands": ((c,), {"window": 3}),
        "macd": ((c,), {"fast": 2, "slow": 4, "signal": 2}),
        "mfi": ((h, l, c, v), {"window": 3}),
        "ppo": ((c,), {"fast": 2, "slow": 4, "signal": 2}),
        "price_momentum": ((c,), {"window": 3}),
        "return_momentum": ((r,), {"window": 3}),
        "roc": ((c,), {"window": 3}),
        "schaff_trend_cycle": ((c,), {"fast": 2, "slow": 4, "cycle": 3, "smooth": 2}),
        "stochastic_k": ((c, h, l), {"window": 3}),
        "stochastic_d": ((c,), {"smooth": 3}),
        "stochastic_rsi": ((c,), {"rsi_period": 3, "stoch_period": 3, "k_period": 2, "d_period": 2}),
        "twap": ((c,), {"window": 3}),
        "vol_normalized_momentum": ((r, vol), {"window": 3}),
        "volume_zscore": ((v,), {"window": 3}),
        "volume_over_atr": ((v, atr), {"window": 3}),
        "vwap": ((c, v), {"window": 3}),
    }
    args, kwargs = calls[name]
    return getattr(features, name)(*args, **kwargs)


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_values_names_dtypes_and_warmup(name: str) -> None:
    bars = _bars()
    before = bars.copy(deep=True)
    result = _calculate(name, bars)
    frame = result.to_frame() if isinstance(result, pd.Series) else result
    assert frame.index.equals(bars.index)
    assert list(frame.columns) == list(FROZEN[name])
    for col, (first, last) in FROZEN[name].items():
        assert frame[col].dtype == np.dtype("float64")
        assert frame[col].iloc[:first].isna().all()
        assert frame[col].first_valid_index() == bars.index[first]
        assert frame[col].iloc[-1] == pytest.approx(last, rel=1e-12, abs=1e-12)
    assert_frame_equal(bars, before)


@pytest.mark.parametrize("name", FROZEN)
def test_future_observations_cannot_change_feature_prefix(name: str) -> None:
    bars = _bars()
    changed = bars.copy(deep=True)
    changed.iloc[70:] *= 20.0
    original, modified = _calculate(name, bars), _calculate(name, changed)
    compare = assert_series_equal if isinstance(original, pd.Series) else assert_frame_equal
    compare(original.iloc[:70], modified.iloc[:70], check_exact=True)


@pytest.mark.parametrize("name", FROZEN)
def test_empty_input_preserves_empty_index(name: str) -> None:
    bars = _bars(0)
    result = _calculate(name, bars)
    assert result.empty
    assert result.index.equals(bars.index)


@pytest.mark.parametrize("log,expected", [
    (False, [np.nan, 0.1, -0.1, np.nan, np.nan, 0.2]),
    (True, [np.nan, np.log(1.1), np.log(0.9), np.nan, np.nan, np.log(1.2)]),
])
def test_returns_preserve_every_position_by_default_without_filling(log, expected) -> None:
    prices = pd.Series([100., 110., 99., np.nan, 50., 60.], name="close")
    result = features.returns(prices, log=log)
    np.testing.assert_allclose(result, expected, equal_nan=True)
    assert result.index.equals(prices.index)
    assert_series_equal(features.returns(prices, log=log, dropna=True), result.dropna())


def test_log_returns_mask_nonpositive_ratios() -> None:
    prices = pd.Series([2., -2., -4., 0., 2.])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = features.returns(prices, log=True)
    np.testing.assert_allclose(result, [np.nan, np.nan, np.log(2.), np.nan, np.inf], equal_nan=True)


@pytest.mark.parametrize("kind,kwargs", [("rolling_volatility", {"window": 3}), ("ewma_volatility", {"span": 3})])
def test_volatility_annualization_is_explicit(kind, kwargs) -> None:
    returns = pd.Series([.1, -.1, .2, .0], name="ret")
    fn = getattr(features, kind)
    assert_series_equal(fn(returns, annualization_factor=16, **kwargs), fn(returns, **kwargs) * 4)


def test_fractional_ppo_and_price_unit_macd() -> None:
    prices = pd.Series([100., 110.])
    ppo = features.ppo(prices, fast=2, slow=4, signal=2)
    macd = features.macd(prices, fast=2, slow=4, signal=2)
    assert ppo["ppo_2_4"].iloc[-1] == pytest.approx(1 / 39)
    assert macd["macd_2_4"].iloc[-1] == pytest.approx(8 / 3)


def test_bollinger_population_std_and_flat_ranges() -> None:
    bands = features.bollinger_bands(pd.Series([1., 2., 3.]), window=3)
    assert bands["bb_upper_3_2.0"].iloc[-1] == pytest.approx(2 + 2 * np.sqrt(2 / 3))
    flat = features.bollinger_bands(pd.Series([2., 2., 2.]), window=3)
    assert flat["bb_percent_b_3_2.0"].isna().all()


@pytest.mark.parametrize("direction,expected", [(1, 100.), (-1, 0.)])
def test_money_flow_handles_one_sided_windows(direction, expected) -> None:
    close = pd.Series([10., 11., 12., 13.]) if direction == 1 else pd.Series([13., 12., 11., 10.])
    result = features.mfi(close + 1, close - 1, close, pd.Series([2.] * 4), window=3)
    assert result.iloc[-1] == expected


def test_vwap_uses_supplied_price_and_zero_volume_stays_missing() -> None:
    price, volume = pd.Series([1., 3., 5.]), pd.Series([1., 2., 3.])
    assert features.vwap(price, volume, window=3).iloc[-1] == pytest.approx(11 / 3)
    assert features.vwap(price, volume * 0, window=3).isna().all()
    assert features.volume_zscore(volume * 0, window=3).isna().all()


def test_volume_over_atr_does_not_add_rolling_or_zero_replacement() -> None:
    result = features.volume_over_atr(pd.Series([10., 20.]), pd.Series([2., 0.]), window=14)
    assert result.name == "volume_over_atr_14"
    np.testing.assert_array_equal(result, [5., np.inf])


@pytest.mark.parametrize("name,expected", [
    ("macd_from_ema", [[0., 0., 0.], [2., 1., 1.], [0., .5, -.5]]),
    ("ppo_from_ema", [[0., 0., 0.], [1/6, 1/12, 1/12], [0., 1/24, -1/24]]),
])
def test_supplied_ema_oscillators_match_independent_three_row_calculation(name, expected):
    fast = pd.Series([10., 14., 12.], name="fast")
    slow = pd.Series([10., 12., 12.], name="slow")
    result = getattr(features, name)(fast, slow, signal=3)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-15, atol=1e-15)
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)


@pytest.mark.parametrize("adjust", [False, True])
def test_ema_and_ewma_defaults_keep_full_pandas_missing_weight_conventions(adjust):
    from systematic_trading.features.moving_averages import _ewm_values
    source = pd.Series([1., np.nan, 2., 4., np.nan, 3.], name="x")
    assert_series_equal(features.ema(source, span=3, adjust=adjust),
                        source.ewm(span=3, adjust=adjust).mean().rename("x_ema_3"), check_exact=True)
    assert_series_equal(_ewm_values(source, span=3, adjust=adjust, statistic="std"),
                        source.ewm(span=3, adjust=adjust).std(), check_exact=True)
    assert_series_equal(_ewm_values(source, span=3, adjust=adjust, statistic="std", bias=True),
                        source.ewm(span=3, adjust=adjust).std(bias=True), check_exact=True)
