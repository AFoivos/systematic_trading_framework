from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.features.opening_range_breakout import ORB_OUTPUT_COLUMNS, add_opening_range_breakout_features
from src.signals.orb_candidate_side_signal import orb_candidate_side_signal
from src.signals.registry import SIGNAL_REGISTRY, get_signal_fn


LONDON_SESSION = [
    {
        "name": "london",
        "timezone": "Europe/London",
        "session_open_time": "08:00",
        "opening_range_bars": 2,
        "trade_until_time": "12:00",
    }
]
NY_CASH_SESSION = [
    {
        "name": "new_york_cash",
        "timezone": "America/New_York",
        "session_open_time": "09:30",
        "opening_range_bars": 2,
        "trade_until_time": "12:00",
    }
]


def _ohlcv(*, breakout: str = "up", start: str = "2024-06-03 06:30:00", periods: int = 8) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="30min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 100.5,
            "low": 99.5,
            "close": 100.0,
            "volume": 100.0,
            "atr_24": 2.0,
            "vol_rolling_24": 0.01,
        },
        index=index,
    )
    frame.iloc[2, frame.columns.get_loc("high")] = 101.0
    frame.iloc[2, frame.columns.get_loc("low")] = 99.0
    if breakout == "up":
        frame.iloc[3, frame.columns.get_loc("open")] = 101.8
        frame.iloc[3, frame.columns.get_loc("high")] = 102.2
        frame.iloc[3, frame.columns.get_loc("low")] = 101.7
        frame.iloc[3, frame.columns.get_loc("close")] = 102.0
    elif breakout == "down":
        frame.iloc[3, frame.columns.get_loc("open")] = 98.2
        frame.iloc[3, frame.columns.get_loc("high")] = 98.3
        frame.iloc[3, frame.columns.get_loc("low")] = 97.8
        frame.iloc[3, frame.columns.get_loc("close")] = 98.0
    elif breakout != "none":
        raise ValueError(f"Unsupported test breakout: {breakout}")
    return frame


def _orb(frame: pd.DataFrame, **params: object) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "sessions": LONDON_SESSION,
        "enabled_sessions": ["london"],
        "asset": "GER40",
        "min_range_atr": 0.1,
        "max_range_atr": 5.0,
        "breakout_buffer_atr": 0.0,
        "post_breakout_active_bars": 1,
        "max_breakouts_per_session": 1,
        "use_close_breakout": True,
        "allow_reversal_same_session": False,
    }
    defaults.update(params)
    return add_opening_range_breakout_features(frame, **defaults)


def _signal(frame: pd.DataFrame, *, mode: str = "long_short") -> pd.Series:
    return orb_candidate_side_signal(frame, mode=mode)


def test_round1_orb_feature_to_raw_signal_contract() -> None:
    out = _orb(_ohlcv(breakout="up"))
    signal = _signal(out)
    range_rows = out.index[1:3]
    breakout_row = out.index[3]

    assert set(ORB_OUTPUT_COLUMNS).issubset(out.columns)
    assert out.loc[range_rows, "orb_range_high"].isna().all()
    assert out.loc[range_rows, "orb_candidate"].eq(0.0).all()
    assert signal.loc[range_rows].eq(0.0).all()
    assert out.loc[breakout_row, "orb_candidate"] == pytest.approx(1.0)
    assert out.loc[breakout_row, "orb_side"] == pytest.approx(1.0)
    assert signal.loc[breakout_row] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("breakout", "expected_side"),
    [("up", 1.0), ("down", -1.0), ("none", 0.0)],
)
def test_round1_raw_signal_maps_only_real_breakout_candidates(breakout: str, expected_side: float) -> None:
    out = _orb(_ohlcv(breakout=breakout))
    signal = _signal(out)
    breakout_row = out.index[3]

    if expected_side == 0.0:
        assert out["orb_candidate"].eq(0.0).all()
        assert signal.eq(0.0).all()
    else:
        assert out.loc[breakout_row, "orb_candidate"] == pytest.approx(1.0)
        assert out.loc[breakout_row, "orb_side"] == pytest.approx(expected_side)
        assert signal.loc[breakout_row] == pytest.approx(expected_side)


def test_round1_event_and_exposure_window_contracts() -> None:
    event = _orb(_ohlcv(breakout="up"), post_breakout_active_bars=1)
    exposure = _orb(_ohlcv(breakout="up"), post_breakout_active_bars=3)

    assert _signal(event).tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert _signal(exposure).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert exposure.loc[exposure.index[3:6], "bars_since_orb_breakout"].tolist() == [0.0, 1.0, 2.0]


def test_round1_session_breakout_limits_and_no_same_session_reversal() -> None:
    frame = _ohlcv(breakout="up")
    frame.loc[frame.index[5], ["open", "high", "low", "close"]] = [98.2, 98.3, 97.8, 98.0]

    maximum_one = _orb(frame, max_breakouts_per_session=1)
    no_reversal = _orb(
        frame,
        max_breakouts_per_session=2,
        allow_reversal_same_session=False,
    )

    assert maximum_one["orb_candidate"].sum() == pytest.approx(1.0)
    assert maximum_one.loc[frame.index[5], "orb_side"] == pytest.approx(0.0)
    assert no_reversal["orb_candidate"].sum() == pytest.approx(1.0)
    assert no_reversal.loc[frame.index[5], "orb_side"] == pytest.approx(0.0)


def test_round1_long_short_modes_and_registry_resolution() -> None:
    up = _orb(_ohlcv(breakout="up"))
    down = _orb(_ohlcv(breakout="down"))

    assert SIGNAL_REGISTRY["orb_candidate_side"] is orb_candidate_side_signal
    assert get_signal_fn("orb_candidate_side") is orb_candidate_side_signal
    assert _signal(up, mode="long_only").iloc[3] == pytest.approx(1.0)
    assert _signal(up, mode="short_only").iloc[3] == pytest.approx(0.0)
    assert _signal(down, mode="long_only").iloc[3] == pytest.approx(0.0)
    assert _signal(down, mode="short_only").iloc[3] == pytest.approx(-1.0)


def test_round1_candidate_context_is_complete_and_prefix_invariant() -> None:
    frame = _ohlcv(breakout="up")
    prefix = _orb(frame.iloc[:6], post_breakout_active_bars=3)
    extended = _orb(frame, post_breakout_active_bars=3).iloc[:6]
    feature_columns = [
        "orb_side",
        "orb_range_high",
        "orb_range_low",
        "orb_range_width",
        "orb_range_width_atr",
        "orb_breakout_price",
        "bars_since_orb_breakout",
        "orb_close_position_in_range",
        "orb_breakout_strength_atr",
        "orb_breakout_strength_range",
        "orb_pre_breakout_volatility",
        "orb_failed_breakout_recent",
        "orb_active_window",
    ]
    causal_columns = [
        "orb_range_high",
        "orb_range_low",
        "orb_candidate",
        "orb_side",
        "orb_breakout_strength_atr",
        "orb_failed_breakout_recent",
    ]
    candidates = prefix["orb_candidate"].eq(1.0)

    assert candidates.any()
    assert np.isfinite(prefix.loc[candidates, feature_columns].to_numpy(dtype=float)).all()
    assert_frame_equal(
        prefix[causal_columns],
        extended[causal_columns],
        check_exact=False,
        rtol=1e-7,
        atol=1e-7,
    )
    assert_series_equal(_signal(prefix), _signal(extended), check_exact=False, rtol=1e-7, atol=1e-7)


def test_round1_new_york_dst_maps_summer_and_winter_local_open_to_utc() -> None:
    summer = _ohlcv(start="2024-06-03 13:00:00", periods=6)
    winter = _ohlcv(start="2024-01-03 14:00:00", periods=6)
    for frame in (summer, winter):
        frame.iloc[1, frame.columns.get_loc("high")] = 101.0
        frame.iloc[1, frame.columns.get_loc("low")] = 99.0

    summer_out = add_opening_range_breakout_features(
        summer,
        sessions=NY_CASH_SESSION,
        enabled_sessions=["new_york_cash"],
        asset="US100",
        min_range_atr=0.1,
        max_range_atr=5.0,
        breakout_buffer_atr=0.0,
        post_breakout_active_bars=1,
    )
    winter_out = add_opening_range_breakout_features(
        winter,
        sessions=NY_CASH_SESSION,
        enabled_sessions=["new_york_cash"],
        asset="US100",
        min_range_atr=0.1,
        max_range_atr=5.0,
        breakout_buffer_atr=0.0,
        post_breakout_active_bars=1,
    )

    assert summer_out.loc[pd.Timestamp("2024-06-03 14:30:00", tz="UTC"), "orb_candidate"] == pytest.approx(1.0)
    assert winter_out.loc[pd.Timestamp("2024-01-03 15:30:00", tz="UTC"), "orb_candidate"] == pytest.approx(1.0)


def test_round1_feature_input_validation_rejects_invalid_direct_api_parameters() -> None:
    frame = _ohlcv()

    with pytest.raises(ValueError, match="post_breakout_active_bars"):
        _orb(frame, post_breakout_active_bars=1.5)
    with pytest.raises(ValueError, match="max_breakouts_per_session"):
        _orb(frame, max_breakouts_per_session=0)
    with pytest.raises(ValueError, match="breakout_buffer_atr"):
        _orb(frame, breakout_buffer_atr=float("nan"))
    with pytest.raises(ValueError, match="min_range_atr"):
        _orb(frame, min_range_atr=float("inf"))
    with pytest.raises(ValueError, match="opening_range_bars"):
        _orb(
            frame,
            sessions=[{**LONDON_SESSION[0], "opening_range_bars": 0}],
        )
