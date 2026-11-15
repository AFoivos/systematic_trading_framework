"""Directional movement and EMA trend oscillators."""

from __future__ import annotations

from ._validation import _aligned

import numpy as np
import pandas as pd

from .moving_averages import compute_ema, wilder_smooth
from .volatility import compute_atr


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14
) -> pd.DataFrame:
    """Return Wilder-smoothed +DI, -DI and ADX columns on the supplied bar index.

    Use high/low changes, true range and SMA-seeded Wilder smoothing over ``window``
    observations. DI and ADX use a 0–100 scale. The second smoothing stage delays
    ADX availability beyond the initial DI warm-up; zero directional sums stay NaN.
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        cond=(up_move > down_move) & (up_move > 0),
        other=0.0
    )
    minus_dm = down_move.where(
        cond=(down_move > up_move) & (down_move > 0),
        other=0.0
    )

    atr = compute_atr(
        high=high,
        low=low,
        close=close,
        window=window,
        method="wilder"
    )
    plus_di = 100 * (wilder_smooth(
        series=plus_dm,
        window=window
    ) / atr)
    minus_di = 100 * (wilder_smooth(
        series=minus_dm,
        window=window
    ) / atr)
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(
        to_replace=0,
        value=np.nan
    ) * 100
    adx = wilder_smooth(
        series=dx,
        window=window
    )

    return pd.DataFrame(
        data={
            f"plus_di_{window}": plus_di,
            f"minus_di_{window}": minus_di,
            f"adx_{window}": adx,
        }
    )


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.DataFrame:
    """Return MACD, its EMA signal line and their difference in price units.

    Fast and slow EMAs use ``adjust=False`` on supplied close observations. The
    signal EMA starts at the first MACD value, with no extra warm-up masking.
    """
    result = macd_from_ema(
        fast_ema=compute_ema(
            prices=close,
            span=fast
        ),
        slow_ema=compute_ema(
            prices=close,
            span=slow
        ),
        signal=signal
    )
    return result.rename(
        columns={
            "macd": f"macd_{fast}_{slow}",
            "signal": f"macd_signal_{signal}",
            "histogram": f"macd_hist_{fast}_{slow}_{signal}",
        }
    )


def compute_ppo(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    *,
    ppo_col: str | None = None,
    ppo_signal_col: str | None = None,
    ppo_hist_col: str | None = None
) -> pd.DataFrame:
    """Return fractional PPO, its EMA signal line and their difference.

    Compute (fast EMA - slow EMA) / slow EMA using ``adjust=False``. Values are
    fractions, without a factor of 100. Optional output names must be nonempty and
    unique; defaults include the configured spans. Preserve the input index.
    """
    provided_output_cols = (ppo_col, ppo_signal_col, ppo_hist_col)
    if any(
        col is not None and (not isinstance(col, str) or not col.strip())
        for col in provided_output_cols
    ):
        raise ValueError("PPO output columns must be non-empty strings.")
    output_cols = (
        ppo_col or f"ppo_{fast}_{slow}",
        ppo_signal_col or f"ppo_signal_{signal}",
        ppo_hist_col or f"ppo_hist_{fast}_{slow}_{signal}",
    )
    if len(set(output_cols)) != len(output_cols):
        raise ValueError("PPO output columns must be unique.")

    result = ppo_from_ema(
        fast_ema=compute_ema(
            prices=close,
            span=fast
        ),
        slow_ema=compute_ema(
            prices=close,
            span=slow
        ),
        signal=signal
    )
    return result.rename(
        columns=dict(
            zip(
                ("ppo", "signal", "histogram"),
                output_cols
            )
        )
    )


__all__ = [
    "compute_adx",
    "compute_macd",
    "compute_ppo",
    "macd_from_ema",
    "ppo_from_ema",
]


def _ema_oscillator(
    fast_ema: pd.Series,
    slow_ema: pd.Series,
    *,
    signal: int,
    fractional: bool
) -> tuple[pd.Series, pd.Series, pd.Series]:
    difference = fast_ema.astype(dtype=float) - slow_ema.astype(dtype=float)
    oscillator = difference / slow_ema.astype(dtype=float) if fractional else difference
    signal_line = compute_ema(
        prices=oscillator,
        span=signal
    )
    return oscillator, signal_line, oscillator - signal_line


def macd_from_ema(
    fast_ema: pd.Series,
    slow_ema: pd.Series,
    *,
    signal: int = 9
) -> pd.DataFrame:
    """Return macd, signal and histogram from supplied, identically indexed EMAs.

    Inputs must already use the intended fast/slow spans and smoothing conventions.
    Only the signal EMA is calculated here (adjust=False, no extra warm-up).
    Output is float64 in input units; input Series are not modified.
    """
    _aligned(fast_ema, slow_ema)
    values = _ema_oscillator(
        fast_ema=fast_ema,
        slow_ema=slow_ema,
        signal=signal,
        fractional=False
    )
    return pd.DataFrame(
        data=dict(
            zip(
                ("macd", "signal", "histogram"),
                values
            )
        ),
        index=fast_ema.index
    )


def ppo_from_ema(
    fast_ema: pd.Series,
    slow_ema: pd.Series,
    *,
    signal: int = 9
) -> pd.DataFrame:
    """Return ppo, signal and histogram from supplied, identically indexed EMAs.

    PPO is (fast-slow)/slow as a fraction, with no factor of 100. Preserve zero
    denominator NaN/Inf outcomes. Only the signal EMA is calculated here;
    results are float64 and inputs retain their original values and names.
    """
    _aligned(fast_ema, slow_ema)
    values = _ema_oscillator(
        fast_ema=fast_ema,
        slow_ema=slow_ema,
        signal=signal,
        fractional=True
    )
    return pd.DataFrame(
        data=dict(
            zip(
                ("ppo", "signal", "histogram"),
                values
            )
        ),
        index=fast_ema.index
    )
