"""Causal MESA, adaptive averages and cycle diagnostics on supplied observations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ._validation import (
    _aligned,
    _validate_integral_parameter as validate_int,
    _validate_real_parameter as validate_float,
    _validate_boolean_parameter as validate_bool,
)
from ._ehlers import (
    EPSILON,
    as_float_array,
    compute_mesa_components,
    compute_supersmoother,
    rolling_min_max,
    normalize_to_unit_interval,
    validate_mama_limits,
)


def _kernel_autocorrelation_periodogram(
    *,
    _input_price_col,
    max_p,
    min_p,
    resolved_window
):
    values = as_float_array(series=_input_price_col)
    periods = np.arange(
        min_p,
        max_p + 1,
        dtype=float
    )
    dominant = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    max_power = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(
        resolved_window - 1,
        values.size
    ):
        sample = values[idx - resolved_window + 1 : idx + 1]
        if not np.isfinite(sample).all():
            continue
        power_values = np.zeros(
            shape=periods.size,
            dtype=float
        )
        for period_idx, period in enumerate(iterable=periods.astype(dtype=int)):
            first = sample[:-period]
            second = sample[period:]
            first = first - np.mean(a=first)
            second = second - np.mean(a=second)
            denominator = np.sqrt(np.sum(a=first * first) * np.sum(a=second * second))
            if denominator <= EPSILON:
                continue
            corr = float(np.sum(a=first * second) / denominator)
            power_values[period_idx] = max(
                corr,
                0.0
            ) ** 2
        total_power = float(np.sum(a=power_values))
        if total_power <= EPSILON:
            continue
        dominant[idx] = float(np.sum(a=periods * power_values) / total_power)
        max_power[idx] = float(np.max(a=power_values))
    return (dominant, max_power)


def autocorrelation_periodogram(
    prices: pd.Series,
    *,
    min_period: int = 10,
    max_period: int = 48,
    window: int = 96
) -> pd.DataFrame:
    """Trailing positive-autocorrelation-squared period estimate and maximum correlation power. This is a weighted period diagnostic over min_period..max_period, not FFT spectral density."""
    _aligned(prices)
    min_p = validate_int(
        value=min_period,
        name="min_period",
        minimum=2
    )
    max_p = validate_int(
        value=max_period,
        name="max_period",
        minimum=2
    )
    resolved_window = validate_int(
        value=window,
        name="window",
        minimum=4
    )
    if min_p > max_p:
        raise ValueError("min_period must be less than or equal to max_period.")
    if resolved_window <= max_p:
        raise ValueError("window must be greater than max_period.")
    result = _kernel_autocorrelation_periodogram(
        _input_price_col=prices,
        max_p=max_p,
        min_p=min_p,
        resolved_window=resolved_window
    )
    return pd.DataFrame(
        data={"period": result[0], "power": result[1]},
        index=prices.index
    )


def _kernel_center_of_gravity(
    *,
    _input_price_col,
    resolved_window
):
    values = as_float_array(series=_input_price_col)
    cog = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    weights = np.arange(
        1.0,
        resolved_window + 1.0
    )
    for idx in range(
        resolved_window - 1,
        values.size
    ):
        sample = values[idx - resolved_window + 1 : idx + 1]
        if not np.isfinite(sample).all():
            continue
        ordered = sample[::-1]
        denominator = float(np.sum(a=ordered))
        if abs(denominator) <= EPSILON:
            continue
        cog[idx] = -float(
            np.dot(
                a=weights,
                b=ordered
            )
        ) / denominator
    return (cog,)


def center_of_gravity(
    prices: pd.Series,
    *,
    window: int = 10
) -> pd.Series:
    """Return the negative weighted-price sum divided by the window price sum.

    Weights run from 1 for the newest observation to window for the oldest.
    Complete finite windows are required; near-zero sums produce NaN. This
    dimensionless float64 oscillator retains the input index."""
    _aligned(prices)
    resolved_window = validate_int(
        value=window,
        name="window",
        minimum=2
    )
    result = _kernel_center_of_gravity(
        _input_price_col=prices,
        resolved_window=resolved_window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="center_of_gravity"
    )


def _kernel_cyber_cycle(
    *,
    _input_price_col,
    a
):
    values = as_float_array(series=_input_price_col)
    smooth = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    cycle = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(values.size):
        if idx < 3:
            if np.isfinite(values[idx]):
                smooth[idx] = values[idx]
            continue
        sample = values[idx - 3 : idx + 1]
        if np.isfinite(sample).all():
            smooth[idx] = (
                values[idx]
                + 2.0 * values[idx - 1]
                + 2.0 * values[idx - 2]
                + values[idx - 3]
            ) / 6.0
    for idx in range(values.size):
        if not np.isfinite(values[idx]):
            continue
        if idx < 2:
            cycle[idx] = 0.0
        elif idx < 7:
            sample = values[idx - 2 : idx + 1]
            if np.isfinite(sample).all():
                cycle[idx] = (
                    values[idx] - 2.0 * values[idx - 1] + values[idx - 2]
                ) / 4.0
        else:
            sample = smooth[idx - 2 : idx + 1]
            if (
                not np.isfinite(sample).all()
                or not np.isfinite(cycle[idx - 1])
                or (not np.isfinite(cycle[idx - 2]))
            ):
                continue
            cycle[idx] = (
                (1.0 - 0.5 * a) ** 2
                * (smooth[idx] - 2.0 * smooth[idx - 1] + smooth[idx - 2])
                + 2.0 * (1.0 - a) * cycle[idx - 1]
                - (1.0 - a) ** 2 * cycle[idx - 2]
            )
    return (cycle,)


def cyber_cycle(
    prices: pd.Series,
    *,
    alpha: float = 0.07
) -> pd.Series:
    """Extract a recursive cycle from four-point smoothed prices.

    Return float64 in price units, seeding the first two finite rows with zero
    and rows 2..6 with second price differences. From row 7 recursion requires
    two prior finite cycle values; a missing state can leave later outputs NaN."""
    _aligned(prices)
    a = validate_float(
        value=alpha,
        name="alpha",
        minimum=0.0,
        maximum=1.0
    )
    result = _kernel_cyber_cycle(
        _input_price_col=prices,
        a=a
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="cyber_cycle"
    )


def _kernel_dominant_cycle_period(*, _input_price_col):
    components = compute_mesa_components(values=as_float_array(series=_input_price_col))
    return (components["smooth_period"],)


def dominant_cycle_period(prices: pd.Series) -> pd.Series:
    """Return the smoothed MESA period estimate in observation counts.

    The recursive estimator starts from period 10 and bounds its internal
    period to [6, 50]. Nonfinite price rows return NaN and retain prior state.
    Output is float64; no calendar frequency is inferred."""
    _aligned(prices)
    result = _kernel_dominant_cycle_period(_input_price_col=prices)
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="dominant_cycle_period"
    )


def _dominant_cycle_phase_resolve_phase_unit(unit: str) -> str:
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be one of: degrees, radians.")
    normalized = unit.strip().lower()
    if normalized not in _PHASE_UNIT_ALIASES:
        raise ValueError("unit must be one of: degrees, radians.")
    return _PHASE_UNIT_ALIASES[normalized]


_PHASE_UNIT_ALIASES = {
    "degrees": "degrees",
    "degree": "degrees",
    "deg": "degrees",
    "radians": "radians",
    "radian": "radians",
    "rad": "radians",
}


def _kernel_dominant_cycle_phase(
    *,
    _input_price_col,
    phase_unit
):
    components = compute_mesa_components(values=as_float_array(series=_input_price_col))
    phase = components["phase"]
    if phase_unit == "radians":
        phase = np.deg2rad(phase)
    return (phase,)


def dominant_cycle_phase(
    prices: pd.Series,
    *,
    unit: str = "degrees"
) -> pd.Series:
    """Return causal MESA phase in degrees by default, or radians. Preserve the original index, recursive initialization and missing-value state convention."""
    _aligned(prices)
    phase_unit = _dominant_cycle_phase_resolve_phase_unit(unit=unit)
    result = _kernel_dominant_cycle_phase(
        _input_price_col=prices,
        phase_unit=phase_unit
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="dominant_cycle_phase"
    )


def _kernel_even_better_sinewave(
    *,
    _input_price_col,
    resolved_duration,
    resolved_power_window,
    resolved_smoothing
):
    values = as_float_array(series=_input_price_col)
    high_pass = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    hp_state = np.zeros(
        shape=values.size,
        dtype=float
    )
    angle = 2.0 * np.pi / resolved_duration
    alpha = (1.0 - np.sin(angle)) / np.cos(angle)
    for idx in range(values.size):
        if (
            idx == 0
            or not np.isfinite(values[idx])
            or (not np.isfinite(values[idx - 1]))
        ):
            continue
        hp_state[idx] = (
            0.5 * (1.0 + alpha) * (values[idx] - values[idx - 1])
            + alpha * hp_state[idx - 1]
        )
        high_pass[idx] = hp_state[idx]
    filtered = compute_supersmoother(
        values=high_pass,
        period=resolved_smoothing
    )
    wave = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(
        resolved_power_window - 1,
        values.size
    ):
        sample = filtered[idx - resolved_power_window + 1 : idx + 1]
        if not np.isfinite(sample).all():
            continue
        numerator = float(np.mean(a=sample))
        power = float(np.mean(a=sample * sample))
        if power <= EPSILON:
            continue
        wave[idx] = numerator / np.sqrt(power)
    return (np.clip(
        a=wave,
        a_min=-1.0,
        a_max=1.0
    ),)


def even_better_sinewave(
    prices: pd.Series,
    *,
    duration: int = 40,
    smoothing_period: int = 10,
    power_window: int = 3
) -> pd.Series:
    """Normalize smoothed high-pass prices by trailing root mean power.

    Return a float64 oscillator clipped to [-1, 1]. Duration, smoothing and
    power windows count observations. Incomplete or nonfinite power windows,
    and power at or below epsilon, yield NaN; prices are never filled."""
    _aligned(prices)
    resolved_duration = validate_int(
        value=duration,
        name="duration",
        minimum=4
    )
    resolved_smoothing = validate_int(
        value=smoothing_period,
        name="smoothing_period",
        minimum=2
    )
    resolved_power_window = validate_int(
        value=power_window,
        name="power_window",
        minimum=1
    )
    result = _kernel_even_better_sinewave(
        _input_price_col=prices,
        resolved_duration=resolved_duration,
        resolved_power_window=resolved_power_window,
        resolved_smoothing=resolved_smoothing
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="even_better_sinewave"
    )


def _kernel_fama(
    *,
    _input_price_col,
    fast_limit,
    slow_limit
):
    components = compute_mesa_components(
        values=as_float_array(series=_input_price_col),
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    return (components["fama"],)


def fama(
    prices: pd.Series,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05
) -> pd.Series:
    """Return the following adaptive moving average driven by MAMA.

    MESA phase changes set the adaptive coefficient within the supplied
    limits; FAMA uses half that coefficient to smooth MAMA. Output is float64
    in price units, seeded by the first finite price and retained across gaps."""
    _aligned(prices)
    validate_mama_limits(
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    result = _kernel_fama(
        _input_price_col=prices,
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="fama"
    )


def _kernel_fisher_transform(
    *,
    _input_price_col,
    clip_value,
    resolved_window
):
    values = as_float_array(series=_input_price_col)
    smoothed = np.zeros(
        shape=values.size,
        dtype=float
    )
    fisher = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(values.size):
        min_max = rolling_min_max(
            values=values,
            idx=idx,
            window=resolved_window
        )
        if min_max is None:
            continue
        low, high = min_max
        raw = normalize_to_unit_interval(
            value=values[idx],
            low=low,
            high=high
        )
        previous_smoothed = smoothed[idx - 1] if idx > 0 else 0.0
        smoothed[idx] = np.clip(
            a=0.33 * raw + 0.67 * previous_smoothed,
            a_min=-clip_value,
            a_max=clip_value
        )
        previous_fisher = (
            fisher[idx - 1] if idx > 0 and np.isfinite(fisher[idx - 1]) else 0.0
        )
        fisher[idx] = (
            0.5 * np.log((1.0 + smoothed[idx]) / (1.0 - smoothed[idx]))
            + 0.5 * previous_fisher
        )
    return (fisher,)


def fisher_transform(
    prices: pd.Series,
    *,
    window: int = 10,
    clip: float = 0.999
) -> pd.Series:
    """Recursively transform trailing min/max normalized prices with a log ratio.

    Complete finite windows are mapped to [-1, 1], exponentially smoothed
    and clipped before the Fisher log transform. Float64 output is unbounded;
    flat windows use zero normalization, and unavailable windows return NaN."""
    _aligned(prices)
    resolved_window = validate_int(
        value=window,
        name="window",
        minimum=2
    )
    clip_value = validate_float(
        value=clip,
        name="clip",
        minimum=0.1,
        maximum=0.999999
    )
    result = _kernel_fisher_transform(
        _input_price_col=prices,
        clip_value=clip_value,
        resolved_window=resolved_window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="fisher_transform"
    )


def _kernel_frama(
    *,
    _input_price_col,
    _input_high_col,
    _input_low_col,
    fast,
    resolved_window,
    slow
):
    price = as_float_array(series=_input_price_col)
    high = as_float_array(series=_input_high_col)
    low = as_float_array(series=_input_low_col)
    frama = np.full(
        shape=price.size,
        fill_value=np.nan,
        dtype=float
    )
    alpha_values = np.full(
        shape=price.size,
        fill_value=np.nan,
        dtype=float
    )
    dimensions = np.full(
        shape=price.size,
        fill_value=np.nan,
        dtype=float
    )
    half = resolved_window // 2
    fast_alpha = 2.0 / (fast + 1.0)
    slow_alpha = 2.0 / (slow + 1.0)
    previous = np.nan
    for idx in range(price.size):
        if not np.isfinite(price[idx]):
            continue
        if not np.isfinite(previous):
            previous = price[idx]
        if idx + 1 < resolved_window:
            frama[idx] = price[idx]
            previous = frama[idx]
            continue
        start = idx - resolved_window + 1
        high_window = high[start : idx + 1]
        low_window = low[start : idx + 1]
        if not np.isfinite(high_window).all() or not np.isfinite(low_window).all():
            continue
        n1 = (np.max(a=high_window[:half]) - np.min(a=low_window[:half])) / half
        n2 = (np.max(a=high_window[half:]) - np.min(a=low_window[half:])) / half
        n3 = (np.max(a=high_window) - np.min(a=low_window)) / resolved_window
        if n1 > EPSILON and n2 > EPSILON and (n3 > EPSILON):
            dimension = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0)
        else:
            dimension = 1.0
        alpha = float(np.exp(-4.6 * (dimension - 1.0)))
        alpha = min(
            fast_alpha,
            max(
                slow_alpha,
                alpha
            )
        )
        current = alpha * price[idx] + (1.0 - alpha) * previous
        frama[idx] = current
        alpha_values[idx] = alpha
        dimensions[idx] = dimension
        previous = current
    return (frama, alpha_values, dimensions)


def frama(
    prices: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    window: int = 16,
    fast_period: int = 4,
    slow_period: int = 300
) -> pd.DataFrame:
    """Return frama, alpha and dimension float64 columns on the supplied index.

    Two half-window high/low ranges determine fractal dimension and an adaptive
    smoothing coefficient bounded by fast/slow periods. Before a full window,
    FRAMA copies finite current prices while diagnostics remain NaN. Missing
    windows skip the update and preserve the last finite moving-average state."""
    _aligned(
        prices,
        high,
        low
    )
    resolved_window = validate_int(
        value=window,
        name="window",
        minimum=4
    )
    if resolved_window % 2 != 0:
        raise ValueError("window must be an even integer.")
    fast = validate_int(
        value=fast_period,
        name="fast_period",
        minimum=1
    )
    slow = validate_int(
        value=slow_period,
        name="slow_period",
        minimum=2
    )
    if fast >= slow:
        raise ValueError("fast_period must be less than slow_period.")
    result = _kernel_frama(
        _input_price_col=prices,
        _input_high_col=high,
        _input_low_col=low,
        fast=fast,
        resolved_window=resolved_window,
        slow=slow
    )
    return pd.DataFrame(
        data={"frama": result[0], "alpha": result[1], "dimension": result[2]},
        index=prices.index
    )


def _kernel_homodyne_discriminator(
    *,
    _input_price_col,
    use_smoothed_period
):
    components = compute_mesa_components(values=as_float_array(series=_input_price_col))
    return (components["smooth_period" if use_smoothed_period else "period"],)


def homodyne_discriminator(
    prices: pd.Series,
    *,
    use_smoothed_period: bool = False
) -> pd.Series:
    """Return the MESA homodyne period estimate in observation counts.

    Select the raw or smoothed period with use_smoothed_period. The internal
    estimator starts at 10 and bounds period to [6, 50]. Missing prices leave
    prior state intact and return NaN; output is float64."""
    _aligned(prices)
    validate_bool(
        value=use_smoothed_period,
        name="use_smoothed_period"
    )
    result = _kernel_homodyne_discriminator(
        _input_price_col=prices,
        use_smoothed_period=use_smoothed_period
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="homodyne_discriminator"
    )


def _kernel_instantaneous_trendline(
    *,
    _input_price_col,
    a
):
    values = as_float_array(series=_input_price_col)
    trendline = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    trigger_values = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(values.size):
        if not np.isfinite(values[idx]):
            continue
        if idx < 2:
            trendline[idx] = values[idx]
        elif idx < 7:
            sample = values[idx - 2 : idx + 1]
            if np.isfinite(sample).all():
                trendline[idx] = (
                    values[idx] + 2.0 * values[idx - 1] + values[idx - 2]
                ) / 4.0
        else:
            sample = values[idx - 2 : idx + 1]
            if (
                not np.isfinite(sample).all()
                or not np.isfinite(trendline[idx - 1])
                or (not np.isfinite(trendline[idx - 2]))
            ):
                continue
            trendline[idx] = (
                (a - a * a / 4.0) * values[idx]
                + 0.5 * a * a * values[idx - 1]
                - (a - 0.75 * a * a) * values[idx - 2]
                + 2.0 * (1.0 - a) * trendline[idx - 1]
                - (1.0 - a) ** 2 * trendline[idx - 2]
            )
        if idx >= 2 and np.isfinite(trendline[idx]) and np.isfinite(trendline[idx - 2]):
            trigger_values[idx] = 2.0 * trendline[idx] - trendline[idx - 2]
    return (trendline, trigger_values)


def instantaneous_trendline(
    prices: pd.Series,
    *,
    alpha: float = 0.07
) -> pd.DataFrame:
    """Return trendline and trigger float64 columns in price units.

    The first two rows copy prices; rows 2..6 use a three-point smoother before
    recursive updates start. Trigger is 2 * trendline[t] - trendline[t-2].
    A missing recursive state can leave later outputs NaN without an implicit reset."""
    _aligned(prices)
    a = validate_float(
        value=alpha,
        name="alpha",
        minimum=0.0,
        maximum=1.0
    )
    result = _kernel_instantaneous_trendline(
        _input_price_col=prices,
        a=a
    )
    return pd.DataFrame(
        data={"trendline": result[0], "trigger": result[1]},
        index=prices.index
    )


def _kernel_inverse_fisher_transform(
    *,
    _input_input_col,
    normalize_input,
    resolved_scale,
    resolved_window
):
    values = as_float_array(series=_input_input_col)
    transformed = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(values.size):
        if not np.isfinite(values[idx]):
            continue
        if normalize_input:
            min_max = rolling_min_max(
                values=values,
                idx=idx,
                window=resolved_window
            )
            if min_max is None:
                continue
            low, high = min_max
            value = normalize_to_unit_interval(
                value=values[idx],
                low=low,
                high=high
            ) * resolved_scale
        else:
            value = values[idx] * resolved_scale
        transformed[idx] = np.tanh(value)
    return (transformed,)


def inverse_fisher_transform(
    prices: pd.Series,
    *,
    window: int = 10,
    scale: float = 1.0,
    normalize: bool = True
) -> pd.Series:
    """Return tanh(scale * value), optionally after trailing min/max normalization.

    Normalized mode requires complete finite windows and maps flat windows to
    zero. Raw mode transforms each finite observation directly. Float64 output
    lies in [-1, 1]; missing inputs remain NaN."""
    _aligned(prices)
    resolved_window = validate_int(
        value=window,
        name="window",
        minimum=2
    )
    resolved_scale = validate_float(
        value=scale,
        name="scale",
        minimum=0.0
    )
    normalize_input = validate_bool(
        value=normalize,
        name="normalize"
    )
    result = _kernel_inverse_fisher_transform(
        _input_input_col=prices,
        normalize_input=normalize_input,
        resolved_scale=resolved_scale,
        resolved_window=resolved_window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="inverse_fisher_transform"
    )


def _kernel_laguerre_rsi(
    *,
    _input_price_col,
    percent,
    resolved_gamma
):
    values = as_float_array(series=_input_price_col)
    l0 = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    l1 = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    l2 = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    l3 = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    rsi = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    prev_l0 = prev_l1 = prev_l2 = prev_l3 = np.nan
    for idx, price in enumerate(iterable=values):
        if not np.isfinite(price):
            continue
        if not np.isfinite(prev_l0):
            prev_l0 = prev_l1 = prev_l2 = prev_l3 = price
        l0[idx] = (1.0 - resolved_gamma) * price + resolved_gamma * prev_l0
        l1[idx] = -resolved_gamma * l0[idx] + prev_l0 + resolved_gamma * prev_l1
        l2[idx] = -resolved_gamma * l1[idx] + prev_l1 + resolved_gamma * prev_l2
        l3[idx] = -resolved_gamma * l2[idx] + prev_l2 + resolved_gamma * prev_l3
        cu = 0.0
        cd = 0.0
        for first, second in (
            (l0[idx], l1[idx]),
            (l1[idx], l2[idx]),
            (l2[idx], l3[idx]),
        ):
            if first >= second:
                cu += first - second
            else:
                cd += second - first
        total = cu + cd
        rsi[idx] = cu / total if total > 0.0 else 0.0
        prev_l0, prev_l1, prev_l2, prev_l3 = (l0[idx], l1[idx], l2[idx], l3[idx])
    return (rsi * 100.0 if percent else rsi,)


def laguerre_rsi(
    prices: pd.Series,
    *,
    gamma: float = 0.5,
    as_percent: bool = False
) -> pd.Series:
    """Return the four-stage Laguerre gain/loss oscillator with smoothing gamma.

    Stages are seeded with the first finite price; nonfinite rows return NaN
    and retain prior stages. Float64 output is on [0, 1], or [0, 100] when
    as_percent=True. A zero gain-plus-loss denominator produces zero."""
    _aligned(prices)
    resolved_gamma = validate_float(
        value=gamma,
        name="gamma",
        minimum=0.0,
        maximum=1.0
    )
    percent = validate_bool(
        value=as_percent,
        name="as_percent"
    )
    result = _kernel_laguerre_rsi(
        _input_price_col=prices,
        percent=percent,
        resolved_gamma=resolved_gamma
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="laguerre_rsi"
    )


def _kernel_mama(
    *,
    _input_price_col,
    fast_limit,
    slow_limit
):
    components = compute_mesa_components(
        values=as_float_array(series=_input_price_col),
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    return (components["mama"],)


def mama(
    prices: pd.Series,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05
) -> pd.Series:
    """Return the MESA adaptive moving average in supplied price units.

    Phase changes set a recursive coefficient bounded by fast_limit and
    slow_limit. The first finite price seeds the float64 average; nonfinite
    rows return NaN and preserve the prior adaptive state."""
    _aligned(prices)
    validate_mama_limits(
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    result = _kernel_mama(
        _input_price_col=prices,
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="mama"
    )


def _kernel_sinewave_indicator(
    *,
    _input_price_col,
    lead
):
    phase = compute_mesa_components(values=as_float_array(series=_input_price_col))["phase"]
    return (np.sin(np.deg2rad(phase)), np.sin(np.deg2rad(phase + lead)))


def sinewave_indicator(
    prices: pd.Series,
    *,
    lead_degrees: float = 45.0
) -> pd.DataFrame:
    """Return sine and lead_sine float64 columns from causal MESA phase.

    Lead is a phase offset in degrees, not a shift toward future observations.
    Both columns lie in [-1, 1]; unavailable phase rows remain NaN. MESA retains
    prior recursive state across nonfinite prices."""
    _aligned(prices)
    lead = validate_float(
        value=lead_degrees,
        name="lead_degrees"
    )
    result = _kernel_sinewave_indicator(
        _input_price_col=prices,
        lead=lead
    )
    return pd.DataFrame(
        data={"sine": result[0], "lead_sine": result[1]},
        index=prices.index
    )


def mesa_components(
    prices: pd.Series,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05
) -> pd.DataFrame:
    """Compute period, smooth_period, phase, delta_phase, alpha, mama and fama once.

    Phase quantities are degrees; period quantities count observations. MAMA/FAMA
    have the supplied price units. Limits bound adaptive smoothing coefficients.
    Return seven float64 columns on the unchanged index. Nonfinite rows remain
    unavailable and retain prior recursive state, without filling prices.
    """
    _aligned(prices)
    return pd.DataFrame(
        data=compute_mesa_components(
            values=as_float_array(series=prices),
            fast_limit=fast_limit,
            slow_limit=slow_limit
        ),
        index=prices.index
    )
