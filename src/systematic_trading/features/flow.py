"""Pure trade/book flow components, trailing imbalance and volume-bucket VPIN."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._rolling import rolling_values
from ._validation import (
    _aligned,
    _validate_boolean_parameter,
    _validate_integral_parameter,
    positive_float,
    finite_non_negative,
)


def _total_flow_values(
    buy,
    sell
):
    return buy + sell


def _trade_flow_values(
    buy: pd.Series,
    sell: pd.Series
) -> tuple[pd.Series, pd.Series]:
    return buy - sell, _total_flow_values(
        buy=buy,
        sell=sell
    )


def trade_flow_components(
    buy_volume: pd.Series,
    sell_volume: pd.Series
) -> pd.DataFrame:
    """Return float64 signed_flow=buy-sell and total_flow=buy+sell on the input index.

    Inputs must be numeric Series with identical indices. Units follow the supplied
    trade volumes. Missing arithmetic remains missing; no sorting, filling, clipping
    or trade-side classification is performed. Reuse the two output columns when
    several downstream calculations need the same volume components.
    """
    _aligned(buy_volume, sell_volume)
    signed, total = _trade_flow_values(
        buy=buy_volume.astype(dtype=float),
        sell=sell_volume.astype(dtype=float)
    )
    return pd.DataFrame(
        data={"signed_flow": signed, "total_flow": total},
        index=buy_volume.index
    )


def _book_flow_values(
    bid_price: pd.Series,
    ask_price: pd.Series,
    bid_size: pd.Series,
    ask_size: pd.Series,
    *,
    require_finite: bool = False
) -> tuple[pd.Series, pd.Series]:
    previous_bid = bid_price.shift(periods=1)
    previous_ask = ask_price.shift(periods=1)
    previous_bid_size = bid_size.shift(periods=1)
    previous_ask_size = ask_size.shift(periods=1)
    bid_up, bid_down = bid_price >= previous_bid, bid_price <= previous_bid
    ask_down, ask_up = ask_price <= previous_ask, ask_price >= previous_ask
    bid_component = pd.Series(
        data=0.0,
        index=bid_price.index,
        dtype="float64"
    )
    ask_component = pd.Series(
        data=0.0,
        index=bid_price.index,
        dtype="float64"
    )
    bid_component.loc[bid_up] += bid_size.loc[bid_up]
    bid_component.loc[bid_down] -= previous_bid_size.loc[bid_down]
    ask_component.loc[ask_down] -= ask_size.loc[ask_down]
    ask_component.loc[ask_up] += previous_ask_size.loc[ask_up]
    raw = (bid_component + ask_component).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    total = _total_flow_values(
        buy=bid_size,
        sell=ask_size
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    if len(raw):
        raw.iloc[0] = np.nan
    if require_finite:
        available = pd.Series(
            data=True,
            index=bid_price.index
        )
        for value in (
            bid_price,
            ask_price,
            bid_size,
            ask_size,
            previous_bid,
            previous_ask,
            previous_bid_size,
            previous_ask_size,
        ):
            available &= np.isfinite(value)
        raw = raw.where(cond=available)
    return raw, total


def book_flow_components(
    bid_price: pd.Series,
    ask_price: pd.Series,
    bid_size: pd.Series,
    ask_size: pd.Series
) -> pd.DataFrame:
    """Return float64 signed_flow and total_flow from successive top-of-book quotes.

    A rising bid adds current bid size; a falling bid subtracts previous size.
    A falling ask subtracts current ask size; a rising ask adds previous size.
    Equal prices apply both terms. total_flow is current bid_size+ask_size, not
    executed volume. The first signed_flow is NaN. Any missing/nonfinite current
    or previous price/size makes signed_flow unavailable; total_flow depends only
    on current sizes. All inputs require the same index. No quote repair, inferred
    trades, elapsed-time aggregation or canonical market-data schema is applied.
    """
    _aligned(
        bid_price,
        ask_price,
        bid_size,
        ask_size
    )
    values = tuple(value.astype(dtype=float) for value in (bid_price, ask_price, bid_size, ask_size))
    signed, total = _book_flow_values(
        *values,
        require_finite=True
    )
    return pd.DataFrame(
        data={"signed_flow": signed, "total_flow": total},
        index=bid_price.index
    )


def _flow_imbalance_values(
    signed: pd.Series,
    total: pd.Series | None,
    *,
    window: int,
    normalize: bool,
    always_roll: bool = False
) -> pd.Series:
    """Own aggregation/division; always_roll retains VPIN's one-row NaN/Inf policy."""
    if window > 1 or always_roll:
        signed = rolling_values(
            series=signed,
            statistic="sum",
            window=window,
            min_periods=window
        )
        if normalize:
            total = rolling_values(
                series=total,
                statistic="sum",
                window=window,
                min_periods=window
            )
    return signed / total.replace(
        to_replace=0.0,
        value=np.nan
    ) if normalize else signed


def rolling_flow_imbalance(
    signed_flow: pd.Series,
    total_flow: pd.Series | None = None,
    *,
    window: int = 1,
    normalize: bool = False
) -> pd.Series:
    """Sum supplied signed flow, optionally dividing by the full-window total flow.

    Return float64 on the unchanged index. window counts observations; windows
    larger than one require every observation, with pandas rolling nonfinite
    behavior. window=1 uses direct arithmetic. normalize=True requires an aligned
    total_flow; zero totals become NaN. No clipping or inferred buy/sell data is
    used. With normalize=False, a supplied total_flow is checked for index
    agreement but is not aggregated or used in the numerical result.
    """
    _aligned(signed_flow, *(() if total_flow is None else (total_flow,)))
    window = _validate_integral_parameter(value=window, name="window")
    _validate_boolean_parameter(value=normalize, name="normalize")
    if normalize and total_flow is None:
        raise ValueError("total_flow is required when normalize=True.")
    total = total_flow.astype(dtype=float) if normalize else None
    result = _flow_imbalance_values(
        signed=signed_flow.astype(dtype=float),
        total=total,
        window=window,
        normalize=normalize
    )
    return result.rename(index="flow_imbalance")


def _bucketed_vpin(
    signed_volume: np.ndarray,
    total_volume: np.ndarray,
    *,
    index: pd.Index,
    bucket_volume: float,
    window: int
) -> pd.Series:
    bucket_volume = positive_float(
        value=bucket_volume,
        field="bucket_volume"
    )
    values = np.full(
        shape=total_volume.size,
        fill_value=np.nan,
        dtype=float
    )
    bucket_imbalances: list[float] = []
    current_volume = 0.0
    current_signed = 0.0
    last_vpin = np.nan
    for idx, (signed, volume) in enumerate(
        iterable=zip(
            signed_volume,
            total_volume,
            strict=True
        )
    ):
        if not np.isfinite(signed) or not np.isfinite(volume) or volume < 0.0:
            values[idx] = last_vpin
            continue
        remaining = float(volume)
        signed_density = 0.0 if volume == 0.0 else float(signed) / float(volume)
        while remaining > 0.0:
            fill = min(
                bucket_volume - current_volume,
                remaining
            )
            next_remaining = remaining - fill
            next_volume = current_volume + fill
            if (
                fill <= 0.0
                or next_remaining >= remaining
                or next_volume <= current_volume
            ):
                raise ValueError("bucket_volume cannot make numerical progress with the supplied volumes.")
            current_volume = next_volume
            current_signed += fill * signed_density
            remaining = next_remaining
            if current_volume >= bucket_volume - 1e-12:
                bucket_imbalances.append(abs(current_signed))
                if len(bucket_imbalances) >= window:
                    last_vpin = float(np.mean(a=bucket_imbalances[-window:]) / bucket_volume)
                current_volume = 0.0
                current_signed = 0.0
        values[idx] = last_vpin
    return pd.Series(
        data=values,
        index=index,
        dtype="float64"
    )


def _vpin_values(
    signed: pd.Series,
    total: pd.Series,
    *,
    window: int,
    bucket_volume: float | None
) -> pd.Series:
    if bucket_volume is None:
        return _flow_imbalance_values(
            signed=signed.abs(),
            total=total,
            window=window,
            normalize=True,
            always_roll=True
        )
    return _bucketed_vpin(
        signed_volume=signed.to_numpy(dtype=float),
        total_volume=total.to_numpy(dtype=float),
        index=signed.index,
        bucket_volume=bucket_volume,
        window=window
    )


def vpin(
    signed_volume: pd.Series,
    total_volume: pd.Series,
    *,
    window: int = 50,
    bucket_volume: float | None = None
) -> pd.Series:
    """Return float64 volume imbalance from supplied signed and total trade volumes.

    Bar mode sums abs(signed_volume) and total_volume over a complete trailing
    observation window, then divides, masking zero denominators. It is a bar
    imbalance proxy, not volume-clock VPIN. Bucket mode allocates each row at its
    constant signed-volume density across fixed-volume buckets and averages the
    last window completed absolute imbalances / bucket_volume. Partial buckets
    persist locally; outputs carry the latest completed estimate, initially NaN.
    Nonfinite rows or negative total volumes skip bucket updates and retain the
    previous output/state. Zero-volume rows do not advance buckets. This output
    convention does not fill observations. bucket_volume must be finite/positive;
    unrepresentable numerical progress raises ValueError. No clipping is applied:
    values lie in [0,1] only for consistent signed/total inputs. No sorting, trade
    classification, calendar or external state is inferred.
    """
    _aligned(signed_volume, total_volume)
    window = _validate_integral_parameter(value=window, name="window")
    if bucket_volume is not None:
        bucket_volume = positive_float(
            value=bucket_volume,
            field="bucket_volume"
        )
    return _vpin_values(
        signed=signed_volume.astype(dtype=float),
        total=total_volume.astype(dtype=float),
        window=window,
        bucket_volume=bucket_volume
    ).rename(index="vpin")


def _signed_volume_values(
    volume: pd.Series,
    pressure: pd.Series
) -> pd.Series:
    return volume * pressure


def _volume_pressure_values(
    volume: pd.Series,
    pressure: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series]:
    signed = _signed_volume_values(
        volume=volume,
        pressure=pressure
    )
    return signed, (volume + signed) / 2.0, (volume - signed) / 2.0


def volume_from_pressure(
    volume: pd.Series,
    pressure: pd.Series,
    *,
    eps: float = 0.0
) -> pd.DataFrame:
    """Return signed/buy/sell volume proxies and normalized_flow_proxy from pressure.

    Require identical Series indices. Finite volume>=0 and pressure in [-1,1]
    define each row's domain; otherwise all outputs are NaN. signed=volume*pressure,
    buy=(volume+signed)/2 and sell=(volume-signed)/2. Normalization divides signed
    by supplied volume only when volume>eps. Thus zero volume gives three zeros
    and a missing normalized result. Outputs are float64; arithmetic overflow
    becomes NaN. These are allocations from supplied pressure, not observed trade
    classifications. No clipping, filling, I/O or hidden data access is performed.
    """
    _aligned(volume, pressure)
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    volume, pressure = volume.astype(dtype=float), pressure.astype(dtype=float)
    valid = (
        np.isfinite(volume)
        & np.isfinite(pressure)
        & volume.ge(other=0.0)
        & pressure.between(
            left=-1.0,
            right=1.0
        )
    )
    available_volume = volume.where(cond=valid)
    signed, buy, sell = _volume_pressure_values(
        volume=available_volume,
        pressure=pressure.where(cond=valid)
    )
    normalized = _flow_imbalance_values(
        signed=signed,
        total=available_volume.where(cond=available_volume > eps),
        window=1,
        normalize=True
    )
    return pd.DataFrame(
        data={
            "signed_volume_proxy": signed,
            "buy_volume_proxy": buy,
            "sell_volume_proxy": sell,
            "normalized_flow_proxy": normalized,
        },
        index=volume.index
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
