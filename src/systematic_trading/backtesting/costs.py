"""Fill-price adjustments and transaction costs on supplied prices and weights."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Literal, TypeVar

import numpy as np
import pandas as pd

from ..features._validation import finite_non_negative, positive_float
from ..features.quotes import _spread_values

_Turnover = TypeVar(
    "_Turnover",
    float,
    pd.Series
)


@dataclass(frozen=True)
class TradePnL:
    """Round-trip return components expressed per unit of initial equity."""

    entry_price: float
    exit_price: float
    gross_return: float
    commission: float
    slippage: float
    total_cost: float
    net_return: float
    gross_r: float | None
    net_r: float | None
    transaction_cost_r: float | None


def _turnover_cost_values(
    turnover: _Turnover,
    *,
    rate: float
) -> _Turnover:
    return turnover * rate


def _spread_execution_price(
    *,
    bid: float,
    ask: float,
    is_buy: bool,
    reference_price: float | None,
    spread: float | None = None
) -> float:
    if reference_price is None:
        return ask if is_buy else bid
    if spread is None:
        spread = _spread_values(
            bid=bid,
            ask=ask
        )
    half_spread = 0.5 * spread
    return reference_price + half_spread if is_buy else reference_price - half_spread


def _slipped_execution_price(
    price: float,
    *,
    is_buy: bool,
    slippage: float
) -> float:
    factor = 1.0 + slippage if is_buy else 1.0 - slippage
    return price * factor


def _side_return_values(
    *,
    is_short: bool,
    entry_price: float,
    exit_price: float
) -> float:
    ratio = float(exit_price) / float(entry_price)
    return 1.0 - ratio if is_short else ratio - 1.0


def _trade_cost_components(
    *,
    gross: float,
    gross_after_slippage: float,
    commission: float
) -> tuple[float, float, float]:
    slippage = max(
        gross - gross_after_slippage,
        0.0
    )
    total = commission + slippage
    return slippage, total, gross - total


def _trade_pnl_values(
    *,
    is_short: bool,
    size: float,
    entry: float,
    exit_price: float,
    commission_rate: float,
    entry_slippage: float,
    exit_slippage: float,
    risk_capital: float | None,
    validate_adjusted_prices: bool = False
) -> TradePnL:
    filled_entry = _slipped_execution_price(
        price=entry,
        is_buy=not is_short,
        slippage=entry_slippage
    )
    filled_exit = _slipped_execution_price(
        price=exit_price,
        is_buy=is_short,
        slippage=exit_slippage
    )
    if validate_adjusted_prices:
        filled_entry = positive_float(
            value=filled_entry,
            field="adjusted entry price"
        )
        filled_exit = positive_float(
            value=filled_exit,
            field="adjusted exit price"
        )
    gross = size * _side_return_values(
        is_short=is_short,
        entry_price=entry,
        exit_price=exit_price
    )
    gross_after_slippage = size * _side_return_values(
        is_short=is_short,
        entry_price=filled_entry,
        exit_price=filled_exit
    )
    commission = _turnover_cost_values(
        turnover=2.0 * size,
        rate=commission_rate
    )
    slippage, total, net = _trade_cost_components(
        gross=gross,
        gross_after_slippage=gross_after_slippage,
        commission=commission
    )
    return TradePnL(
        entry_price=filled_entry,
        exit_price=filled_exit,
        gross_return=gross,
        commission=commission,
        slippage=slippage,
        total_cost=total,
        net_return=net,
        gross_r=gross / risk_capital if risk_capital is not None else None,
        net_r=net / risk_capital if risk_capital is not None else None,
        transaction_cost_r=total / risk_capital if risk_capital is not None else None
    )


def _slippage_fraction(
    amount: float,
    *,
    field: str
) -> float:
    fraction = finite_non_negative(
        value=amount,
        field=field
    )
    if fraction >= 1.0:
        raise ValueError(f"{field} must be less than 1.")
    return fraction


def execution_price(
    *,
    order_side: Literal["buy", "sell"],
    reference_price: float | None = None,
    bid: float | None = None,
    ask: float | None = None,
    slippage: float = 0.0
) -> float:
    """Compute a side-specific execution price from supplied price inputs.

    Parameters
    ----------
    order_side : {"buy", "sell"}
        Direction of the order, including exits.
    reference_price : float, optional
        Starting price. When accompanied by a quote, move by half the
        spread in the order direction before applying slippage.
    bid, ask : float, optional
        A positive, noncrossed quote. Supply both or neither. Without
        a reference, buy at ask and sell at bid.
    slippage : float, default=0.0
        Adverse price adjustment as a fraction in [0, 1). Applied once,
        after the quote or reference-price adjustment.

    Returns
    -------
    float
        Positive finite adjusted price, in the same units as the inputs.
    """
    if order_side not in ("buy", "sell"):
        raise ValueError("order_side must be 'buy' or 'sell'.")
    if (bid is None) != (ask is None):
        raise ValueError("bid and ask must be supplied together.")
    is_buy = order_side == "buy"
    fraction = _slippage_fraction(
        amount=slippage,
        field="slippage"
    )
    reference = None
    if reference_price is not None:
        reference = positive_float(
            value=reference_price,
            field="reference_price"
        )
    if bid is not None and ask is not None:
        bid = positive_float(
            value=bid,
            field="bid"
        )
        ask = positive_float(
            value=ask,
            field="ask"
        )
        if ask < bid:
            raise ValueError("ask must be >= bid.")
        price = _spread_execution_price(
            bid=bid,
            ask=ask,
            is_buy=is_buy,
            reference_price=reference
        )
    elif reference is not None:
        price = reference
    else:
        raise ValueError("supply reference_price or both bid and ask.")

    fill = _slipped_execution_price(
        price=price,
        is_buy=is_buy,
        slippage=fraction
    )
    return positive_float(
        value=fill,
        field="execution price"
    )


def turnover_cost(
    turnover: _Turnover,
    *,
    rate: float
) -> _Turnover:
    """Compute a linear cost from supplied turnover.

    Parameters
    ----------
    turnover : float or pandas.Series
        Finite, nonnegative traded exposure measured as a fraction of equity.
    rate : float
        Finite, nonnegative cost per unit of turnover.

    Returns
    -------
    float or pandas.Series
        Cost in return units. A Series retains its index and name.
    """
    rate = finite_non_negative(
        value=rate,
        field="rate"
    )
    if isinstance(turnover, pd.Series):
        if pd.api.types.is_complex_dtype(arr_or_dtype=turnover.dtype):
            raise ValueError("turnover must be real-valued.")
        values = turnover.astype(dtype=float)
        if not np.isfinite(values).all() or values.lt(other=0.0).any():
            raise ValueError("turnover must be finite and nonnegative.")
        cost = _turnover_cost_values(
            turnover=values,
            rate=rate
        )
        if not np.isfinite(cost).all():
            raise ValueError("cost must be finite.")
        return cost

    if isinstance(turnover, bool) or not isinstance(turnover, Real):
        raise TypeError("turnover must be a real number or a pandas Series.")
    scalar = finite_non_negative(
        value=turnover,
        field="turnover"
    )
    cost = _turnover_cost_values(
        turnover=scalar,
        rate=rate
    )
    if not np.isfinite(cost):
        raise ValueError("cost must be finite.")
    return cost


def trade_pnl(
    entry_price: float,
    exit_price: float,
    *,
    side: Literal["long", "short"],
    size: float = 1.0,
    commission_per_turnover: float = 0.0,
    entry_slippage: float = 0.0,
    exit_slippage: float | None = None,
    risk_distance: float | None = None
) -> TradePnL:
    """Account for a round trip at supplied entry and exit prices.

    Parameters
    ----------
    entry_price, exit_price : float
        Positive finite prices before the optional slippage adjustment.
        Supply spread-adjusted prices here when modeling a bid/ask fill.
    side : {"long", "short"}
        Side of the position.
    size : float, default=1.0
        Positive magnitude of exposure as a fraction of equity.
    commission_per_turnover : float, default=0.0
        Nonnegative linear charge on two units of turnover per unit of size.
    entry_slippage, exit_slippage : float
        Adverse price fractions in [0, 1). Omit exit_slippage to use the
        entry rate on both legs.
    risk_distance : float, optional
        Positive initial stop distance in price units. R uses the risk
        fraction size * risk_distance / entry_price as its denominator.

    Returns
    -------
    TradePnL
        Adjusted prices, gross return, commission, slippage drag and net
        return. R fields are None when no risk distance is supplied.
    """
    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'.")
    entry = positive_float(
        value=entry_price,
        field="entry_price"
    )
    exit_value = positive_float(
        value=exit_price,
        field="exit_price"
    )
    magnitude = positive_float(
        value=size,
        field="size"
    )
    commission = finite_non_negative(
        value=commission_per_turnover,
        field="commission_per_turnover"
    )
    entry_rate = _slippage_fraction(
        amount=entry_slippage,
        field="entry_slippage"
    )
    exit_rate = (
        entry_rate
        if exit_slippage is None
        else _slippage_fraction(
            amount=exit_slippage,
            field="exit_slippage"
        )
    )
    risk_capital = None
    if risk_distance is not None:
        distance = positive_float(
            value=risk_distance,
            field="risk_distance"
        )
        risk_capital = positive_float(
            value=magnitude * distance / entry,
            field="risk capital"
        )

    pnl = _trade_pnl_values(
        is_short=side == "short",
        size=magnitude,
        entry=entry,
        exit_price=exit_value,
        commission_rate=commission,
        entry_slippage=entry_rate,
        exit_slippage=exit_rate,
        risk_capital=risk_capital,
        validate_adjusted_prices=True
    )
    if not all(value is None or np.isfinite(value) for value in vars(pnl).values()):
        raise ValueError("trade P&L must be finite.")
    return pnl
