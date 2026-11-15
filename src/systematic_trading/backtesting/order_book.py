"""Replay supplied price-level events and estimate fills from visible depth."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Literal

from ..features._validation import non_negative_int, positive_float

_BookLevels = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class BookEvent:
    """A snapshot or a set of absolute quantity updates in received order."""

    kind: Literal["snapshot", "update"]
    bids: _BookLevels = ()
    asks: _BookLevels = ()
    sequence: int | None = None


@dataclass(frozen=True)
class BookSnapshot:
    """Best-first immutable price levels after processing one event."""

    bids: _BookLevels
    asks: _BookLevels
    sequence: int | None = None


@dataclass(frozen=True)
class BookFill:
    """A hypothetical fill against one static book, with its unfilled quantity."""

    levels: _BookLevels
    filled_quantity: float
    unfilled_quantity: float
    notional: float
    average_price: float | None


def _apply_book_side(
    target: dict[float, float],
    levels: Iterable[tuple[float, float]],
    *,
    remove_nonpositive: bool
) -> None:
    for price, quantity in levels:
        price = float(price)
        quantity = float(quantity)
        if not isfinite(price) or price <= 0.0:
            raise ValueError("order book prices must be finite and positive.")
        if not isfinite(quantity):
            raise ValueError("order book quantities must be finite.")
        if quantity > 0.0:
            target[price] = quantity
        elif remove_nonpositive:
            target.pop(
                price,
                None
            )


def _validate_book_sides(
    bids: dict[float, float],
    asks: dict[float, float]
) -> None:
    if bids and asks and max(bids) >= min(asks):
        raise ValueError("invalid crossed book: best_bid must be < best_ask.")


def replay_book(events: Iterable[BookEvent]) -> tuple[BookSnapshot, ...]:
    """Return the book immediately after each supplied event.

    Parameters
    ----------
    events : iterable of BookEvent
        Events in received order for one book. Start with a snapshot. An
        update replaces a price's quantity and removes it for quantity <= 0.
        A snapshot resets levels and sequence. Nondecreasing update sequences
        are checked when supplied. Sequence gaps have no inferred meaning.

    Returns
    -------
    tuple[BookSnapshot, ...]
        Snapshots with bids descending and asks ascending. Locked or crossed
        states raise ValueError. No input levels are changed.
    """
    snapshots: list[BookSnapshot] = []
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    sequence = None
    for event in events:
        event_sequence = event.sequence
        if event_sequence is not None:
            event_sequence = non_negative_int(
                value=event_sequence,
                field="sequence"
            )
        if event.kind == "snapshot":
            bids.clear()
            asks.clear()
            sequence = event_sequence
        elif event.kind == "update":
            if not snapshots:
                raise ValueError("book replay must start with a snapshot.")
            if event_sequence is not None:
                if sequence is not None and event_sequence < sequence:
                    raise ValueError("sequence must be monotonic when provided.")
                sequence = event_sequence
        else:
            raise ValueError("event kind must be 'snapshot' or 'update'.")

        _apply_book_side(
            target=bids,
            levels=event.bids,
            remove_nonpositive=event.kind == "update"
        )
        _apply_book_side(
            target=asks,
            levels=event.asks,
            remove_nonpositive=event.kind == "update"
        )
        _validate_book_sides(bids=bids, asks=asks)
        snapshots.append(
            BookSnapshot(
                bids=tuple(
                    sorted(
                        bids.items(),
                        reverse=True
                    )
                ),
                asks=tuple(sorted(asks.items())),
                sequence=sequence
            )
        )
    return tuple(snapshots)


def estimate_book_fill(
    book: BookSnapshot,
    *,
    side: Literal["buy", "sell"],
    quantity: float,
    limit_price: float | None = None
) -> BookFill:
    """Walk the opposing displayed levels of a supplied snapshot.

    Parameters
    ----------
    book : BookSnapshot
        Best-first book available at the intended execution time.
    side : {"buy", "sell"}
        A buy walks asks. A sell walks bids.
    quantity : float
        Positive number of units to trade.
    limit_price : float, optional
        Worst price acceptable for execution, inclusive.

    Returns
    -------
    BookFill
        Consumed quantities, remaining quantity, quote-currency notional
        and size-weighted average price. The estimate uses visible depth
        once and assumes immediate execution at those levels.
    """
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'.")
    size = positive_float(
        value=quantity,
        field="quantity"
    )
    limit = (
        None
        if limit_price is None
        else positive_float(
            value=limit_price,
            field="limit_price"
        )
    )
    opposing = book.asks if side == "buy" else book.bids
    fills: list[tuple[float, float]] = []
    remainder = size
    prior_price = None
    for raw_price, raw_quantity in opposing:
        price = positive_float(
            value=raw_price,
            field="level price"
        )
        available = positive_float(
            value=raw_quantity,
            field="level quantity"
        )
        if prior_price is not None and (
            price <= prior_price if side == "buy" else price >= prior_price
        ):
            raise ValueError("opposing prices must be strictly best-first.")
        prior_price = price
        if limit is not None and (price > limit if side == "buy" else price < limit):
            break

        consumed = min(
            remainder,
            available
        )
        next_remainder = remainder - consumed
        if next_remainder == remainder:
            raise ValueError("level quantity is too small to reduce the remaining quantity.")
        fills.append((price, consumed))
        remainder = next_remainder
        if remainder == 0.0:
            break

    filled = fsum(consumed for _, consumed in fills)
    notional = fsum(price * consumed for price, consumed in fills)
    if not isfinite(notional):
        raise ValueError("fill notional must be finite.")
    return BookFill(
        levels=tuple(fills),
        filled_quantity=filled,
        unfilled_quantity=remainder,
        notional=notional,
        average_price=notional / filled if filled else None
    )
