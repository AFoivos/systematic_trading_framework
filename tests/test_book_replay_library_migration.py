import pytest

from systematic_trading.backtesting import BookEvent, estimate_book_fill, replay_book


def test_replay_preserves_received_order_and_old_snapshots() -> None:
    initial = BookEvent(
        kind="snapshot",
        bids=((98.0, 5.0), (99.0, 1.0)),
        asks=((102.0, 3.0), (100.0, 2.0)),
        sequence=11
    )
    change = BookEvent(
        kind="update",
        bids=((99.0, 0.0),),
        asks=((101.0, 2.0),),
        sequence=12
    )
    first, second = replay_book(events=(initial, change))

    assert first.bids == ((99.0, 1.0), (98.0, 5.0))
    assert second.bids == ((98.0, 5.0),)
    assert second.asks == ((100.0, 2.0), (101.0, 2.0), (102.0, 3.0))
    assert second.sequence == 12

    buy = estimate_book_fill(
        book=second,
        side="buy",
        quantity=5.0,
        limit_price=101.0
    )
    assert buy.filled_quantity == 4.0
    assert buy.unfilled_quantity == 1.0
    assert buy.average_price == 100.5
    assert buy.notional == 402.0

    sell = estimate_book_fill(
        book=first,
        side="sell",
        quantity=2.0
    )
    assert sell.levels == ((99.0, 1.0), (98.0, 1.0))
    assert sell.average_price == 98.5


def test_replay_rejects_crossed_and_out_of_order_books() -> None:
    with pytest.raises(expected_exception=ValueError, match="start with a snapshot"):
        replay_book(events=(BookEvent(kind="update"),))
    initial = BookEvent(
        kind="snapshot",
        bids=((99.0, 1.0),),
        asks=((100.0, 1.0),),
        sequence=1
    )
    stale = BookEvent(
        kind="update",
        sequence=0
    )
    crossed = BookEvent(
        kind="update",
        bids=((100.0, 1.0),)
    )
    with pytest.raises(expected_exception=ValueError, match="monotonic"):
        replay_book(events=(initial, stale))
    with pytest.raises(expected_exception=ValueError, match="crossed"):
        replay_book(events=(initial, crossed))
