"""Combine an explicit execution window, supplied quotes and round-trip costs."""

from systematic_trading.backtesting import execution_price, execution_window, trade_pnl


def main() -> None:
    window = execution_window(
        decision_position=2,
        n_observations=8,
        holding_bars=3
    )
    assert window is not None
    entry = execution_price(
        order_side="buy",
        bid=99.9,
        ask=100.1
    )
    exit_price = execution_price(
        order_side="sell",
        bid=101.8,
        ask=102.0,
        reference_price=102.0
    )
    pnl = trade_pnl(
        entry_price=entry,
        exit_price=exit_price,
        side="long",
        size=0.5,
        commission_per_turnover=0.001,
        entry_slippage=0.0002
    )

    print("Execution and costs on synthetic quotes")
    print(f"Fill at row {window.entry_position}, exposure ends before row {window.stop_position}")
    print(f"Gross {pnl.gross_return:.6f}, costs {pnl.total_cost:.6f}, net {pnl.net_return:.6f}")


if __name__ == "__main__":
    main()
