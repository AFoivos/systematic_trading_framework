"""Simulate partial exits and a trailing stop on a synthetic price path."""

from systematic_trading.backtesting import (
    PartialExit,
    TrailingStop,
    execution_window,
    simulate_trade_lifecycle,
)
from systematic_trading.targets import trade_path_targets


def main() -> None:
    window = execution_window(
        decision_position=0,
        n_observations=4,
        holding_bars=3
    )
    assert window is not None
    partial = PartialExit(
        trigger_r=1.0,
        fraction=0.25
    )
    trailing = TrailingStop(
        activation_r=1.0,
        distance_r=0.5
    )
    entry = 100.0
    lifecycle = simulate_trade_lifecycle(
        opens=[99.0, 100.0, 108.0, 104.0],
        highs=[100.0, 112.0, 110.0, 106.0],
        lows=[98.0, 96.0, 103.0, 102.0],
        closes=[99.0, 105.0, 104.0, 105.0],
        window=window,
        side="long",
        entry_price=entry,
        initial_stop_price=95.0,
        take_profit_price=120.0,
        partial_exits=(partial,),
        trailing_stop=trailing
    )

    print("Trade lifecycle on synthetic bars")
    for exit_fill in lifecycle.exits:
        print(f"Bar {exit_fill.position}: {exit_fill.fraction:.0%} at {exit_fill.price:.2f}, {exit_fill.reason}")
    targets = trade_path_targets(
        lifecycle=lifecycle,
        commission_per_turnover=0.001
    )
    print(f"Realized {targets.realized_r:.3f}R, MFE {targets.mfe_r:.3f}R, MAE {targets.mae_r:.3f}R")
    print(f"Target first {targets.target_before_stop}, label available at bar {targets.label_position}")


if __name__ == "__main__":
    main()
