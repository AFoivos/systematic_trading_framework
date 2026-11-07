from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.metrics import compute_backtest_metrics


def test_calendar_daily_uses_complete_utc_grid_and_actual_elapsed_days() -> None:
    index = pd.DatetimeIndex(["2024-01-01 12:00:00+00:00", "2024-01-03 12:00:00+00:00"])
    returns = pd.Series([0.10, -0.10], index=index)
    metrics = compute_backtest_metrics(net_returns=returns, annualization_mode="calendar_daily")
    assert metrics["annualization_mode"] == "calendar_daily"
    assert metrics["annualization_daily_observations"] == 3.0
    assert metrics["annualization_elapsed_days"] == 2.0
    assert metrics["cumulative_return"] == pytest.approx(-0.01)
    assert metrics["max_drawdown"] == pytest.approx(-0.1)
