import json

import numpy as np
import pandas as pd
import pytest

from systematic_trading.plotting import equity_drawdown_figure, positions_turnover_figure, returns_distribution_figure


def test_equity_plot_reuses_drawdown_and_preserves_gaps() -> None:
    equity = pd.Series(
        data=[2.0, np.nan, 1.5, 3.0],
        index=pd.date_range(
            start="2025-01-01",
            periods=4,
            tz="UTC"
        )
    )
    figure = equity_drawdown_figure(equity=equity)
    assert figure["data"][1]["y"] == [0.0, None, -0.25, 0.0]
    assert figure["data"][0]["x"][0] == "2025-01-01T00:00:00+00:00"
    json.dumps(obj=figure, allow_nan=False)


def test_trade_panels_require_shared_grid() -> None:
    positions = pd.Series(
        data=[1.0, 0.0],
        index=["a", "b"]
    )
    turnover = pd.Series(
        data=[1.0, 1.0],
        index=["b", "a"]
    )
    with pytest.raises(expected_exception=ValueError, match="identical indices"):
        positions_turnover_figure(
            positions=positions,
            turnover=turnover
        )
    aligned = turnover.reindex(index=positions.index)
    figure = positions_turnover_figure(
        positions=positions,
        turnover=aligned
    )
    assert figure["data"][0]["y"] == [1.0, 0.0]
    assert figure["data"][1]["y"] == [1.0, 1.0]


def test_plot_preserves_missing_time_without_inventing_a_date() -> None:
    grid = pd.DatetimeIndex(data=["2025-01-01", pd.NaT])
    equity = pd.Series(
        data=[1.0, 0.9],
        index=grid
    )

    figure = equity_drawdown_figure(equity=equity)

    assert figure["data"][0]["x"] == ["2025-01-01T00:00:00", None]
    json.dumps(obj=figure, allow_nan=False)


def test_distribution_has_exact_finite_sample_counts() -> None:
    figure = returns_distribution_figure(
        returns=pd.Series(data=[-0.2, -0.1, 0.1, 0.2, np.nan]),
        bins=2
    )
    assert figure["data"][0]["x"] == pytest.approx(expected=[-0.1, 0.1])
    assert figure["data"][0]["y"] == [2, 2]
