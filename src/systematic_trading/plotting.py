"""Plotly-compatible figure specifications without rendering or file I/O."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from .evaluation.paths import drawdown_path
from .features._validation import positive_int
from .targets._common import _numeric_series, _target_inputs


def _plot_values(values: pd.Series) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None for value in values]


def _plot_index(index: pd.Index) -> list[Any]:
    coordinates = []
    for value in index.tolist():
        if value is pd.NaT or value is pd.NA:
            value = None
        elif isinstance(value, (date, datetime)):
            value = value.isoformat()
        coordinates.append(value)
    return coordinates


def _paired_figure(
    upper: pd.Series,
    lower: pd.Series,
    *,
    upper_name: str,
    lower_name: str,
    title: str
) -> dict[str, Any]:
    upper, lower = _target_inputs(
        upper,
        lower
    )
    axis = _plot_index(index=upper.index)
    upper_trace = {
        "type": "scatter",
        "mode": "lines",
        "name": upper_name,
        "x": axis,
        "y": _plot_values(values=upper),
        "xaxis": "x",
        "yaxis": "y",
    }
    lower_trace = {
        "type": "scatter",
        "mode": "lines",
        "name": lower_name,
        "x": axis.copy(),
        "y": _plot_values(values=lower),
        "xaxis": "x2",
        "yaxis": "y2",
    }
    return {
        "data": [upper_trace, lower_trace],
        "layout": {
            "title": {"text": title},
            "xaxis": {"anchor": "y", "matches": "x2", "showticklabels": False},
            "xaxis2": {"anchor": "y2"},
            "yaxis": {"domain": [0.43, 1.0], "title": {"text": upper_name}},
            "yaxis2": {"domain": [0.0, 0.36], "title": {"text": lower_name}},
        },
    }


def equity_drawdown_figure(
    equity: pd.Series,
    *,
    drawdown: pd.Series | None = None,
    title: str = "Equity and drawdown"
) -> dict[str, Any]:
    """Build an equity and drawdown figure from supplied series.

    Parameters
    ----------
    equity : pandas.Series
        Equity levels on the caller's observation grid.
    drawdown : pandas.Series, optional
        Drawdown fractions on the same index. By default, drawdown_path
        calculates them from the observed running peak.
    title : str, optional
        Figure title.

    Returns
    -------
    dict
        Plotly-compatible specification. Missing observations appear as gaps.
    """
    path = drawdown_path(values=equity) if drawdown is None else drawdown
    return _paired_figure(
        upper=equity,
        lower=path,
        upper_name="Equity",
        lower_name="Drawdown",
        title=title
    )


def positions_turnover_figure(
    positions: pd.Series,
    turnover: pd.Series,
    *,
    title: str = "Position and turnover"
) -> dict[str, Any]:
    """Build aligned position and turnover panels.

    Parameters
    ----------
    positions, turnover : pandas.Series
        Supplied exposures and turnover on identical indices.
    title : str, optional
        Figure title.

    Returns
    -------
    dict
        Plotly-compatible specification with one panel per series.
    """
    return _paired_figure(
        upper=positions,
        lower=turnover,
        upper_name="Position",
        lower_name="Turnover",
        title=title
    )


def returns_distribution_figure(
    returns: pd.Series,
    *,
    bins: int = 40,
    title: str = "Return distribution"
) -> dict[str, Any]:
    """Plot explicit histogram counts for finite supplied returns.

    Parameters
    ----------
    returns : pandas.Series
        Returns for one supplied horizon. Only finite observations enter the bins.
    bins : int, default=40
        Positive bin count passed to numpy.histogram.
    title : str, optional
        Figure title.

    Returns
    -------
    dict
        Plotly-compatible specification with counts per bin. When all values
        are missing or nonfinite, the bar trace is empty.
    """
    count = positive_int(
        value=bins,
        field="bins"
    )
    values = _numeric_series(
        values=returns,
        name="returns"
    ).to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    centers: list[float] = []
    widths: list[float] = []
    counts: list[int] = []
    if len(finite):
        heights, edges = np.histogram(
            a=finite,
            bins=count
        )
        widths = np.diff(a=edges).tolist()
        centers = (0.5 * edges[:-1] + 0.5 * edges[1:]).tolist()
        counts = heights.tolist()
    return {
        "data": [
            {
                "type": "bar",
                "x": centers,
                "y": counts,
                "width": widths,
                "name": "Returns",
            }
        ],
        "layout": {
            "title": {"text": title},
            "xaxis": {"title": {"text": "Return"}},
            "yaxis": {"title": {"text": "Count"}},
        },
    }


__all__ = [
    "equity_drawdown_figure",
    "positions_turnover_figure",
    "returns_distribution_figure",
]
