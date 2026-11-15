"""Numerical diagnostics from supplied predictions, observations and costs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..features._validation import finite_non_negative, positive_int


def _empty_regression_metrics() -> dict[str, float | int | None]:
    return {
        "evaluation_rows": 0,
        "mae": None,
        "rmse": None,
        "mse": None,
        "r2": None,
        "correlation": None,
        "directional_accuracy": None,
        "mean_prediction": None,
        "mean_target": None,
    }


def _regression_metrics_values(
    actual: pd.Series,
    prediction: pd.Series
) -> dict[str, float | int | None]:
    if actual.empty:
        return _empty_regression_metrics()

    errors = prediction - actual
    squared = np.square(errors)
    mse = float(np.mean(a=squared))
    centered_target = actual - actual.mean()
    target_squares = float(np.sum(a=np.square(centered_target)))
    residual_squares = float(np.sum(a=squared))
    r2 = 1.0 - residual_squares / target_squares if target_squares > 1e-12 else None
    correlation = None
    if (
        len(actual) >= 2
        and float(actual.std(ddof=1)) > 0.0
        and float(prediction.std(ddof=1)) > 0.0
    ):
        correlation_matrix = np.corrcoef(
            x=actual.to_numpy(dtype=float),
            y=prediction.to_numpy(dtype=float)
        )
        correlation = float(correlation_matrix[0, 1])
    return {
        "evaluation_rows": int(len(actual)),
        "mae": float(np.mean(a=np.abs(errors))),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "r2": r2,
        "correlation": correlation,
        "directional_accuracy": float((np.sign(actual) == np.sign(prediction)).mean()),
        "mean_prediction": float(prediction.mean()),
        "mean_target": float(actual.mean()),
    }


def regression_metrics(
    y_true: pd.Series,
    y_pred: pd.Series
) -> dict[str, float | int | None]:
    """Measure paired regression errors on explicitly aligned observations.

    Parameters
    ----------
    y_true, y_pred : pandas.Series
        Actual and predicted values with identical indices.

    Returns
    -------
    dict
        MAE, RMSE, MSE, R², correlation, directional accuracy, sample means
        and usable row count. Only pairs with two finite values are used.
        Undefined metrics are None.
    """
    from ..targets._common import _target_inputs

    actual, pred = _target_inputs(
        y_true,
        y_pred
    )
    usable = np.isfinite(actual) & np.isfinite(pred)
    return _regression_metrics_values(
        actual=actual.loc[usable],
        prediction=pred.loc[usable]
    )


def _correlation_at_lag(
    values: pd.Series,
    *,
    lag: int,
    require_variation: bool = False
) -> float:
    earlier = values.shift(periods=lag)
    if require_variation:
        usable = values.notna() & earlier.notna()
        values = values.loc[usable]
        earlier = earlier.loc[usable]
        if values.nunique() < 2 or earlier.nunique() < 2:
            return np.nan
    return float(values.corr(other=earlier))


def residual_autocorrelation(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    lags: Sequence[int]
) -> pd.Series:
    """Correlate actual-minus-prediction residuals at supplied row lags.

    Parameters
    ----------
    y_true, y_pred : pandas.Series
        Actual and predicted values on an identical positional grid.
    lags : sequence of int
        Positive row offsets.

    Returns
    -------
    pandas.Series
        Pearson coefficients in the supplied lag order. Missing or
        nonfinite residuals are excluded pairwise after shifting. Lags
        with fewer than two pairs or zero variance return NaN.
    """
    from ..targets._common import _target_inputs

    actual, pred = _target_inputs(
        y_true,
        y_pred
    )
    residual = actual - pred
    residual = residual.where(cond=np.isfinite(residual))
    offsets = [positive_int(
        value=lag,
        field="lag"
    ) for lag in lags]
    correlation = [
        _correlation_at_lag(
            values=residual,
            lag=lag,
            require_variation=True
        )
        for lag in offsets
    ]
    return pd.Series(
        data=correlation,
        index=pd.Index(
            data=offsets,
            name="lag"
        ),
        name="autocorrelation",
        dtype=float
    )


def _stress_cost_values(
    gross: pd.Series,
    costs: pd.Series,
    *,
    multiplier: float
) -> tuple[pd.Series, pd.Series]:
    from ..backtesting.costs import _turnover_cost_values

    scaled_costs = _turnover_cost_values(
        turnover=costs,
        rate=multiplier
    )
    return gross - scaled_costs, scaled_costs


def stress_transaction_costs(
    gross_returns: pd.Series,
    costs: pd.Series,
    *,
    multiplier: float
) -> pd.DataFrame:
    """Apply a cost scenario to already supplied gross returns and charges.

    Parameters
    ----------
    gross_returns, costs : pandas.Series
        Return fractions on identical indices. Costs are nonnegative when
        finite. Missing values propagate in the resulting net return.
    multiplier : float
        Finite nonnegative scaling of supplied costs.

    Returns
    -------
    pandas.DataFrame
        Gross return, stressed cost and net return on the original grid.
    """
    from ..targets._common import _target_inputs

    gross, charge = _target_inputs(
        gross_returns,
        costs
    )
    scale = finite_non_negative(
        value=multiplier,
        field="multiplier"
    )
    if charge.lt(other=0.0).any() or np.isinf(charge).any() or np.isinf(gross).any():
        raise ValueError("gross returns and nonnegative costs may be finite or NaN.")
    net, stressed = _stress_cost_values(
        gross=gross,
        costs=charge,
        multiplier=scale
    )
    if np.isinf(net).any() or np.isinf(stressed).any():
        raise ValueError("stressed costs and net returns must be finite or NaN.")
    return pd.DataFrame(data={"gross_return": gross, "cost": stressed, "net_return": net})
